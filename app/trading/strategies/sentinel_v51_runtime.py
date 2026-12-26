"""PAPER-only Momentum V5.1, frozen RVOL-or-ADX / Chandelier profile.
The reference 2.5R is a cost gate, not a hard TP2. Legacy positions are
managed to their originally stored terms; never create another legacy entry.
"""
import logging,math,time
from .base import Signal,SignalType
from .sentinel_structure_strategy import SentinelStructureStrategy
from .sentinel_quant_strategy import SentinelQuantStrategy,TF,closed
from . import sentinel_momentum_runner_v5 as v5
from . import sentinel_momentum_runner_v51 as v51
from ..engines.position_manager import PositionUpdate
from .. import sentinel_v51_config as cfg
PROFILE=v51.PROFILES[-1]
RUNNER=next(p for p in v5.PROFILES if p.name=='chandelier_runner')

def post_close_eligible(last_exit_ms, candidate_close_ms):
    """A new H1 close must occur after the full-position cooldown expires."""
    return not last_exit_ms or candidate_close_ms >= last_exit_ms + cfg.COOLDOWN_MS


def validate_execution(meta,direction,price,now_ms,*,last_exit_ms=0):
    try:
        c=meta['v51_candidate']
        if c['side']!=direction or not 0<=now_ms-int(c['ts'])<=cfg.ENTRY_WINDOW_MS:return False
        if not post_close_eligible(last_exit_ms,int(c['ts'])):return False
        if not v5.entry_at_open(c,float(price))[0]:return False
        p,why=v5.entry_at_open(c,float(meta['limit_price']))
        return bool(p and why=='PASS' and meta.get('selected_strategy')==cfg.MODULE and
                    meta.get('runner_mode')=='chandelier' and
                    math.isclose(float(meta['stop_loss']),p['sl'],rel_tol=1e-8) and
                    math.isclose(float(meta['tp1_price']),p['tp1'],rel_tol=1e-8) and
                    math.isclose(float(meta['take_profit']),p['tp2'],rel_tol=1e-8) and
                    float(meta['tp1_close_pct'])==cfg.TP1_TRIM and float(meta['tp1_lock_r'])==cfg.LOCK_R)
    except (KeyError,ValueError,TypeError,OverflowError):return False

class SentinelV51PaperStrategy(SentinelStructureStrategy):
    VERSION=cfg.VERSION
    def __init__(self,symbol):
        super().__init__(symbol)
        self.display_name=f"SentinelV5.1({symbol})"
        self._candidate=None;self._submitted=None;self._last_exit_ms=0;self._consumed_bar=None
        self._hour=None;self._trail=None;self._legacy_version=None;self._legacy_peak_r=0.

    def restore_quant_position(self,saved):
        super().restore_quant_position(saved)
        module=saved.get('module')
        if module in (*cfg.RUNNER_MODULES,cfg.LEGACY_FIXED_MODULE):
            self.quant_module=module;self.quant_trim=float(saved.get('tp1_close_pct') or cfg.TP1_TRIM)
            self._legacy_peak_r=float(saved.get('v6_peak_r') or 0.)
            self._legacy_version=None if module in cfg.RUNNER_MODULES else cfg.LEGACY_FIXED_VERSION
        else:self._legacy_version=saved.get('quant_version')
        self._candidate=None;self._submitted=None

    def restore_v51_cooldown(self,outcomes):
        close_times=[int(o.get('ts') or 0) for o in outcomes if o.get('symbol')==self.symbol and not o.get('virtual')
                     and o.get('paper_mode') is not False and str(o.get('strategy','')).startswith('SentinelV')]
        self._last_exit_ms=max([self._last_exit_ms,*close_times])
        if self._last_exit_ms:
            # The journal persists the actual close timestamp, not a 4h
            # expiration. Recompute only this symbol's post-close window.
            until=self._last_exit_ms+cfg.COOLDOWN_MS
            remaining=max(0,math.ceil((until-int(time.time()*1000))/60_000))
            utc=lambda ts:time.strftime("%Y-%m-%d %H:%M:%S UTC",time.gmtime(ts/1000))
            logging.getLogger("trading_bot").info(
                "[SENTINEL V%s | POST-CLOSE] %s | Restored last close=%s | Cooldown=%dm | Eligible after=%s | Remaining=%dm",
                self.VERSION.removeprefix("MOMENTUM"),self.symbol,utc(self._last_exit_ms),cfg.POST_CLOSE_COOLDOWN_MINUTES,utc(until),remaining)

    def record_closed_trade(self,*a,**kw):
        super().record_closed_trade(*a,**kw)
        self._last_exit_ms=int(time.time()*1000);self._consumed_bar=self._hour
        self._candidate=None;self._submitted=None;self._legacy_peak_r=0.

    def cancel_pending_entry(self,reason=''):
        c=self._submitted if self._pending_entry else None
        self._submitted=None
        SentinelQuantStrategy.cancel_pending_entry(self,reason)
        if c and reason in ('post-restart warmup suppressed entry','FRESH_SIDE_QUOTE_UNAVAILABLE','FRESH_QUOTE_UNAVAILABLE',
                            'SPREAD_TOO_WIDE','LIMIT_TOUCH_NO_LONGER_VALID','LIMIT_NOT_MARKETABLE_OR_INVALIDATED'):
            if 0<=int(time.time()*1000)-c['ts']<=cfg.ENTRY_WINDOW_MS:
                self._candidate=c;self._consumed_bar=None

    async def analyze(self,candles,current_price,mtf_candles=None):
        if self._open_position and self.quant_module not in (*cfg.RUNNER_MODULES,cfg.LEGACY_FIXED_MODULE) and not self._pending_entry:
            old=await super().analyze(candles,current_price,mtf_candles)
            if self._legacy_version and (old.metadata or {}).get('engine')=='SENTINEL_QUANT':
                old.metadata=dict(old.metadata,version=self._legacy_version)
            return old
        if self._open_position and self.quant_module==cfg.LEGACY_FIXED_MODULE:
            sig=self._quant_hold(current_price,'MANAGING_LEGACY_FIXED_POSITION');sig.metadata['version']=cfg.LEGACY_FIXED_VERSION;return sig
        now=int(time.time()*1000)
        b=closed(candles,TF,now)
        h=closed((mtf_candles or {}).get('1h'),v5.HOUR,now)
        f=closed((mtf_candles or {}).get('4h'),v5.FOUR,now)
        if not b or not h or not f or not 0<=now-(h[-1].timestamp+v5.HOUR)<v5.HOUR+90_000:
            self._candidate=None;self.quant_bar=None;self.quant_diag=dict(reason='STALE_OR_MISSING',regime='WAIT_DATA')
            return self._quant_hold(current_price,'STALE_OR_MISSING')
        self._latest_15m=b;self._latest_1h=h
        hour=h[-1].timestamp+v5.HOUR
        self.quant_bar=hour-TF # display/cadence uses closed 15M boundary
        if hour!=self._hour:
            self._hour=hour;self._trail=v5.trail_levels(h[-100:])
            d,c=v51.evaluate(h[-100:],f[-100:],PROFILE)
            self.quant_diag=dict(d,regime=d.get('context','WAIT_DATA'))
            self._candidate=None if self._open_position else c
        if self._open_position:return self._quant_hold(current_price,'MANAGING_MOMENTUM_RUNNER')
        if not post_close_eligible(self._last_exit_ms,now):
            self._candidate=None
            self.quant_diag.update(cooldown_remaining_min=math.ceil((self._last_exit_ms+cfg.COOLDOWN_MS-now)/60_000))
            return self._quant_hold(current_price,'POST_EXIT_COOLDOWN')
        c=self._candidate
        if not c:return self._quant_hold(current_price,self.quant_diag.get('reason','WAIT_BREAKOUT'))
        if not 0<=now-c['ts']<=cfg.ENTRY_WINDOW_MS or self._consumed_bar==hour or not post_close_eligible(self._last_exit_ms,c['ts']):
            self._candidate=None;return self._quant_hold(current_price,'ENTRY_WINDOW_EXPIRED')
        s=c['sign'];px=float(current_price);limit=px+s*min(.0003*px,.10*c['atr'])
        # Read-only telemetry for the quote-time guard. Values describe the
        # same proposed limit already passed to entry_at_open; no new gate.
        self.quant_diag.update(quote_gap_atr=abs(limit-c['signal_close'])/c['atr'],
                               quote_level_atr=s*(limit-c['level'])/c['atr'])
        p,why=v5.entry_at_open(c,limit)
        if not p:
            self._candidate=None;return self._quant_hold(current_price,why)
        self._candidate=None;self._submitted=c;self._consumed_bar=hour
        self._open_position=c['side'];self._pending_entry=True
        self.quant_diag.update(net_rr=p['net_rr_reference'],sl_pct=100*p['risk']/p['entry'],reason='LIMIT_ARMED')
        meta=dict(engine='SENTINEL_QUANT',strategy='SENTINEL_V9',version=cfg.VERSION,selected_strategy=cfg.MODULE,
                  setup_family=cfg.MODULE,entry_trigger='CONFIRMED_RETEST',structure_trigger='H1_DONCHIAN_BREAKOUT',market_regime=self.quant_diag.get('regime'),setup_score=.8,
                  stop_loss=p['sl'],take_profit=p['tp2'],tp1_price=p['tp1'],limit_price=p['entry'],
                  rr_ratio=cfg.TP2_R,tp1_r=cfg.TP1_R,net_rr=p['net_rr_reference'],tp1_close_pct=cfg.TP1_TRIM,tp1_lock_r=cfg.LOCK_R,
                  target_tier='CHANDELIER_22_3_RUNNER',tp2_source='NET_RR_REFERENCE_ONLY',runner_mode='chandelier',
                  quant=dict(self.quant_diag),v51_candidate=dict(c))
        return Signal(SignalType.BUY if s==1 else SignalType.SELL,self.symbol,p['entry'],0.,'V5.1 DONCHIAN MOMENTUM',.8,meta)

    def observe_legacy_progress(self,price):
        if self.quant_module!=cfg.LEGACY_FIXED_MODULE or not self._open_position or not self._initial_risk:return None
        if not math.isfinite(price) or price<=0:return None
        s=1 if self._open_position=='long' else -1
        self._legacy_peak_r=max(self._legacy_peak_r,s*(price-self._entry_price)/self._initial_risk)
        return self._legacy_peak_r

    def tick_open_position(self,current_price,position_key=None):
        if self.quant_module not in (*cfg.RUNNER_MODULES,cfg.LEGACY_FIXED_MODULE):return super().tick_open_position(current_price,position_key)
        if not self._open_position or not self._initial_risk:return None
        s=1 if self._open_position=='long' else -1
        r=s*(current_price-self._entry_price)/self._initial_risk
        if self.quant_module==cfg.LEGACY_FIXED_MODULE:self.observe_legacy_progress(current_price)
        if not self._tp1_done and self.quant_tp1 is not None and s*(current_price-self.quant_tp1)>=0:
            self._tp1_done=True
            lock=self._entry_price+s*cfg.LOCK_R*self._initial_risk
            if self.quant_stop is not None:lock=max(lock,self.quant_stop) if s==1 else min(lock,self.quant_stop)
            return PositionUpdate(action='partial_tp',close_pct=self.quant_trim,new_sl=lock,reason='TP1 trim50% | BE+0.15R')
        age=time.time()*1000-self.quant_opened if self.quant_opened else 0
        if self.quant_module==cfg.LEGACY_FIXED_MODULE:
            if not self._tp1_done and age>=2*v5.HOUR and self._legacy_peak_r<.60 and not math.isclose(self._legacy_peak_r,.60,abs_tol=1e-9):
                return PositionUpdate(action='close',close_pct=1.,reason='LEGACY QUANT_NO_FOLLOW_THROUGH_EXIT')
            return PositionUpdate(action='hold')
        if not self._tp1_done and age>=cfg.TIME_STOP_MS and r<.5:
            return PositionUpdate(action='close',close_pct=1.,reason=self.VERSION.replace('MOMENTUM','V')+' QUANT_NO_FOLLOW_THROUGH_EXIT')
        if self._tp1_done and self.quant_stop is not None and self._trail:
            target=v5.ratchet(dict(stop=self.quant_stop,trimmed=True,side=self._open_position,sign=s),self._trail,RUNNER)
            if s*(target-self.quant_stop)>1e-10:
                if s*(current_price-target)<=0:return PositionUpdate(action='close',close_pct=1.,reason=self.VERSION.replace('MOMENTUM','V')+' CHANDELIER RUNNER EXIT')
                self.quant_stop=target
                return PositionUpdate(action='move_sl',new_sl=target,reason=self.VERSION.replace('MOMENTUM','V')+' CHANDELIER 22/3 RUNNER')
        return PositionUpdate(action='hold')

    def adaptive_position_update(self,position,*,paper,now_ms=None):
        if self.quant_module not in (*cfg.RUNNER_MODULES,cfg.LEGACY_FIXED_MODULE):
            result=super().adaptive_position_update(position,paper=paper,now_ms=now_ms)
            if self._legacy_version and self.quant_health:self.quant_health['model']=self._legacy_version
            return result
        self.quant_stop=position.get('stop_loss')
        if self.quant_module==cfg.LEGACY_FIXED_MODULE:return None
        if not self._latest_15m or self.quant_bar is None or not self._initial_risk or self.quant_stop is None:
            self.quant_health={};return None
        s=1 if position['side']=='long' else -1
        r=s*(self._latest_15m[-1].close-position['entry'])/self._initial_risk
        locked=s*(self.quant_stop-position['entry'])>=0
        risk=40 if locked or r>=0 else 20 if r>-.5 else 0
        reg=self.quant_diag.get('regime','NEUTRAL')
        fit=30 if reg==position['side'].upper() else 15 if reg=='NEUTRAL' else 0
        progress=30 if r>=.5 else 20 if r>=0 else 10
        score=risk+fit+progress
        self.quant_health=dict(model=self.VERSION,score=score,label='HEALTHY' if score>=75 else 'CAUTION' if score>=50 else 'WEAK' if score>=30 else 'CRITICAL',
            regime=reg,r=r,risk=risk,fit=fit,progress=progress,decision='RUNNER' if self._tp1_done else 'HOLD',bar_close=self._latest_15m[-1].timestamp+TF)
        return None

def replay_v51(candles,hourly,four, symbol,now_ms):
    from collections import Counter
    h=closed(hourly,v5.HOUR,now_ms);f=closed(four,v5.FOUR,now_ms);counts=Counter()
    for i in range(max(25,len(h)-48),len(h)):
        align=[x for x in f if x.timestamp+v5.FOUR<=h[i].timestamp+v5.HOUR]
        d,p=v51.evaluate(h[max(0,i-99):i+1],align[-100:],PROFILE);counts[d['reason']]+=1
    return f'[SENTINEL V5.1 | REPLAY] {symbol.split("/")[0]} | ClosedH1={sum(counts.values())} | '+', '.join(f'{k}={v}' for k,v in sorted(counts.items()))+' | read-only setups; no fills/PnL'
