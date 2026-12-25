"""PAPER runtime adapter for the locked V6 staged EMA/structure strategy.

Reuse the existing SentinelV9 position key/ledger and quant execution risk
guards. Legacy positions keep their stored levels and original manager.
Only closed M15/H1. An executable quote may be observed within 90 seconds
of the signal close; no stale entries/chasing or live order capability.
"""
import math
import time
from .base import Signal,SignalType
from .sentinel_structure_strategy import SentinelStructureStrategy
from .sentinel_quant_strategy import SentinelQuantStrategy,TF,closed,net_rr
from . import sentinel_adaptive_pullback_v6 as research
from ..engines.position_manager import PositionUpdate
from .. import sentinel_v6_config as cfg

PROFILE=research.PROFILES[1]

def fixed_plan(candidate,price):
    p,reason=research.entry_at_open(candidate,price)
    if not p:return None,reason
    e=p['entry'];s=p['sign'];risk=p['risk']
    tp1=e+s*cfg.TP1_R*risk;tp2=e+s*cfg.TP2_R*risk
    rr=net_rr(e,p['sl'],tp2,p['side'],tp1,trim=cfg.TP1_TRIM)
    result=dict(p,tp1=tp1,tp=tp2,tp2=tp2,net_rr=rr,target_r=cfg.TP2_R)
    return result,"PASS" if rr>=cfg.MIN_NET_RR else "NET_RR"

def validate_execution(meta,direction,price,now_ms):
    """Fail closed if an order plan differs from the fixed target/closed setup."""
    try:
        c=meta['v6_candidate'];bar=int(c['ts'])
        if c['side']!=direction or not 0<=now_ms-bar<=cfg.ENTRY_WINDOW_MS:
            return False
        # Check the actual price being used against original structural/gap constraints.
        observed,why=research.entry_at_open(c,float(price))
        if not observed or why!="PASS":return False
        limit=float(meta['limit_price']);plan,reason=fixed_plan(c,limit)
        if not plan or reason!="PASS":return False
        return (meta.get('selected_strategy')==cfg.MODULE and
                math.isclose(float(meta['stop_loss']),plan['sl'],rel_tol=1e-8) and
                math.isclose(float(meta['tp1_price']),plan['tp1'],rel_tol=1e-8) and
                math.isclose(float(meta['take_profit']),plan['tp'],rel_tol=1e-8) and
                float(meta['tp1_close_pct'])==cfg.TP1_TRIM and float(meta['tp1_lock_r'])==cfg.LOCK_R)
    except (KeyError,ValueError,TypeError,OverflowError):return False

def evaluate_closed(b,h):
    c=research.context(h[-100:]);f=research.features(b[-100:],c)
    d,p=research.decide(f,PROFILE)
    d=dict(d,regime=d.get('context','WAIT_DATA'),profile=PROFILE.name)
    if p:
        preview,why=fixed_plan(p,p['signal_close'])
        if preview:
            d.update(net_rr=preview['net_rr'],sl_pct=100*preview['risk']/preview['entry'],preview_plan=preview)
        if why!="PASS":d['reason']="NET_RR" if why=="NET_RR" else why;p=None
    # An actionable preview only for near-confirmed pullbacks; no fabricated
    # entry signal. Preview must satisfy the exact new targets and cost gate.
    elif d.get('reason') in ('WATCH_MICRO_BOS','WATCH_QUALITY') and f.get('touches'):
        t=next((x for x in f['touches'] if x['age']<PROFILE.touch_bars and x['any_rejection']),None)
        if t:
            s=f['trend'];c=dict(module=cfg.MODULE,side=f['side'],sign=s,signal_close=f['signal_close'],level=f['micro_level'],
                atr=f['m15_atr'],m15_atr=f['m15_atr'],h1_atr=f['h1_atr'],structural_stop=t['extreme']-s*.15*f['m15_atr'],ts=f['ts'])
            preview,why=fixed_plan(c,c['signal_close'])
            if preview:
                d.update(net_rr=preview['net_rr'],sl_pct=100*preview['risk']/preview['entry'])
                if why=="PASS":d['preview_plan']=preview
                else:d['watch_risk']=why
    return d,p

class SentinelV6PaperStrategy(SentinelStructureStrategy):
    VERSION=cfg.VERSION
    def __init__(self,symbol):
        super().__init__(symbol)
        self.display_name=f"SentinelV6({symbol})"
        self._v6_candidate=None;self._v6_submitted=None;self._v6_last_exit_ms=0
        self._v6_consumed_bar=None;self._legacy_version=None
        self._v6_peak_r=0.

    def restore_quant_position(self,saved):
        super().restore_quant_position(saved)
        if saved.get("module")==cfg.MODULE:
            self.quant_module=cfg.MODULE
            self.quant_trim=float(saved.get('tp1_close_pct') or cfg.TP1_TRIM)
            self._v6_consumed_bar=self.quant_bar;self._legacy_version=None
            self._v6_peak_r=max(0.,float(saved.get("v6_peak_r") or 0.))
        else:self._legacy_version=saved.get("quant_version")
        self._v6_candidate=None;self._v6_submitted=None

    def restore_v6_cooldown(self,outcomes):
        close_times=[int(o.get('ts') or 0) for o in outcomes if
                     o.get('symbol')==self.symbol and not o.get('virtual') and o.get('paper_mode') is not False
                     and str(o.get('strategy','')).startswith('SentinelV')]
        self._v6_last_exit_ms=max([self._v6_last_exit_ms,*close_times])

    def record_closed_trade(self,*args,**kwargs):
        super().record_closed_trade(*args,**kwargs)
        self._v6_last_exit_ms=int(time.time()*1000);self._v6_consumed_bar=self.quant_bar
        self._v6_candidate=None;self._v6_submitted=None;self._v6_peak_r=0.

    def cancel_pending_entry(self,reason=""):
        c=self._v6_submitted if self._pending_entry else None
        self._v6_submitted=None
        # No legacy V3 pending resumption; retry only known pre-submit rejects.
        SentinelQuantStrategy.cancel_pending_entry(self,reason)
        if c and reason in ("post-restart warmup suppressed entry","LIMIT_NOT_MARKETABLE_OR_INVALIDATED",
                            "LIMIT_TOUCH_NO_LONGER_VALID","FRESH_SIDE_QUOTE_UNAVAILABLE","FRESH_QUOTE_UNAVAILABLE","SPREAD_TOO_WIDE"):
            if 0<=int(time.time()*1000)-c['ts']<=cfg.ENTRY_WINDOW_MS:
                self._v6_candidate=c;self._v6_consumed_bar=None

    async def analyze(self,candles,current_price,mtf_candles=None):
        # Preserve old module management; never generate another V3 order on V6.
        if self._open_position and self.quant_module!=cfg.MODULE and not self._pending_entry:
            old=await super().analyze(candles,current_price,mtf_candles)
            if self._legacy_version and (old.metadata or {}).get("engine")=="SENTINEL_QUANT":
                old.metadata=dict(old.metadata,version=self._legacy_version)
            return old
        now=int(time.time()*1000)
        b=closed(candles,TF,now);h=closed((mtf_candles or {}).get('1h'),4*TF,now)
        if not b or not h or not 0<=now-(b[-1].timestamp+TF)<=TF+90_000 or not 0<=b[-1].timestamp+TF-(h[-1].timestamp+4*TF)<4*TF:
            self._v6_candidate=None;self.quant_bar=None
            self.quant_diag=dict(regime='WAIT_DATA',reason='STALE_OR_MISSING')
            return self._quant_hold(current_price,'STALE_OR_MISSING')
        self._latest_15m=b
        bar=b[-1].timestamp
        cooldown_remaining=self._v6_last_exit_ms+cfg.COOLDOWN_MS-now
        if not self._open_position and cooldown_remaining>0:
            self._v6_candidate=None;self.quant_bar=bar
            self.quant_diag=dict(regime='COOLDOWN',reason='POST_EXIT_COOLDOWN',cooldown_remaining_min=math.ceil(cooldown_remaining/60_000))
            return self._quant_hold(current_price,'POST_EXIT_COOLDOWN')
        if bar!=self.quant_bar or self.quant_diag.get("reason")=="POST_EXIT_COOLDOWN":
            self.quant_bar=bar
            self.quant_diag,c=evaluate_closed(b,h)
            self._v6_candidate=None if self._open_position else c
        if self._open_position:return self._quant_hold(current_price,'MANAGING_V6_POSITION')
        c=self._v6_candidate
        if not c:return self._quant_hold(current_price,self.quant_diag.get('reason','WAIT_SETUP'))
        if not 0<=now-c['ts']<=cfg.ENTRY_WINDOW_MS or self._v6_consumed_bar==bar or c['ts']<self._v6_last_exit_ms+cfg.COOLDOWN_MS:
            self._v6_candidate=None;return self._quant_hold(current_price,'ENTRY_WINDOW_EXPIRED')
        s=c['sign'];px=float(current_price)
        # Marketable capped PAPER limit. Actual fresh side quote checked again
        # by TradingBot before order submission. Never chase a later bar.
        limit=px+s*min(.0003*px,.10*c['m15_atr'])
        p,why=fixed_plan(c,limit)
        if not p or why!="PASS":
            if p:self.quant_diag.update(net_rr=p['net_rr'],sl_pct=100*p['risk']/p['entry'])
            if why in ('NET_RR','SL_DISTANCE','STRUCTURE_INVALID'):self._v6_candidate=None
            return self._quant_hold(current_price,why)
        self._open_position=c['side'];self._pending_entry=True
        self._v6_submitted=c;self._v6_candidate=None;self._v6_consumed_bar=bar
        self.quant_diag.update(reason='LIMIT_ARMED',net_rr=p['net_rr'],sl_pct=100*p['risk']/p['entry'])
        meta=dict(engine='SENTINEL_QUANT',strategy='SENTINEL_V9',version=cfg.VERSION,
                  selected_strategy=cfg.MODULE,setup_family=cfg.MODULE,entry_trigger='CONFIRMED_RETEST',
                  structure_trigger='M15_PULLBACK_REJECTION_MICRO_BOS',market_regime=self.quant_diag.get('regime'),setup_score=.8,
                  veto='PASS',stop_loss=p['sl'],take_profit=p['tp'],tp1_price=p['tp1'],limit_price=p['entry'],
                  rr_ratio=cfg.TP2_R,tp1_r=cfg.TP1_R,net_rr=p['net_rr'],tp1_close_pct=cfg.TP1_TRIM,tp1_lock_r=cfg.LOCK_R,
                  target_tier='FIXED_V6_DUAL_TP',tp2_source='V6_FIXED_R',quant=dict(self.quant_diag),v6_candidate=dict(c))
        return Signal(SignalType.BUY if s==1 else SignalType.SELL,self.symbol,p['entry'],0.,'V6 EMA PULLBACK / MICRO BOS',.8,meta)

    def observe_v6_progress(self,current_price):
        """Maximum observed favorable excursion, measured in original gross R."""
        if self.quant_module!=cfg.MODULE or not self._open_position or not self._initial_risk:
            return None
        if not math.isfinite(current_price) or current_price<=0:return None
        sign=1 if self._open_position=='long' else -1
        self._v6_peak_r=max(self._v6_peak_r,sign*(current_price-self._entry_price)/self._initial_risk)
        return self._v6_peak_r

    def tick_open_position(self,current_price,position_key=None):
        if self.quant_module!=cfg.MODULE:return super().tick_open_position(current_price,position_key)
        if not self._open_position or not self._initial_risk:return None
        peak=self.observe_v6_progress(current_price)
        if peak is None:return None
        s=1 if self._open_position=='long' else -1
        if not self._tp1_done and self.quant_tp1 is not None and s*(current_price-self.quant_tp1)>=0:
            self._tp1_done=True
            lock=self._entry_price+s*cfg.LOCK_R*self._initial_risk
            if self.quant_stop is not None:lock=max(lock,self.quant_stop) if s==1 else min(lock,self.quant_stop)
            return PositionUpdate(action='partial_tp',close_pct=self.quant_trim,new_sl=lock,reason='V6 TP1 1.22R trim50%')
        if (not self._tp1_done and self.quant_opened and time.time()*1000-self.quant_opened>=cfg.TIME_STOP_MS
                and peak<cfg.TIME_STOP_MIN_MFE_R and not math.isclose(peak,cfg.TIME_STOP_MIN_MFE_R,abs_tol=1e-9)):
            return PositionUpdate(action='close',close_pct=1.,reason=f'V6 QUANT_NO_FOLLOW_THROUGH_EXIT (2h MFE={peak:.2f}R < 0.60R)')
        # Fixed TP2 only. NO Chandelier or ATR trail on V6 positions.
        return PositionUpdate(action='hold')

    def adaptive_position_update(self,position,*,paper,now_ms=None):
        if self.quant_module!=cfg.MODULE:
            result=super().adaptive_position_update(position,paper=paper,now_ms=now_ms)
            if self._legacy_version and self.quant_health:self.quant_health["model"]=self._legacy_version
            return result
        self.quant_stop=position.get('stop_loss')
        if not self._latest_15m or self.quant_bar is None or not self._initial_risk or self.quant_stop is None:
            self.quant_health={};return None
        if self.quant_diag.get('regime') in ('WAIT_DATA','WARMUP'):
            self.quant_health={};return None
        s=1 if position['side']=='long' else -1
        r=s*(self._latest_15m[-1].close-position['entry'])/self._initial_risk
        locked=s*(self.quant_stop-position['entry'])>=0
        risk=40 if locked or r>=0 else 20 if r>-.5 else 0
        reg=self.quant_diag.get('regime','NEUTRAL')
        fit=30 if reg==position['side'].upper() else 15 if reg=='NEUTRAL' else 0
        age=(time.time()*1000-self.quant_opened)/TF if self.quant_opened else 0
        progress=30 if r>=.5 else 20 if r>=0 else 10 if age<4 else 0
        score=risk+fit+progress
        self.quant_health=dict(model=cfg.VERSION,score=score,label='HEALTHY' if score>=75 else 'CAUTION' if score>=50 else 'WEAK' if score>=30 else 'CRITICAL',
                               regime=reg,r=r,risk=risk,fit=fit,progress=progress,age=age,decision='HOLD',bar_close=self.quant_bar+TF)
        return None

def replay_v6(candles,hourly,symbol,now_ms):
    from collections import Counter
    b=closed(candles,TF,now_ms);h=closed(hourly,4*TF,now_ms);counts=Counter();checked=0
    for i in range(max(99,len(b)-96),len(b)):
        aligned=[x for x in h if x.timestamp+4*TF<=b[i].timestamp+TF]
        if len(aligned)<60:continue
        d,p=evaluate_closed(b[max(0,i-99):i+1],aligned[-100:]);checked+=1
        counts[d['reason']]+=1
    from ..sentinel_log_format import label,symbol_short
    return f'[{label(cfg.VERSION)} | REPLAY] {symbol_short(symbol)} | Closed15M={checked} | Eligible={counts.pop("CANDIDATE",0)} | '+', '.join(f'{k}={v}' for k,v in sorted(counts.items()))+' | read-only setups; no fills or PnL'
