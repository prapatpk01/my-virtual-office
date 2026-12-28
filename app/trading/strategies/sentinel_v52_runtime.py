"""V5.2 PAPER: 1H Donchian or M15 EMA/Fib, one shared book, no LIVE."""
import math,time,logging
from .base import Signal,SignalType
from .sentinel_quant_strategy import closed,TF
from . import sentinel_momentum_runner_v5 as v5,sentinel_momentum_runner_v51 as v51,sentinel_fib_v52 as fib
from .sentinel_v51_runtime import SentinelV51PaperStrategy,PROFILE,post_close_eligible,validate_execution as validate_v51
from .. import sentinel_v51_config as cfg

def candidate_choice(d,f):
    if d and f and d['side']!=f['side']:return None,'HARD_VETO_WAIT_NEXT_BAR'
    c=d or f
    return c,'CANDIDATE' if c else 'WAIT_SETUP'

def entry_at_open(c,price):
    return v5.entry_at_open(c,price) if c.get('module')==cfg.MODULE else fib.entry_at_open(c,price)

def validate_execution(meta,direction,price,now_ms,*,last_exit_ms=0):
    if meta.get('version')==cfg.VERSION:return validate_v51(meta,direction,price,now_ms,last_exit_ms=last_exit_ms)
    if meta.get('version')==cfg.TRI_VERSION and meta.get('selected_strategy')==cfg.HYBRID_MODULE:
        from .sentinel_v53_runtime import validate_hybrid_execution
        return validate_hybrid_execution(meta,direction,price,now_ms,last_exit_ms=last_exit_ms)
    if meta.get('version')==cfg.TRI_VERSION and meta.get('selected_strategy')==cfg.HUNTER_MODULE:
        from .sentinel_v53_runtime import validate_hunter_execution
        return validate_hunter_execution(meta,direction,price,now_ms,last_exit_ms=last_exit_ms)
    try:
        c=meta['v51_candidate']
        if meta.get('version') not in cfg.DUAL_TRI_VERSIONS or c.get('module') not in cfg.RUNNER_MODULES or meta.get('selected_strategy')!=c['module'] or c['side']!=direction:return False
        tf=v5.HOUR if c['module']==cfg.MODULE else TF
        if int(c['ts'])%tf or not 0<=now_ms-int(c['ts'])<=cfg.ENTRY_WINDOW_MS or not post_close_eligible(last_exit_ms,int(c['ts'])):return False
        if meta.get('veto')!='PASS' or not entry_at_open(c,float(price))[0]:return False
        p,why=entry_at_open(c,float(meta['limit_price']))
        return bool(p and why=='PASS' and meta.get('runner_mode')=='chandelier' and
            math.isclose(float(meta['stop_loss']),p['sl'],rel_tol=1e-8) and math.isclose(float(meta['tp1_price']),p['tp1'],rel_tol=1e-8)
            and math.isclose(float(meta['take_profit']),p['tp2'],rel_tol=1e-8) and float(meta['tp1_close_pct'])==cfg.TP1_TRIM and float(meta['tp1_lock_r'])==cfg.LOCK_R)
    except (KeyError,TypeError,ValueError,OverflowError):return False

class SentinelV52PaperStrategy(SentinelV51PaperStrategy):
    VERSION=cfg.ACTIVE_VERSION
    def __init__(self,symbol):
        super().__init__(symbol)
        self.display_name=f"SentinelV5.2({symbol})";self._m15=None;self._d_diag={};self._d_candidate=None;self._f_diag={};self._f_candidate=None
        self._history_cache={}
    def merge_history(self,key,rows,limit):
        tf={'15m':TF,'1h':v5.HOUR,'4h':v5.FOUR}[key]
        by={int(x.timestamp):x for x in self._history_cache.get(key,[])}
        by.update({int(x.timestamp):x for x in rows})
        result=[by[k] for k in sorted(by)[-limit:]]
        self._history_cache[key]=result
        return result
    def record_closed_trade(self,*a,**kw):
        super().record_closed_trade(*a,**kw);self._consumed_bar=self._m15;self._candidate=None
    async def analyze(self,candles,current_price,mtf_candles=None):
        # Legacy non-runner positions must drain under the original strategy.
        if self._open_position and self.quant_module not in cfg.RUNNER_MODULES and not self._pending_entry:
            return await super().analyze(candles,current_price,mtf_candles)
        now=int(time.time()*1000);mtf=mtf_candles or {}
        b=closed(candles,TF,now);h=closed(mtf.get('1h'),v5.HOUR,now);f=closed(mtf.get('4h'),v5.FOUR,now)
        if not b or not h or not f:
            self._candidate=None;self.quant_bar=None;self.quant_diag=dict(reason='STALE_OR_MISSING',regime='WAIT_DATA')
            return self._quant_hold(current_price,'STALE_OR_MISSING')
        bar=b[-1].timestamp+TF;hour=h[-1].timestamp+v5.HOUR
        if not 0<=now-bar<TF or not 0<=bar-hour<v5.HOUR or not 0<=hour-(f[-1].timestamp+v5.FOUR)<v5.FOUR:
            self._candidate=None;self.quant_bar=None;self.quant_diag=dict(reason='STALE_OR_MISSING',regime='WAIT_DATA')
            return self._quant_hold(current_price,'STALE_OR_MISSING')
        self._latest_15m=b;self._latest_1h=h;self.quant_bar=bar-TF
        if hour!=self._hour:
            self._hour=hour;self._trail=v5.trail_levels(h[-100:])
            self._d_diag,self._d_candidate=v51.evaluate(h[-100:],f[-100:],PROFILE)
        if bar!=self._m15:
            self._m15=bar
            self._f_diag,self._f_candidate=fib.evaluate(b,h)
            # Donchian candidate is eligible only on its exact closed hour.
            dc=self._d_candidate if hour==bar else None;fc=self._f_candidate
            c,why=candidate_choice(dc,fc)
            self._candidate=None if self._open_position else c
            self.quant_diag=dict(self._d_diag,reason=why,regime=self._d_diag.get('context','WAIT_DATA'),
                 donchian=dict(self._d_diag),fib=dict(self._f_diag),veto='BLOCK' if why.startswith('HARD_VETO') else 'PASS' if c else 'WAIT',
                 donchian_candidate=dc['side'] if dc else None,fib_candidate=fc['side'] if fc else None,
                 selected_module=c['module'] if c else None,closed_m15=bar,closed_h1=hour)
            if c and c['module']==cfg.FIB_MODULE:self.quant_diag['regime']=self._f_diag.get('regime','NEUTRAL')
        if self._open_position:
            # Set the source-specific context for health, preserve native runner.
            self.quant_diag['regime']=self._f_diag.get('regime','NEUTRAL') if self.quant_module==cfg.FIB_MODULE else self._d_diag.get('context','NEUTRAL')
            return self._quant_hold(current_price,'MANAGING_MOMENTUM_RUNNER')
        if not post_close_eligible(self._last_exit_ms,now):
            self._candidate=None;self.quant_diag['cooldown_remaining_min']=math.ceil((self._last_exit_ms+cfg.COOLDOWN_MS-now)/60000)
            return self._quant_hold(current_price,'POST_EXIT_COOLDOWN')
        c=self._candidate
        if not c:return self._quant_hold(current_price,self.quant_diag.get('reason','WAIT_SETUP'))
        if not 0<=now-c['ts']<=cfg.ENTRY_WINDOW_MS or self._consumed_bar==bar or not post_close_eligible(self._last_exit_ms,c['ts']):
            self._candidate=None;return self._quant_hold(current_price,'ENTRY_WINDOW_EXPIRED')
        sg=c['sign'];px=float(current_price)
        if not math.isfinite(px) or px<=0:return self._quant_hold(current_price,'INVALID_PRICE')
        limit=px+sg*min(.0003*px,.10*c['atr'])
        p,why=entry_at_open(c,limit)
        if not p:self._candidate=None;return self._quant_hold(current_price,why)
        self._candidate=None;self._submitted=c;self._consumed_bar=bar
        self._open_position=c['side'];self._pending_entry=True
        self.quant_diag.update(net_rr=p['net_rr_reference'],sl_pct=100*p['risk']/p['entry'],cost_r=p.get('cost_r'),reason='LIMIT_ARMED')
        module=c['module'];trigger='H1_DONCHIAN_BREAKOUT' if module==cfg.MODULE else 'M15_EMA10_50_200_FIB_RETEST'
        meta=dict(engine='SENTINEL_QUANT',strategy='SENTINEL_V9',version=cfg.ACTIVE_VERSION,
            selected_strategy=module,setup_family=module,entry_trigger='CONFIRMED_RETEST',structure_trigger=trigger,
            market_regime=self.quant_diag.get('regime'),setup_score=.8,veto='PASS',
            stop_loss=p['sl'],take_profit=p['tp2'],tp1_price=p['tp1'],limit_price=p['entry'],
            rr_ratio=cfg.TP2_R,tp1_r=cfg.TP1_R,net_rr=p['net_rr_reference'],tp1_close_pct=cfg.TP1_TRIM,tp1_lock_r=cfg.LOCK_R,
            target_tier='CHANDELIER_22_3_RUNNER',tp2_source='NET_RR_REFERENCE_ONLY',runner_mode='chandelier',
            quant=dict(self.quant_diag),v51_candidate=dict(c))
        return Signal(SignalType.BUY if sg==1 else SignalType.SELL,self.symbol,p['entry'],0.,'V5.2 '+module,.8,meta)

def replay_v52(candles,hourly,four,symbol,now_ms):
    from .sentinel_v51_runtime import replay_v51
    # Historical Donchian replay + current closed Fib diagnostics only; no extrapolated fills.
    b=closed(candles,TF,now_ms);h=closed(hourly,v5.HOUR,now_ms);d,c=fib.evaluate(b,h)
    return replay_v51(candles,hourly,four,symbol,now_ms).replace('V5.1 | REPLAY','V5.2 | DONCHIAN REPLAY')+f" | FIB latest={d['reason']} | M15={len(b)} H1={len(h)}"
