"""Sentinel V5.3 TRI-STRATEGY PAPER. Frozen Hunter + native V5.2 runners.
No new live path. All candidates share the existing account/portfolio guards.
"""
import math,time,datetime
from zoneinfo import ZoneInfo
from .base import Signal,SignalType
from .sentinel_quant_strategy import closed,TF,FEE,net_rr
from . import sentinel_momentum_runner_v5 as v5,sentinel_momentum_runner_v51 as v51,sentinel_fib_v52 as fib
from .sentinel_v51_runtime import PROFILE,post_close_eligible
from .sentinel_v52_runtime import SentinelV52PaperStrategy
from . import smc_reversal_v11 as h11,smc_reversal_v12 as hunter
from . import hybrid_regime_v11 as hybrid
from .hybrid_regime_observer import plan as hybrid_price_plan
import pandas as pd
from ..engines.position_manager import PositionUpdate
from .. import sentinel_v51_config as cfg

M5=cfg.M5
# Frozen research profile ebe14a32... (no tuning against validation).
HSET=hunter.SetupConfig("BALANCED_RETEST","support",.382,.786,.50,False,9,16,3)
HRISK=hunter.RiskConfig("MACRO_BAL",3.,5.,.25,1.35,0,room_mode="macro")
PRIORITY={m:i for i,m in enumerate(cfg.TRI_MODULES)}

def candidate_choice(d,f,h,r=None):
    cs=[c for c in (d,f,h,r) if c]
    if len({c["side"] for c in cs})>1:return None,"HARD_VETO_WAIT_NEXT_BAR"
    return (min(cs,key=lambda c:PRIORITY[c["module"]]),"CANDIDATE") if cs else (None,"WAIT_SETUP")

def hunter_session(symbol,now_ms):
    if str(symbol).split("/")[0].upper() in ("BTC","SOL"):return True
    if str(symbol).split("/")[0].upper() not in ("XAU","CL"):return False
    ny=datetime.datetime.fromtimestamp(now_ms/1000,datetime.timezone.utc).astimezone(ZoneInfo("America/New_York"))
    if (ny.month,ny.day)==(12,25):return False
    d,h=ny.weekday(),ny.hour
    return (d<4 and h!=17) or (d==4 and h<17) or (d==6 and h>=18)

def _to_hunter(bars,tf):
    return [h11.Bar((int(b.timestamp)+tf)//1000,b.open,b.high,b.low,b.close,b.volume) for b in bars]

def hunter_entry(c,price,fee=FEE):
    """Reprice fixed-target plan; never apply the runner's 2.5R reference."""
    try:
        if c["module"]!=cfg.HUNTER_MODULE or c["side"] not in ("long","short"):return None,"INVALID_MODULE"
        p=c["hunter"];sg=1 if c["side"]=="long" else -1
        if sg!=c["sign"] or p["side"]!=c["side"].upper() or int(c["ts"])!=int(p["asof"])*1000:return None,"INVALID_PLAN"
        values=(float(price),float(c["signal_close"]),float(c["atr"]),float(p["entry"]),float(p["atr"]),float(p["extreme"]))
        if not all(math.isfinite(v) and v>0 for v in values) or not math.isclose(c["signal_close"],p["entry"]) or not math.isclose(c["atr"],p["atr"]):return None,"INVALID_PLAN"
        # Exact frozen price-plan and next-quote gap rule from comparison.
        why,ref=hunter.price_plan(p,HRISK,entry=p["entry"],cost_price=2*(fee+.0001)*p["entry"])
        if not ref:return None,why
        if abs(float(price)-p["entry"])>.25*ref["risk"]:return None,"HUNTER_ENTRY_GAP"
        why,x=hunter.price_plan(p,HRISK,entry=float(price),cost_price=2*(fee+.0001)*float(price))
        if not x:return None,why
        # Honest cost-aware fixed RR is descriptive; not runner gate.
        x["net_rr_reference"]=net_rr(x["entry"],x["sl"],x["tp"],c["side"],fee=fee)
        if not math.isfinite(x["net_rr_reference"]) or x["net_rr_reference"]<=0:return None,"NET_RR"
        return dict(c,**x,tp1=None,tp2=x["tp"]),"PASS"
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError):return None,"INVALID_PLAN"

def hybrid_symbol(symbol):
    return str(symbol).split("/")[0].upper()+"USDT"

def hybrid_session(symbol,t):
    sym=hybrid_symbol(symbol)
    return sym in hybrid.COST_CAPS and hybrid.allowed_session(sym,pd.to_datetime(t,unit="ms",utc=True))

def hybrid_entry(c,price,fee=FEE):
    try:
        if c.get("module")!=cfg.HYBRID_MODULE or c["side"] not in ("long","short"):return None,"INVALID_MODULE"
        sig=c["hybrid"];sg=1 if c["side"]=="long" else -1
        if c["sign"]!=sg or sig["side"]!=sg or sig["mode"] not in ("TREND","RANGE"):return None,"INVALID_PLAN"
        if not math.isclose(c["signal_close"],sig["signal"]) or not math.isclose(c["atr"],sig["atr"]):return None,"INVALID_PLAN"
        ref,why=hybrid_price_plan(hybrid_symbol(c["symbol"]),sig,float(sig["signal"]))
        if not ref:return None,why
        x,why=hybrid_price_plan(hybrid_symbol(c["symbol"]),sig,float(price))
        if not x:return None,why
        rr=net_rr(x["entry"],x["sl"],x["tp"],c["side"],fee=fee)
        if not math.isfinite(rr) or rr<=0:return None,"NET_RR"
        return dict(c,**x,risk=abs(x["entry"]-x["sl"]),net_rr_reference=rr,tp1=None,tp2=x["tp"]),"PASS"
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError):return None,"INVALID_PLAN"

def validate_hybrid_execution(meta,direction,price,now_ms,*,last_exit_ms=0):
    try:
        c=meta["v51_candidate"]
        if meta.get("version")!=cfg.TRI_VERSION or c["module"]!=cfg.HYBRID_MODULE or meta.get("selected_strategy")!=cfg.HYBRID_MODULE or c["side"]!=direction:return False
        t=int(c["ts"])
        if t%TF or not 0<=now_ms-t<=cfg.ENTRY_WINDOW_MS or not post_close_eligible(last_exit_ms,t):return False
        if not hybrid_session(c["symbol"],t) or not hybrid_session(c["symbol"],now_ms):return False
        if meta.get("veto")!="PASS" or not hybrid_entry(c,price)[0]:return False
        p,why=hybrid_entry(c,float(meta["limit_price"]))
        return bool(p and why=="PASS" and meta.get("runner_mode")=="fixed_single" and
                    math.isclose(float(meta["stop_loss"]),p["sl"],rel_tol=1e-8) and math.isclose(float(meta["take_profit"]),p["tp2"],rel_tol=1e-8) and
                    meta.get("tp1_price") is None and float(meta["tp1_close_pct"])==0. and
                    float(meta["rr_ratio"])==cfg.HYBRID_TP_R and float(meta["tp1_lock_r"])==0.)
    except (KeyError,TypeError,ValueError,OverflowError):return False

def hybrid_diagnose(symbol,m15,h1,t):
    if not hybrid_session(symbol,t):return dict(reason="HYBRID_SESSION",regime="WAIT"),None
    try:
        d,c=hybrid.evaluate(hybrid.closed_frame(m15,15,t),hybrid.closed_frame(h1,60,t),hybrid_symbol(symbol),pd.to_datetime(t,unit="ms",utc=True))
        if not c:return d,None
        sg=int(c["side"]);candidate=dict(module=cfg.HYBRID_MODULE,symbol=symbol,side="long" if sg==1 else "short",sign=sg,signal_close=c["signal"],atr=c["atr"],ts=t,hybrid=c)
        x,why=hybrid_entry(candidate,c["signal"])
        d["reason"]="CANDIDATE" if x else why
        if x:d.update(entry=x["entry"],sl=x["sl"],tp=x["tp2"],cost_r=x["costR"],net_rr_reference=x["net_rr_reference"])
        return d,candidate if x else None
    except (KeyError,TypeError,ValueError,OverflowError,ZeroDivisionError) as e:
        return dict(reason="HYBRID_DATA_"+type(e).__name__,regime="WAIT_DATA"),None

def entry_at_open(c,price):
    if c.get("module")==cfg.HYBRID_MODULE:return hybrid_entry(c,price)
    if c.get("module")==cfg.HUNTER_MODULE:return hunter_entry(c,price)
    return v5.entry_at_open(c,price) if c.get("module")==cfg.MODULE else fib.entry_at_open(c,price)

def validate_hunter_execution(meta,direction,price,now_ms,*,last_exit_ms=0):
    try:
        c=meta["v51_candidate"]
        if meta.get("version")!=cfg.TRI_VERSION or c["module"]!=cfg.HUNTER_MODULE or meta.get("selected_strategy")!=cfg.HUNTER_MODULE or c["side"]!=direction:return False
        if int(c["ts"])%M5 or not 0<=now_ms-int(c["ts"])<=cfg.ENTRY_WINDOW_MS or not post_close_eligible(last_exit_ms,int(c["ts"])):return False
        if not hunter_session(c["symbol"],int(c["ts"])) or not hunter_session(c["symbol"],now_ms):return False
        if meta.get("veto")!="PASS" or not hunter_entry(c,price)[0]:return False
        p,why=hunter_entry(c,float(meta["limit_price"]))
        return bool(p and why=="PASS" and meta.get("runner_mode")=="fixed_single" and
                    math.isclose(float(meta["stop_loss"]),p["sl"],rel_tol=1e-8) and
                    math.isclose(float(meta["take_profit"]),p["tp2"],rel_tol=1e-8) and
                    meta.get("tp1_price") is None and float(meta["tp1_close_pct"])==0. and
                    float(meta["rr_ratio"])==cfg.HUNTER_TP_R and float(meta["tp1_lock_r"])==0.)
    except (KeyError,TypeError,ValueError,OverflowError):return False

def hunter_diagnose(symbol,m5,m15,h1,h4,t):
    if not hunter_session(symbol,t):return dict(reason="HUNTER_SESSION",regime="NEUTRAL"),None
    if min(len(m5),len(m15),len(h1),len(h4))<40 or len(m5)<50:
        return dict(reason="HUNTER_WARMUP",regime="WAIT_DATA",bars5=len(m5),bars15=len(m15),bars1h=len(h1),bars4h=len(h4)),None
    # Use latest closed decision only; don't resubmit an earlier setup.
    plans=hunter.scan(_to_hunter(m5,M5),_to_hunter(m15,TF),_to_hunter(h1,v5.HOUR),_to_hunter(h4,v5.FOUR),
                      start=t//1000,asof=t//1000,config=HSET)
    d=dict(reason="WAIT_SWEEP_MSS_FIB_RETEST",regime="NEUTRAL",bars5=len(m5),bars15=len(m15),bars1h=len(h1),bars4h=len(h4))
    if not plans or plans[-1]["asof"]!=t//1000:return d,None
    p=plans[-1];side=p["side"].lower()
    d.update(regime=p["side"],side=side,h1=p["h1"],m15=p["m15"],h4=p["h4"],zone=p["zone"],zone_low=p["zone_bounds"][0],zone_high=p["zone_bounds"][1],
             fib_low=p["fib"][0],fib_high=p["fib"][1],sweep=p["extreme"],atr=p["atr"],trigger=p["trigger"],**p["quality"])
    c=dict(module=cfg.HUNTER_MODULE,symbol=symbol,side=side,sign=1 if side=="long" else -1,
           signal_close=p["entry"],atr=p["atr"],ts=t,hunter=p)
    x,why=hunter_entry(c,p["entry"])
    d["reason"]="CANDIDATE" if x else why
    if x:d.update(entry=x["entry"],sl=x["sl"],tp=x["tp2"],cost_r=x["cost_r"],net_rr_reference=x["net_rr_reference"])
    return d,c if x else None

class SentinelV53PaperStrategy(SentinelV52PaperStrategy):
    VERSION=cfg.TRI_VERSION
    entry_tf="5m"
    def __init__(self,symbol):
        super().__init__(symbol)
        self.display_name=f"SentinelV5.3({symbol})"
        self._m5=None;self._h_diag={};self._h_candidate=None;self._r_diag={};self._r_candidate=None;self._position_entry_version=None
    def merge_history(self,key,rows,limit):
        if key!="5m":return super().merge_history(key,rows,limit)
        by={int(x.timestamp):x for x in self._history_cache.get(key,[])}
        by.update({int(x.timestamp):x for x in rows})
        result=[by[k] for k in sorted(by)[-limit:]];self._history_cache[key]=result
        return result
    def restore_quant_position(self,saved):
        super().restore_quant_position(saved)
        self._position_entry_version=saved.get("quant_version")
        if saved.get("module") in cfg.FIXED_MODULES:
            self.quant_module=saved.get("module");self.quant_tp1=None;self.quant_trim=0.
            self._legacy_version=None
    def record_closed_trade(self,*a,**kw):
        super().record_closed_trade(*a,**kw)
        self._consumed_bar=self._m5;self._position_entry_version=None
    def tick_open_position(self,current_price,position_key=None):
        if self.quant_module in cfg.FIXED_MODULES:
            # Generic hard SL/TP processed first. Hybrid has its research 24h time stop.
            if self.quant_module==cfg.HYBRID_MODULE and self.quant_opened and time.time()*1000-self.quant_opened>=cfg.HYBRID_TIME_STOP_MS:
                return PositionUpdate(action="close",close_pct=1.,reason="HYBRID_REGIME_TIME_EXIT")
            return PositionUpdate(action="hold")
        return super().tick_open_position(current_price,position_key)
    def adaptive_position_update(self,position,*,paper,now_ms=None):
        if self.quant_module not in cfg.FIXED_MODULES:
            result=super().adaptive_position_update(position,paper=paper,now_ms=now_ms)
            if self.quant_health and self._position_entry_version in cfg.MOMENTUM_VERSIONS:
                self.quant_health["model"]=self._position_entry_version
            return result
        self.quant_stop=position.get("stop_loss")
        rows=getattr(self,"_latest_5m",None)
        if not rows or not self._initial_risk or not self.quant_stop:
            self.quant_health={};return None
        s=1 if position["side"]=="long" else -1
        r=s*(rows[-1].close-position["entry"])/self._initial_risk
        risk=40 if r>=0 else 20 if r>-.5 else 0
        progress=30 if r>=.5 else 20 if r>=0 else 10
        fit=15;score=risk+progress+fit
        self.quant_health=dict(model=self.VERSION,score=score,label="HEALTHY" if score>=75 else "CAUTION" if score>=50 else "WEAK" if score>=30 else "CRITICAL",
                               regime="HYBRID_FIXED" if self.quant_module==cfg.HYBRID_MODULE else "HUNTER_FIXED",r=r,risk=risk,fit=fit,progress=progress,decision="HOLD_FIXED_SL_TP",bar_close=rows[-1].timestamp+M5)
        return None
    async def analyze(self,candles,current_price,mtf_candles=None):
        if self._open_position and self.quant_module not in cfg.TRI_MODULES and not self._pending_entry:
            return await super().analyze(candles,current_price,mtf_candles)
        now=int(time.time()*1000);mtf=mtf_candles or {}
        b=closed(candles,TF,now);h=closed(mtf.get("1h"),v5.HOUR,now);f=closed(mtf.get("4h"),v5.FOUR,now)
        m=closed(mtf.get("5m"),M5,now)
        if b and h and f:
            bar=b[-1].timestamp+TF;hour=h[-1].timestamp+v5.HOUR
            self._latest_15m=b;self._latest_1h=h
            if hour!=self._hour and 0<=bar-hour<v5.HOUR and 0<=hour-(f[-1].timestamp+v5.FOUR)<v5.FOUR:
                self._hour=hour;self._trail=v5.trail_levels(h[-100:])
                self._d_diag,self._d_candidate=v51.evaluate(h[-100:],f[-100:],PROFILE)
            if bar!=self._m15 and 0<=bar-hour<v5.HOUR:
                self._m15=bar;self._f_diag,self._f_candidate=fib.evaluate(b,h)
                self._r_diag,self._r_candidate=hybrid_diagnose(self.symbol,b,h,bar)
        if not b or not h or not f or not m:
            self._candidate=None;self.quant_bar=None;self.quant_diag=dict(reason="STALE_OR_MISSING_M5_MTF",regime="WAIT_DATA",donchian=self._d_diag,fib=self._f_diag,hunter={"reason":"WAIT_DATA"},hybrid={"reason":"WAIT_DATA"})
            return self._quant_hold(current_price,"STALE_OR_MISSING_M5_MTF")
        decision=m[-1].timestamp+M5;bar=b[-1].timestamp+TF;hour=h[-1].timestamp+v5.HOUR
        if not(0<=now-decision<M5 and 0<=decision-bar<TF and 0<=bar-hour<v5.HOUR and 0<=hour-(f[-1].timestamp+v5.FOUR)<v5.FOUR):
            self._candidate=None;self.quant_bar=None;self.quant_diag=dict(reason="STALE_OR_MISSING_M5_MTF",regime="WAIT_DATA",donchian=self._d_diag,fib=self._f_diag,hunter={"reason":"WAIT_DATA"},hybrid={"reason":"WAIT_DATA"})
            return self._quant_hold(current_price,"STALE_OR_MISSING_M5_MTF")
        self._latest_5m=m;self.quant_bar=decision-M5
        if decision!=self._m5:
            self._m5=decision
            self._h_diag,self._h_candidate=hunter_diagnose(self.symbol,m,b,h,f,decision)
            dc=self._d_candidate if hour==decision else None;fc=self._f_candidate if bar==decision else None;hc=self._h_candidate
            rc=self._r_candidate if bar==decision else None
            c,why=candidate_choice(dc,fc,hc,rc)
            self._candidate=None if self._open_position else c
            self.quant_diag=dict(self._d_diag,reason=why,regime=self._d_diag.get("context","WAIT_DATA"),
                    donchian=dict(self._d_diag),fib=dict(self._f_diag),hunter=dict(self._h_diag),hybrid=dict(self._r_diag),
                    veto="BLOCK" if why.startswith("HARD_VETO") else "PASS" if c else "WAIT",
                    donchian_candidate=dc["side"] if dc else None,fib_candidate=fc["side"] if fc else None,
                    hunter_candidate=hc["side"] if hc else None,hybrid_candidate=rc["side"] if rc else None,selected_module=c["module"] if c else None,
                    closed_m5=decision,closed_m15=bar,closed_h1=hour)
            if c and c["module"]!=cfg.MODULE:self.quant_diag["regime"]=(self._r_diag if c["module"]==cfg.HYBRID_MODULE else self._h_diag if c["module"]==cfg.HUNTER_MODULE else self._f_diag).get("regime","NEUTRAL")
        if self._open_position:
            self.quant_diag["regime"]=self._r_diag.get("regime","NEUTRAL") if self.quant_module==cfg.HYBRID_MODULE else self._h_diag.get("regime","NEUTRAL") if self.quant_module==cfg.HUNTER_MODULE else self._f_diag.get("regime","NEUTRAL") if self.quant_module==cfg.FIB_MODULE else self._d_diag.get("context","NEUTRAL")
            return self._quant_hold(current_price,"MANAGING_HYBRID_FIXED_SL_TP" if self.quant_module==cfg.HYBRID_MODULE else "MANAGING_HUNTER_FIXED_SL_TP" if self.quant_module==cfg.HUNTER_MODULE else "MANAGING_MOMENTUM_RUNNER")
        if not post_close_eligible(self._last_exit_ms,now):
            self._candidate=None;self.quant_diag["cooldown_remaining_min"]=math.ceil((self._last_exit_ms+cfg.COOLDOWN_MS-now)/60000)
            return self._quant_hold(current_price,"POST_EXIT_COOLDOWN")
        c=self._candidate
        if not c:return self._quant_hold(current_price,self.quant_diag.get("reason","WAIT_SETUP"))
        if not 0<=now-c["ts"]<=cfg.ENTRY_WINDOW_MS or self._consumed_bar==decision or not post_close_eligible(self._last_exit_ms,c["ts"]):
            self._candidate=None;return self._quant_hold(current_price,"ENTRY_WINDOW_EXPIRED")
        sg=c["sign"];px=float(current_price)
        if not math.isfinite(px) or px<=0:return self._quant_hold(current_price,"INVALID_PRICE")
        limit=px+sg*min(.0003*px,.10*c["atr"])
        p,why=entry_at_open(c,limit)
        if not p:self._candidate=None;return self._quant_hold(current_price,why)
        self._candidate=None;self._submitted=c;self._consumed_bar=decision
        self._open_position=c["side"];self._pending_entry=True
        module=c["module"];fixed=module in cfg.FIXED_MODULES;rr_fixed=cfg.HYBRID_TP_R if module==cfg.HYBRID_MODULE else cfg.HUNTER_TP_R
        self.quant_diag.update(net_rr=p["net_rr_reference"],sl_pct=100*p["risk"]/p["entry"],cost_r=p.get("cost_r",p.get("costR")),reason="LIMIT_ARMED")
        trigger="M15_HYBRID_"+c["hybrid"]["mode"] if module==cfg.HYBRID_MODULE else "M5_SMC_SWEEP_MSS_FIB_REJECTION" if fixed else "H1_DONCHIAN_BREAKOUT" if module==cfg.MODULE else "M15_EMA10_50_200_FIB_RETEST"
        meta=dict(engine="SENTINEL_QUANT",strategy="SENTINEL_V9",version=self.VERSION,
            selected_strategy=module,setup_family=module,entry_trigger="CONFIRMED_RETEST",structure_trigger=trigger,
            market_regime=self.quant_diag.get("regime"),setup_score=.8,veto="PASS",
            stop_loss=p["sl"],take_profit=p["tp2"],tp1_price=None if fixed else p["tp1"],limit_price=p["entry"],
            rr_ratio=rr_fixed if fixed else cfg.TP2_R,tp1_r=None if fixed else cfg.TP1_R,net_rr=p["net_rr_reference"],
            tp1_close_pct=0. if fixed else cfg.TP1_TRIM,tp1_lock_r=0. if fixed else cfg.LOCK_R,
            target_tier="HYBRID_FIXED_1.50R" if module==cfg.HYBRID_MODULE else "HUNTER_FIXED_1.35R" if fixed else "CHANDELIER_22_3_RUNNER",
            tp2_source="FIXED_SINGLE_TARGET" if fixed else "NET_RR_REFERENCE_ONLY",runner_mode="fixed_single" if fixed else "chandelier",
            quant=dict(self.quant_diag),v51_candidate=dict(c))
        return Signal(SignalType.BUY if sg==1 else SignalType.SELL,self.symbol,p["entry"],0.,"V5.3 "+module,.8,meta)
