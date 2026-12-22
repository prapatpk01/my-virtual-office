"""Sentinel Quant V2.2: statistical equilibrium and volatility strategies.

Paper research only. Prior MS1.3 positions retain their original lifecycle.
No moving-average crosses, SMC setup, lookahead, or forced candidate ranking.
"""
from __future__ import annotations
import math
import time
from dataclasses import dataclass
import numpy as np

from .independent_multi_strategy import IndependentMultiStrategy, _bar_start_ms
from .base import Signal, SignalType
from ..engines.position_manager import PositionUpdate
from ..signal_state import PAPER_TAKER_FEE

TF = 900_000
QUANT_MODULES = ("MEAN_REVERSION", "VOLATILITY_EXPANSION")
FEE = max(.0006, PAPER_TAKER_FEE)
EXPANSION_TP1_R = 1.5
EXPANSION_TRIM = .50
EXPANSION_MIN_NET_RR = 1.30
MEAN_MIN_NET_RR = 1.30
RETEST_BARS = 4
BALANCED_ER = .40
COMPRESSION_PERCENTILE = .30
# Conservative round-trip stress reserve, separate from actual paper fees.
EXEC_RESERVE = .0006  # spread/slippage/funding allowance; not an actual funding rate

@dataclass
class Bar:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float

def closed(bars, tf, now):
    out = {}
    for b in bars or []:
        ts = _bar_start_ms(b)
        if ts+tf > now-1500:
            continue
        vals = [float(getattr(b,k)) for k in ("open","high","low","close","volume")]
        o,h,l,c,v = vals
        if not all(math.isfinite(x) for x in vals) or min(o,h,l,c)<=0 or v<0 or h<max(o,c) or l>min(o,c):
            return []
        out[ts] = Bar(ts,*vals)
    return [out[t] for t in sorted(out)]

def aggregate30(bars):
    grouped = {}
    for b in bars:
        grouped.setdefault(b.timestamp//(2*TF)*(2*TF),[]).append(b)
    return [Bar(t,s[0].open,max(b.high for b in s),min(b.low for b in s),s[-1].close,sum(b.volume for b in s))
            for t,s in sorted(grouped.items()) if len(s)==2 and s[0].timestamp==t and s[1].timestamp==t+TF]

def arr(bars, name):
    return np.array([getattr(x,name) for x in bars],dtype=float)

def true_ranges(bars):
    h,l,c=arr(bars,"high"),arr(bars,"low"),arr(bars,"close")
    return np.maximum(h[1:]-l[1:],np.maximum(abs(h[1:]-c[:-1]),abs(l[1:]-c[:-1])))

def efficiency(bars, n=12):
    c=arr(bars[-n-1:],"close")
    path=sum(abs(np.diff(c)))
    return abs(c[-1]-c[0])/path if path>0 else 0.

def equilibrium(bars):
    s=bars[-24:]
    p=(arr(s,"high")+arr(s,"low")+arr(s,"close"))/3
    v=arr(s,"volume")
    if len(s)<24 or sum(v)<=0:
        return None
    mean=float(np.average(p,weights=v))
    sigma=float(np.sqrt(np.average((p-mean)**2,weights=v)))
    return (mean,sigma) if sigma>mean*1e-6 else None

def expansion_target_profile(d):
    """Classify using the completed breakout candle's metrics, not future bars."""
    er, rvol, atr_pct = (float(d.get(k) or 0) for k in ("er","rvol","atr_percentile"))
    if not all(math.isfinite(x) for x in (er,rvol,atr_pct)):
        return "MODERATE", 1.8
    if rvol >= 2.5 and er >= .50 and atr_pct >= .75:
        return "VERY_STRONG", 2.2
    if rvol >= 2.0 and er >= .35 and atr_pct >= .55:
        return "STRONG", 2.0
    return "MODERATE", 1.8


def min_net_rr(module):
    return MEAN_MIN_NET_RR if module == QUANT_MODULES[0] else EXPANSION_MIN_NET_RR


def net_rr(entry, sl, tp, side, tp1=None, fee=FEE, trim=EXPANSION_TRIM):
    sign=1 if side=="long" else -1
    loss=sign*(entry-sl)
    gain=sign*(tp-entry)
    if min(entry,sl,tp,loss,gain)<=0:
        return -1.
    if tp1 is not None:
        first=sign*(tp1-entry)
        if not 0<first<gain or not 0<trim<1: return -1.
        gain=trim*first+(1-trim)*gain
        exit_price=trim*tp1+(1-trim)*tp
    else:
        exit_price=tp
    return (gain-fee*(entry+exit_price)-EXEC_RESERVE*entry)/(loss+fee*(entry+sl)+EXEC_RESERVE*entry)

def risk_size(entry, sl, equity, available, leverage, fee=FEE):
    if min(entry,sl,equity,available,leverage)<=0: return 0.
    loss=abs(entry-sl)+fee*(entry+sl)+EXEC_RESERVE*entry
    return math.floor(min(equity*.005/loss, min(20.,available*.95)*leverage/entry)*1e8)/1e8

def evaluate(b15,h1, *, symbol=""):
    """Only closed, sorted candles. Return diagnostics and setup, no orders."""
    d={"regime":"WARMUP","reason":"INSUFFICIENT_DATA","mean":None,"z":None}
    if len(b15)<100 or len(h1)<60: return d,None
    # Require the latest intraday window to be continuous; after a session gap
    # wait for fresh observations instead of treating overnight gaps as bars.
    # Commodity feeds can have session interruptions. Require 20 fresh,
    # consecutive bars after a gap; crypto retains the strict 48-bar gate.
    # Never fabricate candles; indicators use actual closed observations.
    commodity = str(symbol).split("/")[0].upper() in {"XAU","XAG","CL"}
    required = 20 if commodity else 48
    if any(y.timestamp-x.timestamp!=TF for x,y in zip(b15[-required:-1],b15[-required+1:])):
        d["reason"]="SESSION_GAP_WARMUP";return d,None
    if any(y.timestamp-x.timestamp!=4*TF for x,y in zip(h1[-4:-1],h1[-3:])):
        d["reason"]="SESSION_GAP_WARMUP";return d,None
    eq=equilibrium(aggregate30(b15[:-1]))
    if eq is None: return d,None
    mean,sigma=eq
    tr=true_ranges(b15)
    atr=float(np.mean(tr[-15:-1]))
    htr=true_ranges(h1)
    hatr=float(np.mean(htr[-14:]))
    hist=[float(np.mean(htr[i-14:i])) for i in range(len(htr)-45,len(htr))]
    er=efficiency(h1)
    c=arr(b15,"close");px=float(c[-1]); z=(px-mean)/sigma; prevz=(c[-2]-mean)/sigma
    if min(atr,hatr)<=0: return d,None
    widths=[float(4*np.std(c[i-20:i])/np.mean(c[i-20:i])) for i in range(len(c)-65,len(c))]
    compression=widths[-1]<=float(np.quantile(widths[:-1],COMPRESSION_PERCENTILE))
    prev_atr_pct=float(np.mean(np.array(hist)<=hatr))
    rvol=float(b15[-1].volume/max(np.median(arr(b15[-21:-1],"volume")),1e-12))
    # Absolute extreme or weak-close spike stays blocked. A controlled
    # high-volume breakout may exceed 2.5 ATR but never 3.5 ATR, and
    # hourly shock remains a hard block.
    hi=max(b.high for b in b15[-21:-1]);lo=min(b.low for b in b15[-21:-1])
    breakout=px>hi or px<lo
    last=b15[-1]
    width=max(last.high-last.low,1e-12)
    close_strength=(px-last.low)/width if px>hi else (last.high-px)/width
    bar_ratio=float(tr[-1]/atr)
    hourly_shock=htr[-1]>3*max(float(np.mean(htr[-15:-1])),1e-12)
    controlled_breakout=compression and breakout and rvol>=2 and close_strength>=.75
    shock=bool(hourly_shock or bar_ratio>3.5 or (bar_ratio>2.5 and not controlled_breakout))
    balanced=er<=BALANCED_ER and prev_atr_pct<=.85
    # More selective under elevated volatility/directional efficiency.
    z_trigger=2.2 if prev_atr_pct>=.75 or er>=.35 else 1.8 if prev_atr_pct<=.55 and er<=.25 else 2.0
    d.update(mean=mean,sigma=sigma,z=float(z),prev_z=float(prevz),er=float(er),atr=atr,
             atr_percentile=prev_atr_pct,band_width=widths[-1],rvol=rvol,z_trigger=z_trigger,bar_atr=bar_ratio,
             controlled_breakout=controlled_breakout,
             regime="SHOCK" if shock else "COMPRESSION" if compression else "BALANCED" if balanced else "DIRECTIONAL")
    if shock: d["reason"]="VOLATILITY_SHOCK";return d,None
    if compression and rvol>=1.5 and (px>hi or px<lo):
        side="long" if px>hi else "short"
        d.update(regime="EXPANSION",reason="BREAKOUT_WAIT_RETEST")
        tier, target_r = expansion_target_profile(d)
        return d,dict(module=QUANT_MODULES[1],side=side,level=hi if side=="long" else lo,atr=atr,kind="breakout",ts=b15[-1].timestamp,
                      target_tier=tier,target_r=target_r,tp1_close_pct=EXPANSION_TRIM)
    if compression: d["reason"]="WAIT_EXPANSION";return d,None
    if not balanced: d["reason"]="NOT_BALANCED";return d,None
    side=None
    if prevz<=-z_trigger and -z_trigger<z<=-1 and px>b15[-1].open and px>c[-2]: side="long"
    if prevz>=z_trigger and 1<=z<z_trigger and px<b15[-1].open and px<c[-2]: side="short"
    if not side: d["reason"]="WAIT_ZSCORE_REENTRY";return d,None
    sl=min(b.low for b in b15[-3:])-.2*atr if side=="long" else max(b.high for b in b15[-3:])+.2*atr
    plan=dict(module=QUANT_MODULES[0],side=side,entry=px,sl=sl,tp=mean,tp1=None,atr=atr,kind="limit",ts=b15[-1].timestamp)
    if quality_reason(plan): d["reason"]=quality_reason(plan);return d,None
    d["reason"]="MEAN_REVERSION_WAIT_LIMIT";return d,plan

def quality_reason(p):
    e,s,t=p["entry"],p["sl"],p["tp"]
    risk=abs(e-s)
    if not .0025<=risk/e<=.02: return "STOP_DISTANCE_BLOCK"
    if risk>3*p["atr"]: return "ATR_RISK_BLOCK"
    if net_rr(e,s,t,p["side"],p.get("tp1"),trim=p.get("tp1_close_pct",EXPANSION_TRIM)) < min_net_rr(p["module"]):
        return "NET_RR_BLOCK"
    return None

def quality(p):
    return quality_reason(p) is None

def limit_price_valid(price, limit, side, trigger):
    sign=1 if side=="long" else -1
    tolerance=0. if trigger=="CONFIRMED_RETEST" else -.0001*limit
    return sign*(price-limit)<=tolerance

class SentinelQuantStrategy(IndependentMultiStrategy):
    VERSION="QUANT2.2"
    entry_tf="15m"
    def __init__(self,symbol):
        super().__init__(symbol)
        self.display_name=f"SentinelQuant({symbol})"
        self.quant_module=None
        self.quant_opened=None
        self.quant_tp1=None
        self.quant_trim=EXPANSION_TRIM
        self.quant_stop=None
        self.quant_plan=None
        self.quant_diag={}
        self.quant_bar=None
        self.quant_exit_bar=None
        self.quant_health={}
    def restore_quant_position(self,saved):
        self.quant_module=saved.get("module") if saved.get("module") in QUANT_MODULES else None
        self.quant_opened=float(saved.get("ts") or time.time()*1000)
        self.quant_tp1=saved.get("tp1")
        # Missing plan field denotes existing V2.0 positions, with 30% trim.
        self.quant_trim=float(saved.get("tp1_close_pct") if saved.get("tp1_close_pct") is not None else .30)
        self.quant_stop=saved.get("sl")
        self._initial_risk=float(saved.get("risk_price") or self._initial_risk or 0)
        self._tp1_done=bool(saved.get("tp1_hit"))
        self.quant_plan=None
    def record_closed_trade(self,*args,**kwargs):
        super().record_closed_trade(*args,**kwargs)
        self.quant_module=None
        self.quant_plan=None
        self.quant_exit_bar=self.quant_bar if self.quant_bar is not None else (_bar_start_ms(self._latest_15m[-1]) if self._latest_15m else None)
        self.quant_health={}
    def cancel_pending_entry(self,reason=""):
        super().cancel_pending_entry(reason)
        self.quant_plan=None
    def _quant_hold(self,px,reason):
        return self._hold(px,reason,{"engine":"SENTINEL_QUANT","version":self.VERSION,"quant":dict(self.quant_diag),"hold_reason":reason})
    async def analyze(self,candles,current_price,mtf_candles=None):
        if self._open_position and not self.quant_module:
            return await super().analyze(candles,current_price,mtf_candles)
        now=int(time.time()*1000)
        b=closed(candles,TF,now);h=closed((mtf_candles or {}).get("1h"),4*TF,now)
        if not b or not h or not 0<=now-(b[-1].timestamp+TF)<=TF+90_000 or not 0<=b[-1].timestamp+TF-(h[-1].timestamp+4*TF)<4*TF:
            self.quant_plan=None;self.quant_bar=None;self.quant_diag={"regime":"WAIT_DATA","reason":"STALE_OR_MISSING"};return self._quant_hold(current_price,"STALE_OR_MISSING")
        self._latest_15m=b
        bar=b[-1].timestamp
        if bar!=self.quant_bar:
            self.quant_bar=bar
            self.quant_diag,candidate=evaluate(b,h,symbol=self.symbol)
            p=self.quant_plan
            if self._open_position:
                self.quant_plan=None
            elif p and p["kind"]=="breakout" and 0<bar-p["ts"]<=RETEST_BARS*TF and self.quant_diag["regime"] not in ("SHOCK","WAIT_DATA","WARMUP"):
                side,level=p["side"],p["level"]
                last=b[-1]
                retest=(last.low<=level+.25*p["atr"] and last.close>level and last.close>last.open) if side=="long" else (last.high>=level-.25*p["atr"] and last.close<level and last.close<last.open)
                if retest:
                    e=last.close;sign=1 if side=="long" else -1
                    sl=min(last.low,level)-.2*p["atr"] if sign==1 else max(last.high,level)+.2*p["atr"]
                    # Confirmation entry is a capped marketable LIMIT, not an
                    # uncapped market chase. Use a conservative entry assumption.
                    e+=sign*min(.0005*e,.10*abs(e-sl))
                    r=abs(e-sl)
                    target_r=p.get("target_r",1.8)
                    p.update(kind="limit",entry=e,sl=sl,tp=e+sign*target_r*r,
                             tp1=e+sign*EXPANSION_TP1_R*r,tp1_close_pct=EXPANSION_TRIM,entry_trigger="CONFIRMED_RETEST",
                             ts=bar,armed_ms=now)
                    self.quant_plan=p if quality(p) else None
                    self.quant_diag.update(target_r=target_r,target_tier=p.get("target_tier","MODERATE"),
                                           net_rr=net_rr(e,sl,p["tp"],side,p["tp1"]),
                                           reason="RETEST_LIMIT_ARMED" if self.quant_plan else quality_reason(p))
                elif (side=="long" and last.close<level-.5*p["atr"]) or (side=="short" and last.close>level+.5*p["atr"]):
                    self.quant_plan=None
            elif p and p["kind"]=="limit" and bar-p["ts"]<2*TF and self.quant_diag["regime"] not in ("SHOCK","WAIT_DATA","WARMUP") and (p["module"]!=QUANT_MODULES[0] or self.quant_diag["regime"]=="BALANCED"):
                pass
            else:
                self.quant_plan=candidate
            if self.quant_plan and self.quant_plan.get("armed_ms") is None:
                self.quant_plan["armed_ms"]=now
        if self._open_position: return self._quant_hold(current_price,"MANAGING_QUANT_POSITION")
        if self.quant_exit_bar is not None and bar<=self.quant_exit_bar+TF:
            self.quant_plan=None;return self._quant_hold(current_price,"POST_EXIT_COOLDOWN")
        p=self.quant_plan
        if not p or p["kind"]!="limit":return self._quant_hold(current_price,self.quant_diag.get("reason","WAIT_SETUP"))
        if now-p["armed_ms"]<1000:return self._quant_hold(current_price,"WAIT_LIMIT_OBSERVATION")
        sign=1 if p["side"]=="long" else -1
        if sign*(current_price-p["sl"])<=0 or sign*(p["tp"]-current_price)<=0:
            self.quant_plan=None;return self._quant_hold(current_price,"SETUP_INVALIDATED")
        if not limit_price_valid(current_price,p["entry"],p["side"],p.get("entry_trigger")):
            return self._quant_hold(current_price,"WAIT_LIMIT_TOUCH")
        if quality_reason(p):
            self.quant_plan=None;return self._quant_hold(current_price,quality_reason(p))
        self._open_position=p["side"];self._pending_entry=True
        self.quant_plan=None
        meta=dict(engine="SENTINEL_QUANT",strategy="SENTINEL_V9",version=self.VERSION,selected_strategy=p["module"],setup_family=p["module"],entry_trigger=p.get("entry_trigger","OBSERVED_LIMIT_TOUCH"),market_regime=self.quant_diag.get("regime"),
                  stop_loss=p["sl"],take_profit=p["tp"],tp1_price=p["tp1"],limit_price=p["entry"],
                  rr_ratio=abs(p["tp"]-p["entry"])/abs(p["entry"]-p["sl"]),net_rr=net_rr(p["entry"],p["sl"],p["tp"],p["side"],p["tp1"],trim=p.get("tp1_close_pct",EXPANSION_TRIM)),
                  tp1_close_pct=p.get("tp1_close_pct",EXPANSION_TRIM) if p["tp1"] else 0.,tp1_lock_r=.15,
                  target_tier=p.get("target_tier"),tp2_source="QUANT_BREAKOUT_"+p["target_tier"] if p.get("target_tier") else "VWAP",quant=dict(self.quant_diag))
        return Signal(SignalType.BUY if sign==1 else SignalType.SELL,self.symbol,p["entry"],0,"QUANT "+p["module"],.8,meta)
    def tick_open_position(self,current_price,position_key=None):
        if not self.quant_module: return super().tick_open_position(current_price,position_key)
        if not self._open_position or not self._initial_risk:return None
        sign=1 if self._open_position=="long" else -1
        r=sign*(current_price-self._entry_price)/self._initial_risk
        age=(time.time()*1000-self.quant_opened)/TF
        if self.quant_module==QUANT_MODULES[0]:
            if age>=12:return PositionUpdate(action="close",close_pct=1.,reason="QUANT_TIME_EXIT")
        else:
            if not self._tp1_done and self.quant_tp1 is not None and sign*(current_price-self.quant_tp1)>=0:
                self._tp1_done=True
                return PositionUpdate(action="partial_tp",close_pct=self.quant_trim,new_sl=self._entry_price+sign*.15*self._initial_risk,reason=f"QUANT TP1 1.5R trim{self.quant_trim:.0%}")
            if not self._tp1_done and age>=8 and r<.5:
                return PositionUpdate(action="close",close_pct=1.,reason="QUANT_NO_FOLLOW_THROUGH_EXIT")
            if self._tp1_done and len(self._latest_15m)>=15:
                atr=float(np.mean(true_ranges(self._latest_15m)[-14:]))
                close=self._latest_15m[-1].close
                stop=close-sign*2*atr
                if self.quant_stop is not None and sign*(stop-self.quant_stop)>0 and sign*(current_price-stop)>0:
                    self.quant_stop=stop
                    return PositionUpdate(action="move_sl",new_sl=stop,reason="QUANT ATR_TRAIL")
        return PositionUpdate(action="hold")
    def adaptive_position_update(self,position,*,paper,now_ms=None):
        if not self.quant_module:return super().adaptive_position_update(position,paper=paper,now_ms=now_ms)
        # Quant health is a distinct descriptive status, not the old trend score.
        self.quant_stop=position.get("stop_loss")
        d=self.quant_diag
        if not d or d.get("regime") in ("WARMUP","WAIT_DATA") or self.quant_bar is None or self.quant_stop is None or not self._initial_risk:
            self.quant_health={}
            return None
        sign=1 if position["side"]=="long" else -1
        close=self._latest_15m[-1].close
        r=sign*(close-position["entry"])/self._initial_risk
        locked=sign*(self.quant_stop-position["entry"])>=0
        risk=40 if locked or r>=0 else 20 if r>-.5 else 0
        regime=d["regime"]
        fit=30 if (regime=="BALANCED" if self.quant_module==QUANT_MODULES[0] else regime in ("EXPANSION","DIRECTIONAL")) else 0 if regime=="SHOCK" else 15
        age=(time.time()*1000-self.quant_opened)/TF
        progress=30 if r>=.5 else 20 if r>=0 else 10 if age<4 else 0
        score=risk+fit+progress
        self.quant_health=dict(score=score,label="HEALTHY" if score>=75 else "CAUTION" if score>=50 else "WEAK" if score>=30 else "CRITICAL",
            model="QUANT2.0",regime=regime,z=d.get("z"),r=r,risk=risk,fit=fit,progress=progress,age=age,decision="HOLD",bar_close=self.quant_bar+TF)
        return None
