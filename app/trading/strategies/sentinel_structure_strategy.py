"""Sentinel V3: independent price-action engines. Closed-bar PAPER research."""
from __future__ import annotations

import math
import time
import numpy as np

from .base import Signal, SignalType
from .sentinel_quant_strategy import (
    SentinelQuantStrategy, QUANT_MODULES, TF, closed, true_ranges, net_rr, limit_price_valid,
)

V3_MODULES = ("BB_TRENDLINE", "OB_STRUCTURE_VWAP", "FIB_TRENDLINE_PROFILE")
ALL_PILOT_MODULES = QUANT_MODULES + V3_MODULES
VERSION = "STRUCTURE3.2"
STRUCTURE_VERSIONS = ("STRUCTURE3.0", "STRUCTURE3.1", VERSION)
MIN_NET_RR = 1.15


def pivots(bars, wing=2):
    """Confirmed pivots only; the right wing must already have closed."""
    highs, lows = [], []
    for i in range(wing, len(bars)-wing):
        w = bars[i-wing:i+wing+1]
        if bars[i].high > max(x.high for j,x in enumerate(w) if j != wing):
            highs.append((i,bars[i].high))
        if bars[i].low < min(x.low for j,x in enumerate(w) if j != wing):
            lows.append((i,bars[i].low))
    return highs,lows


def line_at(points, i, sign):
    if len(points)<2: return None
    (a,x),(b,y)=points[-2:]
    if b-a<3 or i-b>48 or sign*(y-x)<=0: return None
    return y+(y-x)*(i-b)/(b-a)


def vwap(bars):
    v=sum(x.volume for x in bars)
    return sum((x.high+x.low+x.close)/3*x.volume for x in bars)/v if v>0 else None


def volume_profile(bars, bins=24):
    """OHLCV range-distributed volume approximation, not tick-level volume-at-price."""
    lo=min(x.low for x in bars); hi=max(x.high for x in bars)
    if hi<=lo or sum(x.volume for x in bars)<=0: return None
    edges=np.linspace(lo,hi,bins+1)
    volumes=np.zeros(bins)
    for b in bars:
        if b.high<=b.low:
            j=min(bins-1,max(0,int((b.close-lo)/(hi-lo)*bins)))
            volumes[j]+=b.volume
        else:
            overlap=np.maximum(0,np.minimum(edges[1:],b.high)-np.maximum(edges[:-1],b.low))
            volumes+=b.volume*overlap/(b.high-b.low)
    j=int(np.argmax(volumes)); left=right=j
    while sum(volumes[left:right+1])<.7*sum(volumes) and (left>0 or right<bins-1):
        if left>0 and (right==bins-1 or volumes[left-1]>=volumes[right+1]): left-=1
        else: right+=1
    return dict(poc=float((edges[j]+edges[j+1])/2),val=float(edges[left]),vah=float(edges[right+1]))


def rejection(bar, sign):
    return sign*(bar.close-bar.open)>0 and (bar.close-bar.low if sign==1 else bar.high-bar.close)>=.55*max(bar.high-bar.low,1e-12)


def bb_engine(b, atr, htf):
    prev=b[:-1]; x=b[-1]; p=prev[-1]; i=len(b)-1
    mid=float(np.mean([z.close for z in prev[-20:]])); sd=float(np.std([z.close for z in prev[-20:]]))
    upper,lower=mid+2*sd,mid-2*sd
    highs,lows=pivots(prev[-72:]); offset=len(prev)-min(72,len(prev))
    highs=[(j+offset,v) for j,v in highs]; lows=[(j+offset,v) for j,v in lows]
    for sign, band, outer, trend, side in ((1,lower,upper,lows,"long"),(-1,upper,lower,highs,"short")):
        support=line_at(trend,i,sign)
        opposite=highs if sign==1 else lows
        cross=line_at(opposite,i,-sign); cross_prev=line_at(opposite,i-1,-sign)
        if cross is not None and sign*(p.close-cross_prev)<=0<sign*(x.close-cross) and sign*(x.close-mid)>0 and rejection(x,sign):
            if sign*(x.close-cross)<=1.25*atr:
                return dict(side=side,stop=min(x.low,p.low,cross) if sign==1 else max(x.high,p.high,cross),score=.72+.06*(htf==side),trigger="BB_TRENDLINE_BREAK",level=cross)
        if support is not None:
            extreme=x.low if sign==1 else x.high
            if abs(extreme-support)<=.65*atr and sign*(extreme-band)<=.35*atr and sign*(x.close-band)>0 and sign*(x.close-support)>0 and rejection(x,sign):
                return dict(side=side,stop=min(extreme,support) if sign==1 else max(extreme,support),score=.73+.06*(htf==side),trigger="BB_TRENDLINE_REBOUND",level=support)
    return None


def ob_engine(b, atr, htf, fair):
    if fair is None: return None
    x=b[-1]
    for j in range(len(b)-2,max(25,len(b)-10),-1):
        prefix=b[:j]; impulse=b[j]
        hi,lo=pivots(prefix[-48:])
        for sign,points,side in ((1,hi,"long"),(-1,lo,"short")):
            if not points: continue
            level=points[-1][1]
            if sign*(prefix[-1].close-level)>0 or sign*(impulse.close-level)<=0 or sign*(impulse.close-impulse.open)<.45*atr: continue
            # Last opposite candle before the structural break defines the block.
            ob=next((z for z in reversed(b[max(0,j-6):j]) if sign*(z.close-z.open)<0),None)
            if ob is None: continue
            near=ob.high if sign==1 else ob.low; far=ob.low if sign==1 else ob.high
            if any(sign*(z.close-far)<0 for z in b[j+1:-1]): continue
            extreme=x.low if sign==1 else x.high
            if sign*(extreme-near)<=.35*atr and sign*(extreme-far)>=-.2*atr and sign*(x.close-near)>0 and rejection(x,sign) and sign*(x.close-fair)>=-.25*atr:
                return dict(side=side,stop=min(x.low,far) if sign==1 else max(x.high,far),score=.76+.06*(htf==side)+.03*(sign*(x.close-fair)>0),trigger="OB_BOS_VWAP_RETEST",level=level)
    return None


def fib_engine(b, atr, htf, profile):
    if profile is None: return None
    x=b[-1]; prev=b[:-1]; highs,lows=pivots(prev[-80:])
    i=min(80,len(prev))
    for sign,starts,ends,side in ((1,lows,highs,"long"),(-1,highs,lows,"short")):
        if len(starts)<2 or not ends: continue
        end_i,end=ends[-1]
        first=next(((j,v) for j,v in reversed(starts) if j<end_i),None)
        if first is None or i-end_i>28: continue
        start_i,start=first; size=sign*(end-start)
        if size<1.8*atr: continue
        extreme=x.low if sign==1 else x.high
        retr=sign*(end-extreme)/size
        support=line_at(starts,i,sign)
        if support is None or not .382<=retr<=.786 or abs(extreme-support)>.85*atr: continue
        node=min((profile["poc"],profile["val"],profile["vah"]),key=lambda p:abs(extreme-p))
        if abs(extreme-node)>.75*atr or not rejection(x,sign) or sign*(x.close-support)<-.1*atr: continue
        return dict(side=side,stop=min(extreme,support) if sign==1 else max(extreme,support),score=.75+.06*(htf==side),trigger="FIB_PROFILE_TRENDLINE_RETEST",level=support,fib=float(retr),node=node)
    return None


def plan_risk(candidate, b, atr, hourly_atr=None):
    """Stop behind structure with volatility-scaled bounds, not a fixed % floor.
    Keep costs and minimum net RR intact. A quiet market can still be uneconomic.
    """
    sign=1 if candidate["side"]=="long" else -1
    px=b[-1].close; entry=px+sign*min(.0005*px,.10*atr)
    distance=sign*(entry-(candidate["stop"]-sign*.20*atr))
    ha=hourly_atr if hourly_atr and math.isfinite(hourly_atr) and hourly_atr>0 else atr
    # H1 volatility allows structural stops wider than 4 M15 ATR when warranted.
    # Do not expand risk merely to pass the fee hurdle.
    risk=max(distance,.70*atr,min(.0035*entry,ha))
    cap=min(.025*entry,max(4*atr,2*ha))
    stop=entry-sign*risk
    tier,target_r=("STRONG",2.2) if candidate["score"]>=.80 else ("STANDARD",2.0)
    tp1=entry+sign*1.5*risk; tp=entry+sign*target_r*risk
    rr=net_rr(entry,stop,tp,candidate["side"],tp1,trim=.5)
    reason=("SL_DISTANCE" if distance<=0 or risk>cap else "INVALID_PRICE" if min(entry,stop,tp,tp1)<=0 else "NET_RR" if rr<MIN_NET_RR else "PASS")
    return dict(entry=entry,sl=stop,tp=tp,tp1=tp1,net_rr=rr,sl_pct=100*risk/entry,sl_atr=risk/atr,
                cap_atr=cap/atr,score=candidate["score"],reason=reason,target_r=target_r,target_tier=tier)


def make_plan(candidate,module,b,atr,hourly_atr=None):
    r=plan_risk(candidate,b,atr,hourly_atr)
    if r["reason"]!="PASS": return None
    return dict(candidate,module=module,entry=r["entry"],sl=r["sl"],tp=r["tp"],tp1=r["tp1"],atr=atr,kind="limit",
                ts=b[-1].timestamp,target_r=r["target_r"],target_tier=r["target_tier"],net_rr=r["net_rr"])


def best_by_side(plans):
    # A candidate that did not pass its own fee-aware risk gate is not a vote.
    valid = [p for p in plans if p.get("side") in ("long", "short")
             and math.isfinite(p.get("score", float("nan")))
             and math.isfinite(p.get("net_rr", float("nan")))
             and p["net_rr"] >= MIN_NET_RR]
    return {side: max((p for p in valid if p["side"] == side),
                      key=lambda p: (p["score"], p["net_rr"]), default=None)
            for side in ("long", "short")}


def arbitrate(plans, htf="neutral"):
    """Independent engines; soft override only with a measurable contextual edge.

    Scores are uncalibrated setup-quality heuristics, not probabilities.
    Never waive a risk/data/execution gate or use the number of engines as a vote.
    """
    best = best_by_side(plans)
    long, short = best["long"], best["short"]
    if not long and not short:
        return None, "WAIT_SETUP"
    if long is None or short is None:
        return long or short, "PASS"
    if htf not in best:
        return None, "HARD_VETO"
    preferred, opposing = best[htf], best["short" if htf == "long" else "long"]
    score_edge = preferred["score"] - opposing["score"]
    rr_edge = preferred["net_rr"] - opposing["net_rr"]
    # Both rules require higher setup quality AND no material loss of net RR.
    # The second accepts a smaller quality edge only with substantially better RR.
    quality_edge = score_edge >= .06 - 1e-9 and rr_edge >= -.10 - 1e-9
    reward_edge = score_edge >= .03 - 1e-9 and rr_edge >= .25 - 1e-9
    if quality_edge or reward_edge:
        return preferred, "SOFT_VETO"
    return None, "HARD_VETO"


def active_prior_watch(prior, bar):
    """One-bar veto context for an unfilled opposite setup, never an entry."""
    if not prior or prior.get("kind") != "limit" or prior.get("ts") != bar.timestamp-TF:
        return None
    side=prior.get("side")
    if side not in ("long","short"):
        return None
    # If the new bar breached either original exit level, the old setup is dead.
    if side=="long" and (bar.low<=prior["sl"] or bar.high>=prior["tp"]):
        return None
    if side=="short" and (bar.high>=prior["sl"] or bar.low<=prior["tp"]):
        return None
    return dict(prior,veto_watch=True)


def pending_valid(prior,bar):
    if not prior or prior.get("kind")!="limit" or not 1<= (bar.timestamp-prior.get("ts",bar.timestamp))//TF <=2:
        return False
    if (bar.timestamp-prior["ts"])%TF: return False
    sign=1 if prior["side"]=="long" else -1
    extreme=bar.low if sign==1 else bar.high
    far=bar.high if sign==1 else bar.low
    return (sign*(extreme-prior["sl"])>0 and sign*(prior.get("tp1",prior["tp"])-far)>0
            and sign*(bar.close-prior.get("stop",prior["sl"]))>0)


def evaluate(b,h,symbol="",prior_plan=None,diagnostics=False):
    d=dict(regime="WARMUP",reason="INSUFFICIENT_DATA",modules={})
    if len(b)<100 or len(h)<25: return d,None
    # 20 fresh bars after session interruptions; never synthesize missing bars.
    if any(y.timestamp-x.timestamp!=TF for x,y in zip(b[-20:-1],b[-19:])): d["reason"]="SESSION_GAP_WARMUP";return d,None
    if any(y.timestamp-x.timestamp!=4*TF for x,y in zip(h[-4:-1],h[-3:])): d["reason"]="SESSION_GAP_WARMUP";return d,None
    tr=true_ranges(b);atr=float(np.mean(tr[-15:-1]))
    if not math.isfinite(atr) or atr<=0: return d,None
    trend=h[-1].close-h[-12].close
    htf="long" if trend>.5*atr else "short" if trend<-.5*atr else "neutral"
    # Context is a confidence bonus, never a mandatory indicator stack.
    fair=vwap(b[-48:-1]);profile=volume_profile(b[-96:-1])
    ha=float(np.mean(true_ranges(h)[-15:-1]))
    d.update(regime=htf.upper(),mean=fair,atr=atr,hourly_atr=ha,profile=profile)
    shock=tr[-1]>3.5*atr or true_ranges(h)[-1]>3.5*np.mean(true_ranges(h)[-15:-1])
    if shock and not diagnostics:
        d.update(regime="SHOCK",reason="VOLATILITY_SHOCK");return d,None
    # Diagnostics may observe a shock-blocked candle, but never arm an entry.
    # No diagnostic field is used to make any trading decision.
    if diagnostics:
        try:
            htr=true_ranges(h)
            ha=float(np.mean(htr[-15:-1]))
            d["shock_ratios"]={"15M":float(tr[-1]/atr),"1H":float(htr[-1]/ha) if ha>0 else None}
            from ..sentinel_setup_diagnostics import explain
            candidates=(bb_engine(b,atr,htf),ob_engine(b,atr,htf,fair),fib_engine(b,atr,htf,profile)) if shock else None
            # Preserve the existing candidate calculation on normal candles.
            if candidates is not None:
                d["details"]=explain(b,atr,fair,profile,candidates,ha)
        except Exception:
            d["diagnostic_error"]="UNAVAILABLE"
    if shock:
        d.update(regime="SHOCK",reason="VOLATILITY_SHOCK");return d,None
    plans=[]
    direct=(bb_engine(b,atr,htf),ob_engine(b,atr,htf,fair),fib_engine(b,atr,htf,profile))
    from ..sentinel_staged_setup import stage_confirm
    staged,watches=stage_confirm(b,htf,atr,fair,profile)
    for m,w in watches.items():
        # Indicative risk only. A stage can be observed in logs without implying
        # it is economic enough to merit an interrupting Telegram alert.
        base_score={V3_MODULES[0]:.72 if w["setup"]=="BREAKOUT" else .73,V3_MODULES[1]:.76,V3_MODULES[2]:.75}[m]
        indicative=dict(side=w["side"],stop=w["stop"],score=base_score+.06*(htf==w["side"])-.03)
        risk_preview=plan_risk(indicative,b,atr,ha)
        w["alertable"]=risk_preview["reason"]=="PASS" and len(w["missing"])<=2 and htf in (w["side"],"neutral")
        w["preview_risk"]=risk_preview["reason"]
    d["watches"]=watches
    candidates=tuple(c or staged.get(m) for m,c in zip(V3_MODULES,direct))
    for module,candidate in zip(V3_MODULES,candidates):
        if candidate is None: d["modules"][module]="WATCH" if module in watches else "WAIT";continue
        d["watches"].pop(module,None)
        plan=make_plan(candidate,module,b,atr,ha)
        d["modules"][module]=candidate["side"].upper() if plan else "RISK_BLOCK"
        if plan: plans.append(plan)
    if diagnostics:
        try:
            from ..sentinel_setup_diagnostics import explain
            d["details"]=explain(b,atr,fair,profile,candidates,ha)
        except Exception:
            d["diagnostic_error"]="UNAVAILABLE"
    # A valid pending plan may survive two more closed bars; if opposed by a
    # new setup it is veto context only, never resurrected as an entry.
    pending=pending_valid(prior_plan,b[-1])
    if pending and not plans:
        plans.append(dict(prior_plan))
    elif plans and pending and all(p["side"]!=prior_plan["side"] for p in plans):
        plans.append(dict(prior_plan,veto_watch=True))
    selected,veto=arbitrate(plans,htf)
    if selected and selected.get("veto_watch"):
        selected=None
        veto="HARD_VETO"
    d["veto"]=veto
    d["veto_candidates"]={
        side: {"module": p["module"], "score": p["score"], "net_rr": p["net_rr"], "watch": bool(p.get("veto_watch"))}
        for side,p in best_by_side(plans).items() if p is not None
    }
    d["reason"] = {"PASS":"LIMIT_ARMED", "SOFT_VETO":"LIMIT_ARMED_SOFT_VETO",
                   "HARD_VETO":"HARD_VETO_WAIT_NEXT_BAR"}.get(veto,veto)
    if not selected and veto=="WAIT_SETUP":
        if "RISK_BLOCK" in d["modules"].values(): d["reason"]="RISK_BLOCK"
        elif "WATCH" in d["modules"].values(): d["reason"]="WATCH_SETUP"
    if selected:
        selected=dict(selected,veto=veto)
        d["selected_plan"]={k:selected[k] for k in ("module","side","entry","sl","tp1","tp","score","net_rr","ts") if k in selected}
        if selected["ts"]<b[-1].timestamp: d["reason"]="LIMIT_RETAINED"
    return d,selected


class SentinelStructureStrategy(SentinelQuantStrategy):
    VERSION=VERSION
    def __init__(self,symbol):
        super().__init__(symbol)
        self.display_name=f"SentinelStructure({symbol})"

    def restore_quant_position(self,saved):
        super().restore_quant_position(saved)
        if saved.get("module") in V3_MODULES:
            self.quant_module=saved["module"]
            self.quant_trim=float(saved.get("tp1_close_pct") or .5)

    async def analyze(self,candles,current_price,mtf_candles=None):
        if self._open_position and self.quant_module not in V3_MODULES:
            return await super().analyze(candles,current_price,mtf_candles)
        now=int(time.time()*1000)
        b=closed(candles,TF,now);h=closed((mtf_candles or {}).get("1h"),4*TF,now)
        if not b or not h or not 0<=now-(b[-1].timestamp+TF)<=TF+90_000 or not 0<=b[-1].timestamp+TF-(h[-1].timestamp+4*TF)<4*TF:
            self.quant_plan=None;self.quant_bar=None;self.quant_diag={"regime":"WAIT_DATA","reason":"STALE_OR_MISSING"}
            return self._quant_hold(current_price,"STALE_OR_MISSING")
        self._latest_15m=b
        bar=b[-1].timestamp
        if bar!=self.quant_bar:
            self.quant_bar=bar
            self.quant_diag,p=evaluate(b,h,self.symbol,prior_plan=self.quant_plan,diagnostics=True)
            self.quant_plan=None if self._open_position else p
            if self.quant_plan: self.quant_plan.setdefault("armed_ms",now)
        if self._open_position: return self._quant_hold(current_price,"MANAGING_STRUCTURE_POSITION")
        if self.quant_exit_bar is not None and bar<=self.quant_exit_bar+TF:
            self.quant_plan=None;return self._quant_hold(current_price,"POST_EXIT_COOLDOWN")
        p=self.quant_plan
        if not p: return self._quant_hold(current_price,self.quant_diag.get("reason","WAIT_SETUP"))
        sign=1 if p["side"]=="long" else -1
        if sign*(current_price-p["sl"])<=0 or sign*(p["tp1"]-current_price)<=0 or sign*(current_price-p.get("stop",p["sl"]))<=0:
            self.quant_plan=None;return self._quant_hold(current_price,"SETUP_INVALIDATED")
        if not limit_price_valid(current_price,p["entry"],p["side"],"CONFIRMED_RETEST"):
            return self._quant_hold(current_price,"WAIT_LIMIT_TOUCH")
        self._open_position=p["side"];self._pending_entry=True;self._sentinel_submitted_plan=p;self.quant_plan=None
        meta=dict(engine="SENTINEL_QUANT",strategy="SENTINEL_V9",version=self.VERSION,
                  selected_strategy=p["module"],setup_family=p["module"],entry_trigger="CONFIRMED_RETEST",
                  structure_trigger=p["trigger"],market_regime=self.quant_diag["regime"],setup_score=p["score"],veto=p.get("veto","PASS"),
                  stop_loss=p["sl"],take_profit=p["tp"],tp1_price=p["tp1"],limit_price=p["entry"],
                  rr_ratio=p["target_r"],net_rr=p["net_rr"],tp1_close_pct=.5,tp1_lock_r=.15,
                  target_tier=p["target_tier"],tp2_source="STRUCTURE_R_MULTIPLE",quant=dict(self.quant_diag))
        return Signal(SignalType.BUY if sign==1 else SignalType.SELL,self.symbol,p["entry"],0,p["trigger"],p["score"],meta)

    def cancel_pending_entry(self,reason=""):
        plan=getattr(self,"_sentinel_submitted_plan",None) if self._pending_entry else None
        self._sentinel_submitted_plan=None
        super().cancel_pending_entry(reason)
        # Only retry paths where execution definitively did not submit an order.
        if plan and reason in ("post-restart warmup suppressed entry","LIMIT_NOT_MARKETABLE_OR_INVALIDATED",
                               "LIMIT_TOUCH_NO_LONGER_VALID","FRESH_SIDE_QUOTE_UNAVAILABLE","FRESH_QUOTE_UNAVAILABLE","SPREAD_TOO_WIDE"):
            self.quant_plan=plan

    def adaptive_position_update(self,position,*,paper,now_ms=None):
        result=super().adaptive_position_update(position,paper=paper,now_ms=now_ms)
        if self.quant_module in V3_MODULES and self.quant_health:
            q=self.quant_health
            regime=self.quant_diag.get("regime")
            fit=30 if regime==position.get("side","").upper() else 15 if regime=="NEUTRAL" else 0
            q["fit"]=fit
            q["score"]=q["risk"]+fit+q["progress"]
            q["label"]="HEALTHY" if q["score"]>=75 else "CAUTION" if q["score"]>=50 else "WEAK" if q["score"]>=30 else "CRITICAL"
            q["model"]=self.VERSION
        return result


def replay_setup_counts(candles,hourly,symbol,now_ms):
    """Bounded read-only V3.2 setups including staged confirmation; fills/PnL not simulated."""
    from collections import Counter
    b=closed(candles,TF,now_ms);h=closed(hourly,4*TF,now_ms)
    counts=Counter();reasons=Counter();vetoes=Counter();checked=0
    for i in range(max(99,len(b)-96),len(b)):
        aligned=[x for x in h if x.timestamp+4*TF<=b[i].timestamp+TF]
        if len(aligned)<25: continue
        d,p=evaluate(b[max(0,i-299):i+1],aligned[-100:],symbol)
        checked+=1
        if d.get("veto") in ("PASS","SOFT_VETO","HARD_VETO"):
            vetoes[d["veto"]]+=1
        if p: counts[p["module"]]+=1
        else: reasons[d["reason"]]+=1
    from ..sentinel_log_format import replay
    return replay(VERSION, symbol, checked, counts, vetoes, reasons)
