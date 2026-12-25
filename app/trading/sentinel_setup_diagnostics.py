"""Read-only, closed-bar explanations for Sentinel V3.1.

Never feeds the signal, veto, sizing, or execution paths. Gate counts are a
checklist of the closest *observable* setup, not a trade probability.
"""
from math import isfinite
import numpy as np


def row(side, setup, checks, values, priority=0):
    return dict(side=side.upper(), setup=setup,
                passed=sum(bool(v) for v in checks.values()), total=len(checks),
                missing=[k for k,v in checks.items() if not v],
                values={k:float(v) if v is not None and isfinite(float(v)) else None
                        for k,v in values.items()}, priority=priority)


def nearest(rows, candidate=None):
    if not rows: return None
    # Prefer a fully matching actual candidate; otherwise rank completed gates,
    # with prerequisites prioritized for OB/Fib. Never treat this as confidence.
    if candidate:
        qualified=[r for r in rows if r["side"]==candidate["side"].upper()
                   and r["passed"]==r["total"]]
        if qualified:
            return qualified[0]
    return max(rows,key=lambda r:(r["priority"],r["passed"]/r["total"],r["passed"]))


def candle_pct(x, sign):
    return 100*(x.close-x.low if sign==1 else x.high-x.close)/max(x.high-x.low,1e-12)


def bb_rows(b, atr):
    from .strategies.sentinel_structure_strategy import pivots,line_at,rejection
    prev=b[:-1]; x=b[-1]; p=prev[-1]; i=len(b)-1
    mid=float(np.mean([z.close for z in prev[-20:]])); sd=float(np.std([z.close for z in prev[-20:]]))
    upper,lower=mid+2*sd,mid-2*sd
    highs,lows=pivots(prev[-72:]); offset=len(prev)-min(72,len(prev))
    highs=[(j+offset,v) for j,v in highs]; lows=[(j+offset,v) for j,v in lows]
    rows=[]
    for sign,band,trend,side in ((1,lower,lows,"long"),(-1,upper,highs,"short")):
        opposite=highs if sign==1 else lows
        cross=line_at(opposite,i,-sign); cross_prev=line_at(opposite,i-1,-sign)
        gap=sign*(x.close-cross)/atr if cross is not None else None
        vals=dict(BBmid=mid,BBupper=upper,BBlower=lower,TL=cross,GapATR=gap,ClosePct=candle_pct(x,sign))
        rows.append(row(side,"BREAKOUT",{
            "TRENDLINE":cross is not None, "CROSS":cross is not None and sign*(p.close-cross_prev)<=0<sign*(x.close-cross),
            "BB_MID":sign*(x.close-mid)>0,"REJECTION":rejection(x,sign),
            "CHASE_MAX1.25ATR":gap is not None and 0<gap<=1.25,
        },vals))
        support=line_at(trend,i,sign);extreme=x.low if sign==1 else x.high
        line_gap=abs(extreme-support)/atr if support is not None else None
        band_gap=sign*(extreme-band)/atr
        rows.append(row(side,"REBOUND",{
            "TRENDLINE":support is not None, "TL_MAX0.65ATR":line_gap is not None and line_gap<=.65,
            "BAND_MAX0.35ATR":band_gap<=.35,"RECLAIM":support is not None and sign*(x.close-band)>0 and sign*(x.close-support)>0,
            "REJECTION":rejection(x,sign),
        },dict(BBmid=mid,BBupper=upper,BBlower=lower,TL=support,TLgapATR=line_gap,BBgapATR=band_gap,ClosePct=candle_pct(x,sign))))
    return rows


def ob_rows(b, atr, fair):
    from .strategies.sentinel_structure_strategy import pivots,rejection
    x=b[-1]; rows=[]
    for j in range(len(b)-2,max(25,len(b)-10),-1):
        prefix=b[:j]; impulse=b[j]; hi,lo=pivots(prefix[-48:])
        for sign,points,side in ((1,hi,"long"),(-1,lo,"short")):
            level=points[-1][1] if points else None
            gap=sign*(impulse.close-level)/atr if level is not None else None
            body=sign*(impulse.close-impulse.open)/atr
            bos=level is not None and sign*(prefix[-1].close-level)<=0 and gap>0
            displacement=body>=.45
            ob=next((z for z in reversed(b[max(0,j-6):j]) if sign*(z.close-z.open)<0),None) if bos and displacement else None
            near=(ob.high if sign==1 else ob.low) if ob else None
            far=(ob.low if sign==1 else ob.high) if ob else None
            extreme=x.low if sign==1 else x.high
            near_gap=sign*(extreme-near)/atr if ob else None
            far_gap=sign*(extreme-far)/atr if ob else None
            intact=ob is not None and not any(sign*(z.close-far)<0 for z in b[j+1:-1])
            fair_gap=sign*(x.close-fair)/atr if fair is not None else None
            rows.append(row(side,"BOS_RETEST",{
                "BOS":bos,"BODY_MIN0.45ATR":displacement,"OB":ob is not None,"OB_INTACT":intact,
                "RETEST":ob is not None and near_gap<=.35 and far_gap>=-.2,
                "RECLAIM":ob is not None and sign*(x.close-near)>0,"REJECTION":rejection(x,sign),
                "VWAP_MAX0.25ATR_AGAINST":fair_gap is not None and fair_gap>=-.25,
            },dict(BOSlevel=level,BOSgapATR=gap,BodyATR=body,BOSage=len(b)-1-j,
                   OBnear=near,OBfar=far,OBgapATR=near_gap,OBfarGapATR=far_gap,VWAP=fair,VWAPgapATR=fair_gap,ClosePct=candle_pct(x,sign)),
                   priority=2 if bos and displacement and intact else 1 if bos else 0))
    return rows


def fib_rows(b, atr, profile):
    from .strategies.sentinel_structure_strategy import pivots,line_at,rejection
    x=b[-1];prev=b[:-1];highs,lows=pivots(prev[-80:]);i=min(80,len(prev));rows=[]
    for sign,starts,ends,side in ((1,lows,highs,"long"),(-1,highs,lows,"short")):
        end_i,end=ends[-1] if ends else (None,None)
        first=next(((j,v) for j,v in reversed(starts) if end_i is not None and j<end_i),None)
        size=sign*(end-first[1]) if first else None
        extreme=x.low if sign==1 else x.high
        retr=sign*(end-extreme)/size if size is not None and size>0 else None
        support=line_at(starts,i,sign)
        gap=abs(extreme-support)/atr if support is not None else None
        node=min((profile["poc"],profile["val"],profile["vah"]),key=lambda p:abs(extreme-p)) if profile else None
        node_gap=abs(extreme-node)/atr if node is not None else None
        age=i-end_i if end_i is not None else None
        impulse=first is not None and len(starts)>=2 and age<=28 and size>=1.8*atr
        rows.append(row(side,"PULLBACK",{
            "IMPULSE_MIN1.8ATR":impulse,"TRENDLINE":support is not None,
            "FIB_38.2-78.6":retr is not None and .382<=retr<=.786,
            "TL_MAX0.85ATR":gap is not None and gap<=.85,
            "VP_MAX0.75ATR":node_gap is not None and node_gap<=.75,
            "REJECTION":rejection(x,sign),"RECLAIM":support is not None and sign*(x.close-support)>=-.1*atr,
        },dict(ImpulseATR=size/atr if size is not None else None,SwingAge=age,FibPct=retr*100 if retr is not None else None,
              TL=support,TLgapATR=gap,POC=profile.get("poc") if profile else None,
              VAH=profile.get("vah") if profile else None,VAL=profile.get("val") if profile else None,
              Node=node,VPgapATR=node_gap,ClosePct=candle_pct(x,sign)),priority=int(impulse)))
    return rows


def risk_detail(candidate, b, atr):
    from .strategies.sentinel_structure_strategy import MIN_NET_RR,net_rr
    if not candidate: return None
    sign=1 if candidate["side"]=="long" else -1
    px=b[-1].close; entry=px+sign*min(.0005*px,.10*atr)
    stop=candidate["stop"]-sign*.20*atr;distance=sign*(entry-stop)
    risk=max(distance,.0035*entry,.70*atr)
    stop=entry-sign*risk;target_r=2.2 if candidate["score"]>=.80 else 2.0
    tp1=entry+sign*1.5*risk;tp=entry+sign*target_r*risk
    rr=net_rr(entry,stop,tp,candidate["side"],tp1,trim=.5)
    reason="PASS" if distance>0 and risk<=min(.025*entry,4*atr) and min(entry,stop,tp,tp1)>0 and rr>=MIN_NET_RR else (
        "SL_DISTANCE" if distance<=0 or risk>min(.025*entry,4*atr) else "NET_RR_OR_PRICE")
    return dict(entry=entry,sl=stop,net_rr=rr,sl_pct=100*risk/entry,sl_atr=risk/atr,score=candidate["score"],reason=reason)


def explain(b,atr,fair,profile,candidates):
    rows=(bb_rows(b,atr),ob_rows(b,atr,fair),fib_rows(b,atr,profile))
    out={}
    for name,options,candidate in zip(("BB_TRENDLINE","OB_STRUCTURE_VWAP","FIB_TRENDLINE_PROFILE"),rows,candidates):
        best=nearest(options,candidate)
        if best:
            best=dict(best)
            best.pop("priority",None)
            best["risk"]=risk_detail(candidate,b,atr)
            out[name]=best
    return out
