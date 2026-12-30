"""Closed M5 setups. Reflect prices for symmetric SHORT rules."""
from .smart_grid import ema,dow

def detect(rows,s):
    if len(rows)<20:
        return []
    prior=dow(rows[:-1])
    out=[]
    for sign,side in ((1,"LONG"),(-1,"SHORT")):
        if s["hour"] not in (side,"RANGE"):
            continue
        bars=[(sign*o,max(sign*h,sign*l),min(sign*h,sign*l),sign*c)
              for _,o,h,l,c,*_ in rows]
        names=patterns(bars,sign*s["ema"][0],sign*s["ema"][1],s["atr"],prior,side)
        names.extend(smc(bars,s["atr"],side))
        out.extend((name,side) for name in names)
    return out

def patterns(bars,fast,mid,atr,prior,side):
    o,h,l,c=bars[-1]
    prev=bars[-2][3]
    zone=.15*atr
    result=[]
    if c>o and fast>mid and prev>=fast and fast-zone<=l<=fast+zone and c>fast:
        result.append("PULLBACK")
    if prev<=ema([x[3] for x in bars[:-1]],21) and c>mid and c>o:
        result.append("RECLAIM")
    for age in range(1,5):
        j=len(bars)-1-age
        level=max(x[1] for x in bars[j-12:j])
        if (bars[j][3]>level and all(x[3]>level for x in bars[j:-1])
                and level-zone<=l<=level+zone and c>level and c>o):
            result.append("RETEST")
            break
    if c>max(x[1] for x in bars[-13:-1]) and prior in ("LONG","SHORT"):
        result.append("BOS" if prior==side else "CHOCH")
    # Down gap between candles j-2 and j, first close above its far edge.
    for j in range(len(bars)-2,len(bars)-14,-1):
        edge=bars[j-2][2]
        if (edge-bars[j][1]>.05*atr and c>edge
                and all(x[3]<=edge for x in bars[j:-1])):
            result.append("IFVG")
            break
    body=c-o
    if (body>0 and o-l>=2*body and h-c<=body and h-l>=.5*atr
            and l<=min(x[2] for x in bars[-6:-1])):
        result.append("HAMMER" if side=="LONG" else "SHOOTING_STAR")
    # Second test of a prior trough with a bounce between the two lows.
    trough=min(x[2] for x in bars[-16:-4])
    if (abs(l-trough)<=zone and max(x[1] for x in bars[-4:-1])>=trough+atr
            and min(x[2] for x in bars[-4:-1])>trough+zone and c>prev and c>o):
        result.append("DOUBLE_BOTTOM" if side=="LONG" else "DOUBLE_TOP")
    return result


def smc(bars,atr,side):
    """Mirror SHORT via detect. Levels exclude the last closed signal candle."""
    if len(bars)<49 or atr<=0:
        return []
    o,h,l,c=bars[-1]
    if c<=o:
        return []
    ref=bars[-49:-1]
    low=min(x[2] for x in ref)
    high=max(x[1] for x in ref)
    span=high-low
    hits=[]
    floor=min(x[2] for x in ref[-12:])
    if l<floor-.05*atr and c>floor:
        hits.append("LIQ_SWEEP")
    if (span>=2*atr and low<=l<low+.5*span and c>ref[-1][1]
            and o-l>=.2*atr and c<low+.5*span):
        hits.append("DISCOUNT_REJECT" if side=="LONG" else "PREMIUM_REJECT")
        if .62<=(high-l)/span<=.79 and next(i for i,x in enumerate(ref) if x[2]==low)<next(i for i,x in enumerate(ref) if x[1]==high):
            hits.append("OTE")
    # Sweep on a recent candle followed by first displacement above pre-sweep highs.
    for j in range(47,43,-1):
        level=min(x[2] for x in ref[j-12:j])
        pivot=max(x[1] for x in ref[j-4:j])
        if (ref[j][2]<level and ref[j][3]>level and c>pivot and c-o>=.6*atr
                and all(x[3]<=pivot for x in ref[j:])):
            hits.append("SWEEP_MSS")
            break
    for j in range(46,24,-1):
        base=ref[j-1]
        impulse=ref[j]
        if impulse[3]-impulse[0]<atr or impulse[3]<=base[1]:
            continue
        # Only the first revisit after departure can qualify.
        if (base[1]-base[2]<=1.2*atr and base[2]<=l<=base[1]<c
                and all(x[2]>base[1] for x in ref[j+1:])):
            hits.append("DEMAND" if side=="LONG" else "SUPPLY")
            if base[3]<base[0] and impulse[3]>max(x[1] for x in ref[j-8:j]):
                hits.append("ORDER_BLOCK")
        edge=ref[j+1][2]
        if (edge-base[1]>=.1*atr and base[1]<=l<=edge<c
                and all(x[2]>edge for x in ref[j+2:])):
            hits.append("FVG_RETEST")
    return list(dict.fromkeys(hits))
