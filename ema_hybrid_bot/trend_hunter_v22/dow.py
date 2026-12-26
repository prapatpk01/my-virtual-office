"""Dow trend from confirmed swing highs/lows, EMA12/26 trigger, RSI optional exit."""
from dataclasses import dataclass
from .core import _rma,_ema
from .quality import Quality
@dataclass(frozen=True)
class DowQuality(Quality):
    family:str='DOW'
    rsi_exit:str='off'

def dow_series(bars,swing=3):
    highs=[];lows=[];out=[]
    for i,b in enumerate(bars):
        if i>=2*swing:
            j=i-swing;p=bars[j];peers=bars[j-swing:j]+bars[j+1:i+1]
            if all(p.high>x.high for x in peers): highs.append(p.high)
            if all(p.low<x.low for x in peers): lows.append(p.low)
        d=0
        if len(highs)>=2 and len(lows)>=2:
            if highs[-1]>highs[-2] and lows[-1]>lows[-2]:d=1
            if highs[-1]<highs[-2] and lows[-1]<lows[-2]:d=-1
        out.append(d)
    return out

def rsi_series(bars,n=14):
    ds=[None]+[b.close-p.close for p,b in zip(bars,bars[1:])]
    u=_rma([None if d is None else max(d,0) for d in ds],n)
    v=_rma([None if d is None else max(-d,0) for d in ds],n)
    return [None if a is None or b is None else 50. if a==b==0 else 100. if b==0 else 100-100/(1+a/b) for a,b in zip(u,v)]
def trigger(b,p,f,e,fp,ep,d):
    cross=fp<=ep and f>e if d==1 else fp>=ep and f<e
    if d==1:
        pull=f>e and b.low<=f and b.close>f and b.close>b.open and (p.low>fp or p.close<=fp)
    else:
        pull=f<e and b.high>=f and b.close<f and b.close<b.open and (p.high<fp or p.close>=fp)
    return cross,pull

def rsi_flags(r,prev,c,ema12,fprev):
    if r is None or prev is None:return 0,0
    mid=-1 if prev>=50>r else 1 if prev<=50<r else 0
    # Exit when RSI leaves overbought/oversold AND price has lost fast EMA in opposing direction.
    extreme=-1 if prev>=70>r and c<ema12 and ema12<fprev else 1 if prev<=30<r and c>ema12 and ema12>fprev else 0
    return mid,extreme
