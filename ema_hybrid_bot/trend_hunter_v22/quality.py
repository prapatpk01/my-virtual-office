"""Causal quality overlays for EMA Adaptive Trend Hunter; research only."""
import math
from collections import deque
from dataclasses import dataclass

@dataclass(frozen=True)
class Quality:
    engines: str='ALL'
    adx: float=18
    chop: float=100
    cost_r: float=1e6
    structure: str='off' # M15 last confirmed BOS same side, fresh BOS or M15 and H1 agree
    rvol: float=0
    extension: float=1e6
    sl_atr: float=1.8
    tp1_r: float=1.22
    tp2_r: float=1.68
    fraction: float=.70

def structure_series(bars,swing=5):
    # Confirm swing with right bars available at the current bar's close.
    hi=lo=None; direction=0; last=None; out=[]
    for i,b in enumerate(bars):
        if i>=2*swing:
            j=i-swing;p=bars[j]; peers=bars[j-swing:j]+bars[j+1:i+1]
            if all(p.high>x.high for x in peers):hi=p.high
            if all(p.low<x.low for x in peers):lo=p.low
        if hi is not None and b.close>hi:direction,last,hi=1,i,None
        elif lo is not None and b.close<lo:direction,last,lo=-1,i,None
        out.append((direction,None if last is None else i-last))
    return out

def chop_series(bars,n=14):
    tr=[];out=[]
    for i,b in enumerate(bars):
        tr.append(max(b.high-b.low,abs(b.high-bars[i-1].close),abs(b.low-bars[i-1].close)) if i else b.high-b.low)
        if i<n-1:out.append(None);continue
        w=bars[i-n+1:i+1];r=max(x.high for x in w)-min(x.low for x in w)
        out.append(100*math.log10(sum(tr[i-n+1:i+1])/r)/math.log10(n) if r>0 and sum(tr[i-n+1:i+1])>0 else 100.)
    return out

def gate(q,engine,d,at,px,feat):
    ax,ch,bos,age,hbos,rv,ext=feat
    if q.engines!='ALL' and engine!=q.engines:return False
    if ax<q.adx or ch>q.chop or rv<q.rvol or ext>q.extension:return False
    if 0.0014*px/(q.sl_atr*at)>q.cost_r:return False
    if q.structure in ('same','fresh','dual') and bos!=d:return False
    if q.structure=='fresh' and (age is None or age>12):return False
    if q.structure=='dual' and hbos!=d:return False
    return True
