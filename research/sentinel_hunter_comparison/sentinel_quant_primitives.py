"""Offline-only exact pure primitives extracted from Sentinel V5.2 pinned source. Removed runtime imports/classes; PAPER taker 0.0006 (floor)."""
import math
import numpy as np
from dataclasses import dataclass
TF=900_000
FEE=.0006
EXEC_RESERVE=.0006
EXPANSION_TRIM=.50
@dataclass
class Bar:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float

def arr(bars, name):
    return np.array([getattr(x,name) for x in bars],dtype=float)

def true_ranges(bars):
    h,l,c=arr(bars,"high"),arr(bars,"low"),arr(bars,"close")
    return np.maximum(h[1:]-l[1:],np.maximum(abs(h[1:]-c[:-1]),abs(l[1:]-c[:-1])))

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

