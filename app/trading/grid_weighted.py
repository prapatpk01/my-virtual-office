"""Sizing policy for E2 weighted five-leg PAPER grid.

The dollar amounts have explicit units. Risk targets include round-trip costs;
margin targets are notional/leverage. Never round exposure upward.
"""
from decimal import Decimal, ROUND_DOWN
import math
from .basket_grid import COST

AMOUNTS=(1.,1.,1.,2.,2.)
TARGET_R=.85
QTY_STEP=Decimal("0.0001")
MIN_NOTIONAL=5.

def leg_risk(entry,stop,qty):
    return qty*(abs(entry-stop)+COST*(entry+stop))

def floor_qty(raw):
    return float((Decimal(str(raw))/QTY_STEP).to_integral_value(rounding=ROUND_DOWN)*QTY_STEP)

def plan(levels,stop,mode,leverage,cash):
    """Return projected sizes, margin and worst stop cost; or None if infeasible."""
    if len(levels)!=5 or any(not math.isfinite(x) or x<=0 for x in (*levels,stop)) or cash<=0:
        return None
    if mode not in ("margin","risk"):
        raise ValueError("sizing mode must be margin or risk")
    if not math.isfinite(leverage) or not 0<leverage<=20:
        raise ValueError("invalid PAPER leverage")
    quantities=[]
    for amount,entry in zip(AMOUNTS,levels):
        raw=amount*leverage/entry if mode=="margin" else amount/leg_risk(entry,stop,1.)
        qty=floor_qty(raw)
        if qty<=0 or qty*min(entry,stop)<MIN_NOTIONAL:
            return None
        quantities.append(qty)
    margins=[q*e/leverage for q,e in zip(quantities,levels)]
    risks=[leg_risk(e,stop,q) for q,e in zip(quantities,levels)]
    # Reserve both margin and planned stop loss; do not assume leverage is collateral.
    if sum(margins)+sum(risks)>cash:
        return None
    return dict(qty_levels=quantities,amounts=list(AMOUNTS),sizing_mode=mode,
                leverage=leverage,margin_levels=margins,risk_levels=risks,
                risk=sum(risks),planned_margin=sum(margins),target_r=TARGET_R)
