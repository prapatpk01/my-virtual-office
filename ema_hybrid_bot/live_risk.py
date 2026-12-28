"""EMA LIVE sizing. Quotes and fills only; no order or account mutations."""
from decimal import Decimal
from bitget_live import positive

TARGET=Decimal('3')
HARD_CAP=Decimal('5')
MAX_NOTIONAL=Decimal('400')
LEVERAGE=Decimal('20')
FEE=Decimal('.0006')

def unit_risk(entry,sl,side,bid,ask):
    e,s,b,a=map(positive,(entry,sl,bid,ask))
    if side not in ('long','short') or a<b:raise ValueError('invalid quote/side')
    distance=(e-s) if side=='long' else (s-e)
    if distance<=0:raise ValueError('invalid stop geometry')
    # Worst of entry/stop prices for round-trip taker fee; actual spread
    # or 1bp per side reserve, whichever is greater. Funding/gaps excluded.
    return distance+2*FEE*max(e,s)+max(a-b,Decimal('.0002')*e)

def desired_qty(entry,sl,side,bid,ask):
    return min(MAX_NOTIONAL/positive(entry),TARGET/unit_risk(entry,sl,side,bid,ask))

def estimate(qty,entry,sl,side,bid,ask):
    return positive(qty)*unit_risk(entry,sl,side,bid,ask)

def entry_ok(qty,entry,sl,side,bid,ask,available,limit=HARD_CAP):
    try:
        q,e=positive(qty),positive(entry)
        return (q*e<=MAX_NOTIONAL and estimate(q,e,sl,side,bid,ask)<=limit
                and positive(available)>=q*e*(1/LEVERAGE+FEE))
    except (ValueError,TypeError,ArithmeticError):return False
