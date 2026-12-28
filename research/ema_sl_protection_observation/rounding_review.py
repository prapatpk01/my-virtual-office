"""Offline review of price precision only; never confers protection/entry eligibility."""
from decimal import Decimal
from observation import positive

def rounding_review(side,expected,reported,tick,entry):
    exp,rep,step,e=map(positive,(expected,reported,tick,entry))
    if None in (exp,rep,step,e) or side not in ('long','short'):
        return 'INVALID'
    if exp%step or rep%step:return 'OFF_TICK'
    if side=='long':
        old=e-exp;new=e-rep
    else:
        old=exp-e;new=rep-e
    if old<=0 or new<=0:return 'INVALID_GEOMETRY'
    if rep==exp:return 'EXACT_PRICE_ONLY'
    if abs(rep-exp)>step:return 'OUTSIDE_ONE_TICK'
    if new>old:return 'INCREASES_RISK'
    return 'ONE_TICK_NONINCREASING_RISK_REVIEW'
