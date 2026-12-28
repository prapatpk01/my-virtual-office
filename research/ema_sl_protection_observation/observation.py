"""Offline, read-only protection evidence replay. Never place/close orders.
A replay only records which observations verified protection; it is not a
recommendation to keep a real unprotected position open.
"""
from dataclasses import dataclass
from decimal import Decimal

@dataclass(frozen=True)
class Result:
    state: str
    reason: str
    samples: int

def positive(v):
    try:
        n=Decimal(str(v))
        return n if n.is_finite() and n>0 else None
    except (ValueError,TypeError,ArithmeticError):return None

def classify(position, snapshot, validator):
    """Return diagnostic category, preserving the existing strict validator."""
    if snapshot is None:return 'UNAVAILABLE','GET_UNAVAILABLE'
    if not isinstance(snapshot,dict) or not isinstance(snapshot.get('positions'),list) or not isinstance(snapshot.get('protection'),list):
        return 'UNAVAILABLE','GET_SCHEMA_INCOMPLETE'
    rows=[r for r in snapshot['positions'] if isinstance(r,dict) and r.get('symbol')==position['market'] and r.get('holdSide')==position['side']]
    if len(rows)!=1:return 'CONTRADICTORY','OWNED_POSITION_NOT_UNIQUE'
    qty=positive(position['qty'])
    if qty is None or positive(rows[0].get('total'))!=qty:return 'CONTRADICTORY','POSITION_QTY_MISMATCH'
    plans=[r for r in snapshot['protection'] if isinstance(r,dict) and r.get('symbol')==position['market'] and r.get('planType') in ('loss_plan','pos_loss')]
    if not plans:return 'NOT_OBSERVED','PLAN_NOT_RETURNED'
    try:
        validator(snapshot['protection'],position)
        return 'VERIFIED','STRICT_VALIDATOR_PASS'
    except (ValueError,KeyError,TypeError,ArithmeticError):
        return 'CONTRADICTORY','STRICT_VALIDATOR_FAILED'

def replay(position, samples, validator):
    """Replay a finite pre-recorded series. No waiting, network or state change."""
    n=0
    for snapshot in samples:
        n+=1
        state,reason=classify(position,snapshot,validator)
        if state in ('VERIFIED','CONTRADICTORY'):return Result(state,reason,n)
    return Result('UNVERIFIED','EVIDENCE_EXHAUSTED',n)
