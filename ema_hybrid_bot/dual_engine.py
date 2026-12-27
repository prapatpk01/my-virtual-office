"""Read-only two-engine arbitration. No exchange calls, state writes, or order execution."""
from dataclasses import dataclass
from typing import Literal

@dataclass(frozen=True)
class Vote:
    engine: str
    candidate: int=0 # +1 LONG, -1 SHORT, 0 none
    bias: int=0
    strong: bool=False
    ready: bool=True
    enabled: bool=True
    event: str|None=None
    def __post_init__(self):
        if self.engine not in ('EMA_V31B','TH_V22') or self.candidate not in (-1,0,1) or self.bias not in (-1,0,1):
            raise ValueError('invalid vote')

@dataclass(frozen=True)
class Arbitration:
    action: Literal['ENTER','WAIT','HOLD']
    selected: str|None
    side: int
    reason: str
    agreeing: tuple[str,...]=()

def arbitrate(votes,*,policy='VETO_CONTEXT',prefer='TH_V22',position_open=False,pending=False,slots_available=True):
    if policy not in ('OR','VETO_CONTEXT','CONSENSUS','FIRST_VALID') or prefer not in ('EMA_V31B','TH_V22'):
        raise ValueError('invalid arbitration policy')
    if len(votes)!=2 or {v.engine for v in votes}!={'EMA_V31B','TH_V22'}:raise ValueError('two distinct votes required')
    if position_open:return Arbitration('HOLD',None,0,'POSITION_OPEN')
    if pending:return Arbitration('WAIT',None,0,'PENDING')
    if not slots_available:return Arbitration('WAIT',None,0,'MAX_POSITIONS')
    enabled=[v for v in votes if v.enabled]
    if policy=='FIRST_VALID':
        # Independent fresh candidates only. Bias/context of the peer is
        # diagnostic; even opposite simultaneous setups use explicit priority.
        candidates=[v for v in enabled if v.ready and v.candidate]
        if not candidates:
            return Arbitration('WAIT',None,0,'ENGINE_DATA_STALE' if any(not v.ready for v in enabled) else 'NO_CANDIDATE')
        winner=next((v for v in candidates if v.engine==prefer),candidates[0])
        reason='SIMULTANEOUS_PRIORITY' if len(candidates)>1 else 'FIRST_VALID'
        return Arbitration('ENTER',winner.engine,winner.candidate,reason,
                           tuple(v.engine for v in candidates if v.candidate==winner.candidate))
    if any(not v.ready for v in enabled):return Arbitration('WAIT',None,0,'ENGINE_DATA_STALE')
    candidates=[v for v in enabled if v.candidate]
    if not candidates:return Arbitration('WAIT',None,0,'NO_CANDIDATE')
    if len({v.candidate for v in candidates})>1:return Arbitration('WAIT',None,0,'OPPOSING_CANDIDATES')
    d=candidates[0].candidate
    if policy=='VETO_CONTEXT' and any(v.strong and v.bias==-d for v in enabled):
        return Arbitration('WAIT',None,0,'OPPOSING_STRONG_CONTEXT')
    if policy=='CONSENSUS' and len(enabled)>1 and len(candidates)<2:
        return Arbitration('WAIT',None,0,'NEED_BOTH_CANDIDATES')
    winner=next((v for v in candidates if v.engine==prefer),candidates[0])
    return Arbitration('ENTER',winner.engine,d,'AGREE' if len(candidates)>1 else 'SOLO_PASS',tuple(v.engine for v in candidates))
