"""Three-version voting policy. Pure decisions, no exchange/order calls.

Candidate plans are owned by the issuing engine. A vote is only a direction
assessment, never permission to widen its SL or bypass its risk gates.
"""
from dataclasses import dataclass
from collections import Counter
from typing import Optional

VERSIONS=("V9.3H-SK","V9.3S","V8.4")
LIVE_VERSIONS=VERSIONS+("E4","E5")
SIDES=("LONG","SHORT")

@dataclass(frozen=True)
class Opinion:
    version:str
    family:str
    side:str="NEUTRAL"
    candidate:bool=False
    fresh:bool=True
    strong:bool=True

@dataclass(frozen=True)
class Decision:
    action:str
    reason:str
    side:str="NEUTRAL"
    support:int=0
    opposing:int=0
    origin:Optional[str]=None
    independent:int=0

def validated(opinions):
    d={x.version:x for x in opinions}
    versions=LIVE_VERSIONS if len(opinions)==5 else VERSIONS
    if len(opinions)!=len(versions) or set(d)!=set(versions):raise ValueError("exactly one opinion per version required")
    return tuple(d[x] for x in versions)

def entry(opinions,*,aegis_block=False,require_independent=True):
    v=validated(opinions)
    active=[x for x in v if x.fresh and x.side in SIDES]
    candidates=[x for x in active if x.candidate]
    if not candidates:return Decision("WAIT","NO_CANDIDATE")
    if len({x.side for x in candidates})>1:return Decision("VETO","OPPOSING_CANDIDATES")
    side=candidates[0].side
    support=[x for x in active if x.side==side];opp=[x for x in active if x.side!=side and (x.strong or x.candidate)]
    independent=len({x.family for x in support})
    def out(action,why):return Decision(action,why,side,len(support),len(opp),candidates[0].version,independent)
    if aegis_block:return out("VETO","AEGIS_V2")
    if opp:return out("VETO","CLEAR_DIRECTION_CONFLICT")
    if len(v)==5:
        if len(support)<3 or independent<3:return out("WATCH","WAIT_3_INDEPENDENT")
        if len({x.family for x in support if x.strong or x.candidate})<2:return out("WATCH","WAIT_2_STRONG")
        return out("PASS","VOTE_3_OF_5")
    if len(support)<2:return out("WATCH","WAIT_2_OF_3")
    if require_independent and independent<2:return out("WATCH","WAIT_INDEPENDENT_VOTE")
    return out("PASS","VOTE_2_OF_3")

@dataclass
class ReviewState:
    position_id:str
    last_bar:int=-1
    opposing_streak:int=0
    reduced:bool=False
    pending:str=""

def review(opinions,side,state,bar_id,*,aegis_adverse_critical=False,structure_exit=False):
    """Review once per distinct CLOSED M5. A decision is not a filled order.

    Confirm a reduction through mark_filled only after execution/ledger ack.
    A stale opinion abstains. Two duplicate model opinions do not count as two
    independent confirmations. Existing hard stop/targets have priority.
    """
    v=validated(opinions)
    if side not in SIDES:raise ValueError("invalid position side")
    active=[x for x in v if x.fresh and x.side in SIDES]
    support=[x for x in active if x.side==side];opp=[x for x in active if x.side!=side and (x.strong or x.candidate)]
    independent=len({x.family for x in opp})
    def out(action,why):return Decision(action,why,side,len(support),len(opp),None,independent)
    if bar_id<=state.last_bar:return out("HOLD","DUPLICATE_BAR")
    # A gap in assessments cannot supply consecutive evidence.
    if state.last_bar>=0 and bar_id-state.last_bar!=300:state.opposing_streak=0
    state.last_bar=bar_id
    if state.pending:return out("HOLD","PENDING_EXECUTION_CONFIRMATION")
    if len(v)==5:
        if independent<3:
            state.opposing_streak=0
            return out("HOLD","NO_3_INDEPENDENT_OPPOSE")
        state.opposing_streak+=1
        if independent>=4 and structure_exit:
            state.pending="EXIT"
            return out("EXIT","STRUCTURE_BREAK_4_OF_5")
        if aegis_adverse_critical or independent==5 or state.opposing_streak>=2:
            state.pending="EXIT"
            return out("EXIT","CONFIRMED_3_OF_5_OPPOSE")
        return out("HOLD","WATCH_3_OF_5_OPPOSE")
    if len(opp)<2 or independent<2:
        state.opposing_streak=0
        return out("HOLD","NO_INDEPENDENT_MAJORITY")
    state.opposing_streak+=1
    if len(opp)==3 or aegis_adverse_critical or (state.reduced and state.opposing_streak>=2):
        state.pending="EXIT";return out("EXIT","UNANIMOUS_OR_CONFIRMED_ADVERSE")
    if state.opposing_streak>=2 and not state.reduced:
        state.pending="REDUCE";return out("REDUCE","TWO_CONSECUTIVE_2_OF_3_OPPOSE")
    return out("HOLD","WATCH_OPPOSING_MAJORITY")

def mark_filled(state,action):
    if state.pending!=action or action not in ("REDUCE","EXIT"):raise ValueError("unexpected fill")
    if action=="REDUCE":
        state.reduced=True
        state.opposing_streak=0
    state.pending=""

def mark_rejected(state,action):
    if state.pending!=action:raise ValueError("unexpected rejection")
    state.pending=""
