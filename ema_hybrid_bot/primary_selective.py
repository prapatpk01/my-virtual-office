"""Named, read-only dual-engine policy. Does not place or manage orders."""
from dual_candidate import evaluate_pair

POLICY_NAME = "TH_PRIMARY_EMA_SELECTIVE"
EMA_MIN_SCORE = 75

def evaluate_primary_selective(strategy, symbol, native_h1, native_m15,
                               hunter_bars, hunter_context, *, as_of, price,
                               bid, ask, native_state=None, hunter_state=None,
                               position_open=False, pending=False, slots_available=True,
                               allow_secondary=True):
    """TH V2.2 Score80 primary; EMA V3.1B secondary only with strong TH support.
    Qualified conflicting candidates or strong opposing context veto entry.
    Disabling secondary keeps EMA context veto active.
    """
    return evaluate_pair(
        strategy, symbol, native_h1, native_m15, hunter_bars, hunter_context,
        as_of=as_of, price=price, bid=bid, ask=ask,
        native_state=native_state, hunter_state=hunter_state,
        position_open=position_open, pending=pending, slots_available=slots_available,
        policy="VETO_CONTEXT", prefer="TH_V22", native_min_score=EMA_MIN_SCORE,
        native_support_required=True, native_entry_enabled=allow_secondary,
    )

def evaluate_first_valid(strategy, symbol, native_h1, native_m15,
                         hunter_bars, hunter_context, *, as_of, price,
                         bid, ask, native_state=None, hunter_state=None,
                         position_open=False, pending=False, slots_available=True,
                         allow_secondary=True):
    """Independent setups, V2.2 priority even on simultaneous opposition.
    Keep native score75, own market/risk/quality rules and host symbol gates.
    """
    return evaluate_pair(
        strategy,symbol,native_h1,native_m15,hunter_bars,hunter_context,
        as_of=as_of,price=price,bid=bid,ask=ask,native_state=native_state,
        hunter_state=hunter_state,position_open=position_open,pending=pending,
        slots_available=slots_available,policy="FIRST_VALID",prefer="TH_V22",
        native_min_score=EMA_MIN_SCORE,native_support_required=False,
        native_entry_enabled=allow_secondary,
    )

