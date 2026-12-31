"""Research-only V5.2 chief council, using prototypes in v52_research.

Each engine casts at most one ballot. Candidate weight 1.0 is a setup;
bias/support is not a setup. No orders or account access.
"""
from math import isfinite
from v52_research import NAMES

VERSIONS = {
    'EMA': 'EMA Momentum V3.2',
    'TH': 'Trend Hunter V2.3',
    'REGIME': 'Hybrid Regime V2.0',
    'FIB': 'Fibonacci V5.3',
    'SMC': 'SMC Reversal V1.3',
}
CHIEF = 'EMA'

def ballots(row, min_bias=.5):
    if not 0 < min_bias <= 1:
        raise ValueError('invalid confidence floor')
    values = {name: float(row[name]) for name in NAMES}
    if any(not isfinite(x) or abs(x)>1 for x in values.values()):
        raise ValueError('invalid engine scores')
    return {name: (1 if x>=min_bias else -1 if x<=-min_bias else 0)
            for name,x in values.items()}

def decide(row, min_bias=.5, held=0):
    """Return (side, origin, votes); entry shock veto; exit 3/5 unchanged.

    .25 is a weak bias, .5 support, .75 strong, 1 a candidate.
    Only the selected trigger owner receives its own quorum.
    """
    try:
        votes=ballots(row,min_bias)
    except (KeyError, TypeError, ValueError, OverflowError):
        return 0,None,{}
    if held:
        return (-held if list(votes.values()).count(-held)>=3 else 0),None,votes
    if row.get('regime')=='SHOCK':
        return 0,None,votes
    for name in NAMES:
        side=votes[name]
        if (side and abs(float(row[name]))==1 and
                list(votes.values()).count(side)>=(3 if name==CHIEF else 4)):
            return side,name,votes
    return 0,None,votes
