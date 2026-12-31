import unittest
from itertools import product
from v52_chief_research import decide, VERSIONS
from v52_research import NAMES

class ChiefResearch(unittest.TestCase):
    def test_exhaustive(self):
        for scores in product((-1.,-.75,-.5,-.25,0.,.25,.5,.75,1.),repeat=5):
            row=dict(zip(NAMES,scores),regime='TREND')
            expected={k: 1 if v>=.5 else -1 if v<=-.5 else 0 for k,v in zip(NAMES,scores)}
            d,origin,votes=decide(row)
            self.assertEqual(votes,expected)
            eligible=[k for k in NAMES if abs(row[k])==1 and list(votes.values()).count(votes[k]) >= (3 if k=='EMA' else 4)]
            self.assertEqual(origin,eligible[0] if eligible else None)
            self.assertEqual(d,votes[eligible[0]] if eligible else 0)
            for side in (-1,1):
                self.assertEqual(decide(row,held=side)[0]==-side,list(votes.values()).count(-side)>=3)
    def test_no_borrow(self):
        # Chief supports but has no trigger. Third vote can never be borrowed.
        self.assertEqual(decide(dict(EMA=.75,TH=1,REGIME=.5,FIB=0,SMC=0,regime='TREND'))[:2],(0,None))
        self.assertEqual(decide(dict(EMA=1,TH=.75,REGIME=.5,FIB=0,SMC=0,regime='TREND'))[:2],(1,'EMA'))
        self.assertEqual(decide(dict(EMA=.75,TH=1,REGIME=.5,FIB=.5,SMC=0,regime='TREND'))[:2],(1,'TH'))
        self.assertEqual(decide(dict(EMA=1,TH=1,REGIME=1,FIB=1,SMC=1,regime='SHOCK'))[:2],(0,None))
        self.assertEqual(decide(dict(EMA=float('nan')))[:2],(0,None))
