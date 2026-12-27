import unittest
from dataclasses import replace
from smc_reversal_v12 import scan,price_plan,SetupConfig,RiskConfig,_bias_ok
from test_smc_reversal_v11 import fixture
from smc_reversal_v11 import Bar

def example():
    m,m15,h1,h4,t=fixture()
    h1=[Bar(b.t,100,100.5,99.9,100,100) for b in h1]
    h1[50]=replace(h1[50],l=99.50)
    return m,m15,h1,h4,t

class Tests(unittest.TestCase):
    def test_context(self):
        self.assertTrue(_bias_ok("LONG","NEUTRAL","LONG","support"))
        self.assertFalse(_bias_ok("SHORT","SHORT","LONG","no_dual_opposition"))
        self.assertFalse(_bias_ok("NEUTRAL","NEUTRAL","LONG","support"))
        self.assertTrue(_bias_ok("NEUTRAL","NEUTRAL","LONG","no_dual_opposition"))
    def test_causal_scan(self):
        m,m15,h1,h4,t=example()
        c=SetupConfig(context="no_dual_opposition",fib_min=.5,displacement=.35)
        r=scan(m,m15,h1,h4,start=t-5000,asof=t,config=c)
        self.assertTrue(r,r)
        self.assertEqual(r[-1]['side'],'LONG')
        for p in r:
            cutoff=p["asof"]
            truncated=scan(m,m15,h1,h4,start=t-5000,asof=cutoff,config=c)
            self.assertIn(p,truncated)
        future=Bar(t+300,100,250,1,125,1000)
        self.assertEqual(r,scan(m+[future],m15+[future],h1+[future],h4+[future],start=t-5000,asof=t,config=c))
    def test_price_risk(self):
        p=dict(side="LONG",shock=False,quality={"score":2},atr=1.0,extreme=99,opposing=[])
        c=RiskConfig(floor_atr=3,cost_cap=.25)
        reason,x=price_plan(p,c,entry=100,cost_price=.50)
        self.assertEqual(reason,"PASS")
        self.assertEqual(x["sl"],97)
        self.assertAlmostEqual(x["tp"],104.05)
        self.assertEqual(price_plan(p,c,entry=100,cost_price=.8)[0],"COST")
        self.assertEqual(price_plan({**p,"opposing":[(102,103)]},c,entry=100,cost_price=.5)[0],"ROOM")
        self.assertEqual(price_plan(p,c,entry=98.9,cost_price=.01)[0],"SWEEP_INVALIDATED")
        self.assertEqual(price_plan(p,c,entry=100,cost_price=None)[0],"COST_UNKNOWN")
        self.assertEqual(price_plan(p,c,entry=100,cost_price=.01,market_shock=None)[0],"SHOCK")
    def test_macro_room(self):
        p=dict(side="LONG",shock=False,quality={"score":2},atr=1.0,extreme=99,
               opposing=[(100.1,100.4),(102,103)],h1major=[(102,103)],h4major=[])
        c=RiskConfig(room_mode="macro")
        self.assertEqual(price_plan(p,c,entry=100,cost_price=.5)[0],"PASS")
        self.assertEqual(price_plan(p,replace(c,room_mode="all"),entry=100,cost_price=.5)[0],"ROOM")
        self.assertEqual(price_plan({**p,"h4major":[(102,103)]},c,entry=100,cost_price=.5)[0],"ROOM")
        self.assertEqual(price_plan({**p,"h1major":[(100.5,101)]},c,entry=100,cost_price=.5)[0],"ROOM")
    def test_mirror(self):
        p=dict(side="SHORT",shock=False,quality={"score":1},atr=1,extreme=101,opposing=[])
        reason,x=price_plan(p,RiskConfig(),entry=100,cost_price=.5)
        self.assertEqual(reason,"PASS")
        self.assertEqual(x["sl"],103)
        self.assertAlmostEqual(x["tp"],95.95)
if __name__=='__main__':unittest.main()
