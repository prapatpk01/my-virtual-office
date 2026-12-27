import unittest
from dataclasses import replace
from unittest.mock import patch
from smc_reversal_v11 import Bar, Config, Zone, MODE, evaluate, _pivots, _bias, _zones, _quality

def bars(n,step,end,price=100):
    return [Bar(end-(n-1-i)*step,price,price+.1,price-.1,price,.0+100) for i in range(n)]

def fixture(short=False):
    end=720000
    m=bars(60,300,end)
    # Prior confirmed swing low 99.60, high 100.50.
    def setb(j,o,h,l,c):
        m[j]=Bar(m[j].t,o,h,l,c,150)
    setb(43,100,100.1,99.60,99.9)
    setb(46,100,100.50,99.9,100.2)
    # Sweep, strong neckline break, fib retest with pin, micro close.
    setb(55,99.9,100.05,99.5,100.0)
    setb(56,100,101.0,99.95,100.9)
    setb(57,100.45,100.55,100.0,100.3)
    setb(58,100.4,100.52,99.98,100.50)
    setb(59,100.5,100.72,100.43,100.68)
    if short:
        m=[Bar(b.t,200-b.o,200-b.l,200-b.h,200-b.c,b.v) for b in m]
    return m,bars(60,900,end),bars(60,3600,end),bars(60,14400,end),end

class Tests(unittest.TestCase):
    def call(self,short=False,**kw):
        m,m15,h1,h4,t=fixture(short)
        args=dict(asof=t,round_trip_cost_price=.02,market_shock=False)
        args.update(kw)
        with patch("smc_reversal_v11._context",return_value=Zone("SHORT" if short else "LONG",99,101,t-1000,"FVG")), patch("smc_reversal_v11._zones",return_value=[]):
            return evaluate(m,m15,h1,h4,**args)
    def test_long_and_short(self):
        for short in (False,True):
            r=self.call(short)
            self.assertEqual(r["status"],"RESEARCH_CANDIDATE",r)
            self.assertEqual(r["mode"],MODE)
            self.assertEqual(r["side"],"SHORT" if short else "LONG")
            self.assertAlmostEqual(abs(r["tp"]-r["reference_entry"])/abs(r["reference_entry"]-r["sl"]),1.35)
    def test_shock(self):
        for v in (True,None):
            self.assertEqual(self.call(market_shock=v)["reason"],"MARKET_SHOCK_OR_UNKNOWN")
    def test_cost(self):
        self.assertEqual(self.call(round_trip_cost_price=None)["reason"],"COST_UNKNOWN")
        self.assertEqual(self.call(round_trip_cost_price=10)["reason"],"COST_BLOCK")
    def test_no_lookahead(self):
        m,m15,h1,h4,t=fixture()
        with patch("smc_reversal_v11._context",return_value=Zone("LONG",99,101,t-1000,"FVG")), patch("smc_reversal_v11._zones",return_value=[]):
            opts=dict(asof=t,round_trip_cost_price=.02,market_shock=False)
            original=evaluate(m,m15,h1,h4,**opts)
            future=Bar(t+300,100,200,1,150,1)
            self.assertEqual(original,evaluate(m+[future],m15+[future],h1+[future],h4+[future],**opts))
            self.assertEqual(evaluate(m[:-1],m15,h1,h4,**{**opts,"asof":t-300})["status"],"WAIT")
            # same setup not repeated on a later close
            nextbar=Bar(t+300,100.68,100.8,100.6,100.75,100)
            self.assertEqual(evaluate(m+[nextbar],m15,h1,h4,**{**opts,"asof":t+300})["status"],"WAIT")
    def test_missing_volume_is_not_pass(self):
        m,m15,*_=fixture()
        q=_quality(m15,[replace(x,v=None) for x in m])
        self.assertIsNone(q["rvol"])
    def test_pivot_confirmation(self):
        b=bars(8,300,2400)
        b[4]=replace(b[4],h=102)
        self.assertFalse(_pivots(b[:6])[0])
        self.assertEqual(_pivots(b[:7])[0],[(4,102,6)])
    def test_end_to_end_without_mock(self):
        m,m15,h1,h4,t=fixture()
        h4=[Bar(b.t,100.5,101,99.9,100.5,100) for b in h4]
        for j,hi,lo in [(40,104,99.9),(43,101,98.5),(48,106,99.9),(51,101,99.45)]:
            h4[j]=replace(h4[j],h=hi,l=lo)
        h1=[Bar(b.t,100,100.5,99.9,100,100) for b in h1]
        h1[50]=replace(h1[50],l=99.50)
        r=evaluate(m,m15,h1,h4,asof=t,round_trip_cost_price=.02,market_shock=False)
        self.assertEqual(r["status"],"RESEARCH_CANDIDATE",r)
        self.assertEqual(r["side"],"LONG")
    def test_gap_fails_closed(self):
        m,m15,h1,h4,t=fixture()
        self.assertEqual(evaluate(m[:40]+m[41:],m15,h1,h4,asof=t,round_trip_cost_price=.02,market_shock=False)["reason"],"M5_GAP")
    def test_flat_no_candidate(self):
        m,m15,h1,h4,t=fixture()
        self.assertEqual(evaluate(m,m15,h1,h4,asof=t,round_trip_cost_price=.02,market_shock=False)["status"],"WAIT")
    def test_bad_config(self):
        with self.assertRaises(ValueError):
            self.call(config=Config(fib_min=.9))
    def test_displacement_block(self):
        self.assertEqual(self.call(config=Config(displacement_atr=100))["status"],"WAIT")
    def test_m15_quality_threshold(self):
        self.assertEqual(self.call(config=Config(min_quality=3))["reason"],"QUALITY")
    def test_zone_invalidation(self):
        t=720000; h=bars(50,3600,t)
        h[35]=replace(h[35],l=98)
        zones=_zones(h)
        self.assertTrue(any(z.kind=="SWING" and z.side=="LONG" for z in zones))
        h[-1]=Bar(t,100,100,97,97,100)
        self.assertFalse(any(z.kind=="SWING" and z.side=="LONG" and z.low<98<z.high for z in _zones(h)))
if __name__=="__main__":
    unittest.main()
