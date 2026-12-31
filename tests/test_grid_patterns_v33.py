import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.grid_patterns import patterns
from trading.basket_grid_v33 import evaluate,entry_side

class Patterns(unittest.TestCase):
    def setUp(self):
        self.b=[(100,101,99,100)]*30
    def check(self,name,bar,prior="LONG"):
        self.b[-1]=bar
        self.assertIn(name,patterns(self.b,100,99.9,1,prior,"LONG"))
    def test_break(self):
        self.check("BOS",(100,103,99,102))
        self.check("CHOCH",(100,103,99,102),"SHORT")
    def test_ma(self):
        self.check("PULLBACK",(100,101,99.9,100.8))
        self.check("RECLAIM",(100,101,99.9,100.8))
    def test_retest(self):
        self.b[-2]=(100,103,99,102)
        self.check("RETEST",(101,102,100.95,101.8))
    def test_gap(self):
        self.b[-2]=(98,98.5,97,98)
        self.check("IFVG",(98,101,97,100))
    def test_reversal(self):
        self.b[-10]=(100,101,98,100)
        self.check("HAMMER",(100,100.5,98,100.4))
        self.check("DOUBLE_BOTTOM",(100,100.5,98,100.4))
    def test_conflict_and_guard(self):
        b=[[i,*x] for i,x in enumerate(self.b)]
        b[-1]=[29,100,100.5,98,100.4]
        s=dict(hour="RANGE",atr=1,ema=(100,100,100),rsi=76,prev_rsi=80)
        evaluate(s,b)
        self.assertEqual(s["trigger"],"CONFLICT")
        self.assertEqual(entry_side(s),"PAUSE")
        s.update(hour="LONG",rsi=51)
        evaluate(s,b)
        self.assertEqual(entry_side(s),"LONG")
        s.update(detail="VOLATILITY_GUARD")
        evaluate(s,b)
        self.assertEqual(entry_side(s),"PAUSE")
    def test_short(self):
        b=[[i,*x] for i,x in enumerate(self.b)]
        b[-1]=[29,100,102,99.5,99.6]
        s=dict(hour="RANGE",atr=1,ema=(100,100,100),rsi=50)
        evaluate(s,b)
        self.assertIn("SHOOTING_STAR_SHORT",s["patterns"])
        self.assertEqual(entry_side(s),"SHORT")

class SmcTests(unittest.TestCase):
    def setUp(self):
        self.b=[(100,100.5,99.5,100)]*49
    def hits(self,side="LONG"):
        from trading.grid_patterns import smc
        return smc(self.b,1,side)
    def test_sweep(self):
        self.b[-1]=(99.3,101,99,100)
        self.assertIn("LIQ_SWEEP",self.hits())
        self.b[-1]=(99,100,98,99.2)
        self.assertNotIn("LIQ_SWEEP",self.hits())
    def test_mss(self):
        self.b[-2]=(99.3,100,99,100)
        self.b[-1]=(100,102,99.9,101)
        self.assertIn("SWEEP_MSS",self.hits())
    def test_pd(self):
        self.b[0]=(98,99,95,97)
        self.b[1]=(105,110,104,108)
        self.b[-1]=(100,102,99.5,101)
        self.assertIn("DISCOUNT_REJECT",self.hits())
        self.assertIn("PREMIUM_REJECT",self.hits("SHORT"))
        self.assertIn("OTE",self.hits())
        self.b[-1]=(100,100.5,99.5,100.1)
        self.assertNotIn("DISCOUNT_REJECT",self.hits())
    def test_fresh(self):
        self.b[-4:]=[(100,100.5,99.5,99.8),(99.8,103,99.7,102),(102,103,101,102),(100.4,102,100,101)]
        self.assertIn("DEMAND",self.hits())
        self.assertIn("SUPPLY",self.hits("SHORT"))
        self.assertIn("ORDER_BLOCK",self.hits())
        self.b[-2]=(102,103,100.2,102)
        self.assertNotIn("DEMAND",self.hits())
    def test_fvg(self):
        self.b[-4:]=[(100,100.5,99.5,99.8),(99.8,103,99.7,102),(102,103,101,102),(101,102,100.8,101.6)]
        self.assertIn("FVG_RETEST",self.hits())
    def test_mirrored(self):
        from trading.grid_patterns import detect
        self.b[-1]=(99.3,101,99,100)
        rows=[[i,200-o,200-l,200-h,200-c] for i,(o,h,l,c) in enumerate(self.b)]
        s=dict(hour="RANGE",ema=(100,100,100),atr=1)
        self.assertIn(("LIQ_SWEEP","SHORT"),detect(rows,s))
        s["hour"]="LONG"
        self.assertNotIn(("LIQ_SWEEP","SHORT"),detect(rows,s))
