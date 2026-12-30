import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.grid_patterns import patterns
from trading.basket_grid import evaluate,entry_side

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
        s=dict(hour="RANGE",atr=1,ema=(100,100,100),rsi=76)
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
