import json, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_v34 as bg
from trading.grid_stats import basket_positions


class AdaptiveBasket(unittest.TestCase):
    def setUp(self):
        self.b=dict(cash=300.,legs={},closed=0,cooldown=0)
        self.s=dict(hour="LONG",bar=0,atr=200,rsi=29,trigger="RSI4",ema=(1,1,1))
        self.assertEqual(bg.advance(self.b,self.s,50000,0),"OPEN_RSI4")

    def step(self,i,p,**kw):
        self.s.update(bar=i*300000,**kw)
        self.b=json.loads(json.dumps(self.b))
        return bg.advance(self.b,self.s,p,i*300)

    def test_confirm(self):
        self.assertEqual(self.step(1,49800,bos=-1,expansion=-1,boundary=49900),"ADD_PAUSED")
        self.assertEqual(self.step(2,49850,close=49850,bos=0),"CLOSE_STRUCTURE")
        self.assertIn("RSI4 ×1",bg.analytics(self.b))
        self.assertAlmostEqual(300-self.b["cash"],self.b["setups"]["RSI4"]["loss"])

    def test_reclaim(self):
        self.step(1,49800,bos=-1,expansion=-1,boundary=49900)
        self.assertEqual(self.step(2,49950,close=49950,bos=0),"HOLD")

    def test_stop_ratchet(self):
        self.step(1,50000,atr=100)
        self.step(2,50000,atr=350)
        self.assertEqual(self.b["basket"]["stop"],49500)
        self.assertEqual(self.b["step"],350)
        self.assertEqual(self.step(3,49500),"CLOSE_SL")

    def test_trail(self):
        self.assertEqual(self.step(1,50500),"HOLD")
        self.assertEqual(self.step(2,50250),"CLOSE_TP")
        self.assertGreater(self.b["cash"],300)

    def test_basket(self):
        self.assertEqual(self.step(1,49800),"ADD")
        self.assertEqual(self.step(2,49600),"ADD")
        self.assertIn("0.08R",basket_positions(self.b))
        self.assertEqual(self.step(3,49900),"HOLD")
        self.assertEqual(self.step(4,50100),"CLOSE_TP")

    def test_momentum(self):
        self.step(1,50600,rsi=65,ema=(3,2,1))
        self.assertIn("0.80R",basket_positions(self.b))
        self.step(2,50600,hour="RANGE")
        self.assertIn("0.65R",basket_positions(self.b))

    def test_context_only(self):
        for trigger in ("RSI4","IFVG_LONG","IFVG_SHORT"):
            self.s.update(trigger=trigger,patterns=["IFVG_LONG","IFVG_SHORT"])
            bg.filter_entries(self.s)
            self.assertEqual(bg.entry_side(self.s),"PAUSE")

    def test_independent_setup(self):
        for trigger in ("RSI4","IFVG_LONG"):
            self.s.update(trigger=trigger,patterns=["IFVG_LONG","PULLBACK_LONG"])
            bg.filter_entries(self.s)
            self.assertEqual(self.s["trigger"],"PULLBACK_LONG")
            self.assertEqual(bg.entry_side(self.s),"LONG")

    def test_preserve_range_and_veto(self):
        for trigger in ("RANGE_RSI_LONG","RANGE_RSI_SHORT","CONFLICT","VOLATILITY_GUARD"):
            self.s.update(hour="RANGE",trigger=trigger,patterns=["RETEST_LONG"])
            bg.filter_entries(self.s)
            self.assertEqual(self.s["trigger"],trigger)
