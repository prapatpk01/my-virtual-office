import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_wt as wt
from trading.grid_stats import basket_stats


class WaveGrid(unittest.TestCase):
    def setUp(self):
        self.b=dict(cash=300.,legs={},closed=0,cooldown=0)
        self.s=dict(hour="RANGE",quarter="RANGE",micro="LONG",bar=1,atr=100,
                    wt=-55,wt2=-60,vwap=50200,trigger="WT_HAMMER_LONG",patterns=["WT_HAMMER_LONG"])
        wt.advance(self.b,self.s,50000,0)

    def test_session(self):
        rows=[[0,10,10,10,10,1],[300000,20,20,20,20,3]]
        self.assertEqual(wt.session_vwap(rows),17.5)
        self.assertIsNone(wt.session_vwap(rows[1:]))
        self.assertEqual(wt.session_vwap(rows+[[86400000,30,30,30,30,1]]),30)

    def test_exit(self):
        self.assertIn("VWAP",basket_stats(self.b,self.s,1))
        self.assertEqual(wt.advance(self.b,self.s,50199,1),"HOLD")
        self.assertEqual(wt.advance(self.b,self.s,50200,2),"CLOSE_TP")
        self.assertGreater(self.b["cash"],300)

    def test_fee_and_legacy(self):
        self.s["vwap"]=50001
        self.assertEqual(wt.advance(self.b,self.s,50002,1),"HOLD")
        del self.b["basket"]["wt"]
        self.assertEqual(wt.advance(self.b,self.s,50200,2),"HOLD")
        self.assertEqual(wt.advance(self.b,self.s,49000,3),"CLOSE_SL")

    @patch("trading.basket_grid_wt.detect",return_value=[("SUPPLY","SHORT")])
    @patch("trading.basket_grid_wt.wave",return_value=[(65,62),(58,61)])
    def test_short(self,*_):
        rows=[[0,100,100,100,100,10],[300000,110,110,110,110,10]]
        wt.evaluate(self.s,rows)
        self.assertEqual(self.s["trigger"],"WT_SUPPLY_SHORT")
        self.s["hour"]="LONG"
        wt.evaluate(self.s,rows)
        self.assertEqual(self.s["trigger"],"WAIT_WT")
