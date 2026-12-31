import json,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_multi as bg


class Multi(unittest.TestCase):
    def setUp(self):
        self.b=dict(cash=300.,legs={},closed=0,cooldown=0)
        self.s=dict(hour="RANGE",quarter="LONG",bar=1,atr=100,ema=(3,2,1))
        self.rows=[[i*300000,100,101,99,100,10] for i in range(60)]

    def test_conflict(self):
        bg.choose(self.s,["E1_WT_LONG","E5_BOS_SHORT"])
        self.assertEqual(bg.advance(self.b,self.s,50000,1),"CONFLICT")
        self.assertFalse(self.b["legs"])

    def test_owner_and_partials(self):
        bg.choose(self.s,["E5_BOS_LONG","E2_PULLBACK_LONG"])
        bg.advance(self.b,self.s,50000,1)
        bg.advance(self.b,self.s,49800,2)
        self.assertEqual(bg.advance(self.b,self.s,50300,3),"PARTIAL_TP")
        self.assertFalse(self.b["engines"])
        self.b=json.loads(json.dumps(self.b))
        bg.choose(self.s,["E4_OTHER_SHORT"])
        self.assertEqual(bg.advance(self.b,self.s,50700,4),"CLOSE_TP")
        self.assertEqual(list(self.b["engines"]),["E2"])
        self.assertEqual(len(self.b["history"][0]["signals"]),2)
        self.assertAlmostEqual(self.b["engines"]["E2"]["gain"],self.b["cash"]-300)
        self.assertIn("100.0%",bg.analytics(self.b))

    @patch("trading.basket_grid_multi.detect",return_value=[("PULLBACK","LONG")])
    def test_ema(self,_):
        self.s.update(hour="LONG",quarter="SHORT")
        bg.evaluate(self.s,self.rows)
        self.assertEqual(self.s["trigger"],"WAIT_SETUP")
        self.s.update(quarter="LONG")
        bg.evaluate(self.s,self.rows)
        self.assertEqual(self.s["trigger"],"E2_PULLBACK_LONG")

    def test_range(self):
        self.s.update(hour="RANGE",quarter="RANGE")
        self.rows[-2][1:5]=[100,100,94,95]
        self.rows[-1][1:5]=[95,100,94,99]
        bg.evaluate(self.s,self.rows)
        self.assertIn("E4_VWAP_RECLAIM_LONG",self.s["patterns"])
        self.s["quarter"]="SHORT"
        bg.evaluate(self.s,self.rows)
        self.assertNotIn("E4_VWAP_RECLAIM_LONG",self.s["patterns"])
        self.s.update(hour="LONG",quarter="RANGE")
        self.assertFalse(bg.vwap_reclaim(self.rows,self.s,1))

    def test_reclaim_short_and_rejections(self):
        self.s.update(hour="RANGE",quarter="RANGE")
        self.rows[-2][1:5]=[100,106,100,105]
        self.rows[-1][1:5]=[105,106,100,101]
        self.assertTrue(bg.vwap_reclaim(self.rows,self.s,-1))
        self.rows[-1][4]=106
        self.assertFalse(bg.vwap_reclaim(self.rows,self.s,-1))
        self.rows[-1][4]=101
        self.rows[-1][0]=86400000
        self.assertFalse(bg.vwap_reclaim(self.rows,self.s,-1))
        self.rows[-1][0]=59*300000
        self.assertFalse(bg.vwap_reclaim(self.rows[1:],self.s,-1))

    def test_retest(self):
        self.rows[-2][1:]=[100,104,100,103,11]
        self.rows[-1][1:]=[101,103,101,102,10]
        self.assertTrue(bg.bos_retest(self.rows,1,1))
        self.rows[-2][5]=9
        self.assertFalse(bg.bos_retest(self.rows,1,1))

    def test_shift(self):
        self.rows[-2][1:5]=[100,101,98,100]
        self.rows[-1][1:5]=[100,103,99,102]
        self.assertTrue(bg.sweep_shift(self.rows,1,1))
        self.rows[-2][3]=99
        self.assertFalse(bg.sweep_shift(self.rows,1,1))

    def test_legacy(self):
        bg.choose(self.s,["WT_HAMMER_LONG"])
        bg.wt.advance(self.b,self.s,50000,1)
        bg.advance(self.b,self.s,50700,2)
        self.assertEqual(self.b["closed"],1)
        self.assertFalse(self.b["engines"])
