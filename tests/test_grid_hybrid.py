import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import grid_hybrid as h,basket_grid_six as six,grid_report_six as report

class Hybrid(unittest.TestCase):
    def rows(self,volume):
        return [[i*300000,50000,50100,49900,50000,100] for i in range(20)]+[[20*300000,50000,50100,49900,50000,volume]]

    def test_filters_own_engine_not_other_candidates(self):
        s=dict(hour="RANGE",quarter="SHORT",atr=100,trigger="CONFLICT",
               patterns=["E5_BOS_RETEST_LONG","E6_SQUEEZE_LONG","E3_SWEEP_SHIFT_LONG"])
        h.filter_signals(s,self.rows(120))
        self.assertEqual(s["trigger"],"E3_SWEEP_SHIFT_LONG")
        self.assertEqual(len(s["blocked_patterns"]),2)
        self.assertEqual(s["market_regime"],"TRANSITION")

    def test_volume_and_e6_alignment(self):
        for side in ("LONG","SHORT"):
            s=dict(hour="RANGE",quarter=side,atr=100,trigger="E5_BOS_RETEST_"+side,
                   patterns=["E5_BOS_RETEST_"+side,"E6_SQUEEZE_"+side])
            h.filter_signals(s,self.rows(99))
            self.assertEqual(s["trigger"],"E6_SQUEEZE_"+side)
            self.assertIn("RETEST_VOLUME_BELOW_AVG20",s["blocked_patterns"][0])
            s.update(patterns=["E5_BOS_RETEST_"+side],trigger="E5_BOS_RETEST_"+side)
            h.filter_signals(s,self.rows(100))
            self.assertEqual(s["trigger"],"E5_BOS_RETEST_"+side)

    def test_dynamic_plan_frozen_and_history(self):
        b=dict(cash=300.,legs={},closed=0,cooldown=0)
        tag="E2_PULLBACK_LONG"
        s=dict(hour="LONG",quarter="LONG",atr=300,bar=1,patterns=[tag],trigger=tag)
        self.assertEqual(six.advance_hybrid(b,s,60000,1),"OPEN_"+tag)
        a=b["basket"];plan=dict(a["grid_plan"]);stop=a["stop"];step=b["step"]
        self.assertEqual(plan["spacing_driver"],"ATR")
        self.assertAlmostEqual(step,255*5/6)
        self.assertAlmostEqual(a["risk"],.9)
        self.assertIn("Entry regime TREND_LONG",report.positions(b,1))
        s.update(atr=900,quarter="SHORT",bar=2)
        six.advance_hybrid(b,s,60001,2)
        self.assertEqual(a["grid_plan"],plan)
        self.assertEqual((stop,step),(a["stop"],b["step"]))
        self.assertEqual(six.advance_hybrid(b,s,62000,3),"CLOSE_TP")
        self.assertEqual(b["history"][0]["grid_plan"],plan)
        self.assertIn("Entry regime TREND_LONG",report.history(b))

    def test_data_wait_never_replans(self):
        b=dict(cash=300.,legs={},closed=0,cooldown=0)
        self.assertEqual(six.advance_hybrid(b,dict(hour="UNKNOWN",bar=1,trigger="DATA_WAIT"),50000,1),"DATA_WAIT")
