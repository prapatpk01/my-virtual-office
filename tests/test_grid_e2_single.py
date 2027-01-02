import copy,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_e2 as e2,grid_report_e2 as report,basket_grid_six as old

def book():return dict(cash=300.,legs={},closed=0,cooldown=0)
def sig(side="LONG",**kw):
    s=dict(hour=side,quarter=side,bar=300000,atr=100,trigger="E2_PULLBACK_"+side,patterns=["E2_PULLBACK_"+side])
    s.update(kw);return s

class SingleGrid(unittest.TestCase):
    def test_five_fixed_levels_and_averaging_long_short(self):
        for side,d in (("LONG",1),("SHORT",-1)):
            b=book();s=sig(side)
            self.assertEqual(e2.advance(b,s,60000,1),"OPEN_E2_PULLBACK_"+side)
            a=b["basket"];levels=list(a["levels"]);stop=a["stop"];q=a["unit"]
            self.assertEqual(len(levels),5)
            self.assertAlmostEqual(a["risk"],.9)
            self.assertEqual(levels,[60000-d*i*300 for i in range(5)])
            self.assertAlmostEqual(stop,60000-d*1500)
            self.assertEqual(e2.advance(b,s,levels[2],2),"ADD")
            self.assertEqual(a["fills"],levels[:3])
            self.assertEqual(e2.advance(b,s,levels[2],3),"HOLD")
            self.assertEqual(e2.advance(b,dict(s,atr=1000,hour="UNKNOWN",trigger="DATA_WAIT"),levels[4],4),"ADD")
            self.assertEqual(a["fills"],levels)
            self.assertEqual(a["levels"],levels)
            self.assertEqual(a["stop"],stop)
            v=e2.values(a,stop)
            self.assertLessEqual(-v["net"],a["risk"]+1e-10)
            self.assertEqual(e2.advance(b,s,levels[4],5),"HOLD")
            self.assertEqual(e2.advance(b,s,stop,6),"CLOSE_SL")
            self.assertEqual(b["history"][0]["count"],5)

    def test_exact_threshold_no_partial_and_round_restart(self):
        for n in (1,2,3,4,5):
            for side,d in (("LONG",1),("SHORT",-1)):
                b=book();s=sig(side);e2.advance(b,s,60000,1)
                a=b["basket"]
                if n>1:self.assertEqual(e2.advance(b,s,a["levels"][n-1],2),"ADD")
                v=e2.values(a,60000)
                self.assertEqual(e2.advance(b,s,v["tp"]-d*.01,3),"HOLD")
                self.assertEqual(len(a["fills"]),n)
                self.assertEqual(b["closed"],0)
                self.assertEqual(e2.advance(b,s,v["tp"]+d*.01,4),"CLOSE_TP")
                self.assertFalse(b["legs"])
                r=b["history"][0];self.assertGreater(r["net_r"],.65)
                self.assertEqual(r["count"],n);self.assertEqual(r["partials"],0)
                self.assertAlmostEqual(b["cash"]-300,r["net"])
                self.assertEqual(e2.advance(b,s,60000,5),"WAIT_NEW_BAR")
                self.assertEqual(e2.advance(b,dict(s,bar=600000),60000,6),"OPEN_E2_PULLBACK_"+side)

    def test_gap_stop_before_any_grid_fill(self):
        b=book();s=sig();e2.advance(b,s,60000,1)
        self.assertEqual(e2.advance(b,s,58000,2),"CLOSE_SL")
        self.assertEqual(b["history"][0]["count"],1)

    def test_wrong_engine_no_entry(self):
        b=book()
        self.assertEqual(e2.advance(b,sig(trigger="E6_SQUEEZE_LONG"),60000,1),"E6_SQUEEZE_LONG")
        self.assertFalse(b.get("basket"))

    def test_legacy_no_add(self):
        b=book();s=sig(trigger="E6_SQUEEZE_LONG",patterns=["E6_SQUEEZE_LONG"])
        old.advance(b,s,60000,1)
        a=b["basket"];self.assertTrue(e2.old_round(b))
        event=e2.settle_legacy(b,s,60000-b["step"],2)
        self.assertEqual(event,["ADD_PAUSED"])
        self.assertEqual(len(a["fills"]),1)

    def test_report_fixed_pending_levels_and_read_only(self):
        b=book();s=sig();e2.advance(b,s,60000,1)
        oldbook=copy.deepcopy(b);msg=report.positions(b,2)
        self.assertIn("1/5",msg);self.assertEqual(msg.count("WAITING"),4)
        self.assertIn("Net R",msg);self.assertIn("0.65R",msg)
        self.assertEqual(oldbook,b)
        self.assertIn("E2 SINGLE GRID",report.scan_log(b,s,60000,"HOLD"))

    def test_signal_macd_vwap_and_htf(self):
        rows=[[i*300000,100,101,99,100,10] for i in range(60)]
        rows[-1]=[59*300000,100,102,99.9,101,10]
        s=sig(ema=(100.,99.,98.),atr=1,detail="READY")
        with patch.object(e2,"macd",return_value=iter([(0,0,0),(1,0,1)])),patch.object(e2,"session_vwap",return_value=100):
            e2.evaluate(s,rows)
        self.assertEqual(s["trigger"],"E2_PULLBACK_LONG")
        s=sig(ema=(100.,99.,98.),quarter="SHORT",atr=1,detail="READY")
        with patch.object(e2,"macd",return_value=iter([(0,0,0),(1,0,1)])),patch.object(e2,"session_vwap",return_value=100):
            e2.evaluate(s,rows)
        self.assertEqual(s["trigger"],"WAIT_HTF")
