import sys,unittest,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_six as six


class Six(unittest.TestCase):
    def test_squeeze(self):
        rows=[[i*300000,100,101,99,100,10] for i in range(141)]
        self.assertIsNone(six.squeeze(rows))
        rows[-1][2:]=[103,99,102,11]
        self.assertEqual(six.squeeze(rows),"LONG")
        rows[-1][5]=10
        self.assertIsNone(six.squeeze(rows))

    def test_classic(self):
        b=dict(cash=300.,legs={},closed=0,cooldown=0)
        s=dict(hour="LONG",atr=100,bar=1,patterns=["E6_SQUEEZE_LONG"],trigger="E6_SQUEEZE_LONG")
        six.advance(b,s,50000,0)
        self.assertEqual(b["basket"]["engine"],"E6")
        self.assertAlmostEqual(b["basket"]["risk"],.9)
        six.advance(b,s,51000,1)
        self.assertEqual(b["engines"]["E6"]["n"],1)
        self.assertNotIn("E7",six.analytics(b))

    def test_drain(self):
        b=dict(cash=300.,closed=0,cooldown=0,legs={})
        s=dict(bar=0,atr=100,hour="LONG",patterns=["E2_TEST_LONG"])
        six.eight.advance(b,s,50000,0)
        self.assertEqual(len(b["legs"]),1)
        six.drain(b,49800,301)
        self.assertEqual(len(b["legs"]),1)
        six.drain(b,52000,601)
        self.assertFalse(b["legs"])
        self.assertFalse(b.get("eight"))
        self.assertEqual(b["closed"],1)

    def test_breakout_add_and_stop(self):
        for d,side in ((1,"LONG"),(-1,"SHORT")):
            b=dict(cash=300.,legs={},closed=0,cooldown=0)
            tag="E5_BOS_RETEST_"+side
            s=dict(hour=side,atr=100,bar=1,patterns=[tag],trigger=tag,breakout_level=50000-d*210)
            six.advance(b,s,50000,0)
            s.update(bar=2,m5_close=50000-d*220,breakout_level=1)
            self.assertEqual(six.advance(b,s,50000-d*200,300),"ADD_PAUSED")
            s.update(bar=3,m5_close=50000-d*195)
            self.assertEqual(six.advance(b,s,50000-d*200,600),"ADD")
            s.update(m5_close=50000-d*500)
            self.assertEqual(six.advance(b,s,50000-d*1100,900),"CLOSE_SL")

    def test_manual_paper_migration(self):
        b=dict(cash=300.,closed=0,cooldown=0,legs={})
        s=dict(bar=0,atr=100,hour="LONG",patterns=["E2_TEST_LONG"])
        six.eight.advance(b,s,50000,0)
        before=b["cash"]
        pos=next(iter(b["legs"].values()))
        expected=six.eight.pnl(pos,49950)
        six.drain(b,49950,301,close_legacy=True)
        self.assertFalse(b.get("eight"))
        self.assertFalse(b["legs"])
        self.assertEqual(b["history"][0]["reason"],"MIGRATION")
        self.assertAlmostEqual(b["cash"],before+expected)
        self.assertEqual(b["closed"],1)
        self.assertEqual(b["results"]["MIGRATION"],1)
        # Persisted state now enters normal six-engine logic.
        next_signal=dict(hour="LONG",atr=100,bar=300000,patterns=["E6_SQUEEZE_LONG"],trigger="E6_SQUEEZE_LONG")
        self.assertEqual(six.advance(b,next_signal,49950,601),"OPEN_E6_SQUEEZE_LONG")


    def test_six_legs_same_stop_and_budget_both_directions(self):
        from trading.basket_grid import leg_values
        from trading import grid_report_six as report
        for d,side in ((1,"LONG"),(-1,"SHORT")):
            b=dict(cash=298.7135,legs={},closed=0,cooldown=0)
            tag="E2_PULLBACK_"+side
            s=dict(hour=side,atr=58.6,bar=1,patterns=[tag],trigger=tag)
            px=49381.1
            self.assertEqual(six.advance(b,s,px,10),"OPEN_"+tag)
            a=b["basket"]
            self.assertEqual(a["max_legs"],6)
            self.assertAlmostEqual(a["stop"],px-d*5*.004*px)
            self.assertAlmostEqual(b["step"],.004*px*5/6)
            self.assertGreaterEqual(a["unit"]*min(px,a["stop"]),5.)
            self.assertAlmostEqual(a["risk"],298.7135*.003)
            for i in range(1,6):
                p=px-d*i*b["step"]
                self.assertEqual(six.advance(b,s,p,10+i),"ADD")
                b=json.loads(json.dumps(b))
            a=b["basket"]
            self.assertEqual(len(a["fills"]),6)
            self.assertEqual(b["legs"]["basket6"]["max_legs"],6)
            self.assertIn("6/6",report.positions(b,20))
            self.assertIn("positions=6/6",report.scan_log(b,s,b["last"],"HOLD"))
            self.assertIn("next_grid=FULL",report.scan_log(b,s,b["last"],"HOLD"))
            self.assertLessEqual(-sum(leg_values(a,e,a["stop"])[0] for e in a["fills"]),a["risk"]+1e-9)
            self.assertEqual(six.advance(b,s,a["stop"]+d*.1,21),"HOLD")
            start=b["cash"]
            self.assertEqual(six.advance(b,s,a["stop"],22),"CLOSE_SL")
            self.assertEqual(b["history"][0]["count"],6)
            self.assertLessEqual(start-b["cash"],a["risk"]+1e-9)

    def test_six_leg_round_closes_together_net_positive(self):
        b=dict(cash=300.,legs={},closed=0,cooldown=0)
        s=dict(hour="LONG",atr=100,bar=1,patterns=["E6_SQUEEZE_LONG"],trigger="E6_SQUEEZE_LONG")
        six.advance(b,s,50000,1)
        for i in range(1,6):
            self.assertEqual(six.advance(b,s,50000-i*b["step"],i+1),"ADD")
        self.assertEqual(six.advance(b,s,49900,8),"CLOSE_TP")
        self.assertEqual(b["history"][0]["count"],6)
        self.assertEqual(b["history"][0]["exit_detail"],"BASKET_POSITIVE")
        self.assertGreater(b["history"][0]["net"],0.)
        self.assertEqual(b["engines"]["E6"]["n"],1)

    def test_old_open_basket_keeps_five_leg_budget_until_next_round(self):
        from trading import grid_report_six as report
        b=dict(cash=300.,legs={},closed=0,cooldown=0)
        tag="E2_PULLBACK_LONG"
        s=dict(hour="LONG",atr=100,bar=1,patterns=[tag],trigger=tag)
        six.five.advance(b,s,50000,1)
        a=b["basket"]
        self.assertNotIn("max_legs",a)
        stop,step,unit=a["stop"],b["step"],a["unit"]
        for i in range(1,5):
            self.assertEqual(six.advance(b,s,50000-i*step,i+1),"ADD")
        self.assertEqual(six.advance(b,s,49010,6),"HOLD")
        b=json.loads(json.dumps(b))
        self.assertEqual(len(b["basket"]["fills"]),5)
        self.assertEqual((b["basket"]["stop"],b["step"],b["basket"]["unit"]),(stop,step,unit))
        self.assertIn("5/5",report.positions(b,6))
        self.assertIn("รอบใหม่ใช้ 6",report.positions(b,6))
        self.assertEqual(six.advance(b,s,50000,7),"CLOSE_TP")
        s["bar"]=2
        self.assertEqual(six.advance(b,s,50000,8),"OPEN_"+tag)
        self.assertEqual(b["basket"]["max_legs"],6)
