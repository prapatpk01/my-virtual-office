import sys,unittest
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
