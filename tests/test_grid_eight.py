import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_eight as e
from trading.grid_stats import basket_positions

class Eight(unittest.TestCase):
    def setUp(self):
        self.b=dict(cash=3000.,legs={},closed=0,cooldown=0)
        self.s=dict(bar=1,atr=100,hour="RANGE",patterns=[
            k+"_TEST_"+("LONG" if i%2 else "SHORT") for i,k in enumerate(e.NAMES)],
            stops={"E6":49000,"E7":51000,"E8":49000},ny_day="2026-12-18")

    def test_independent_cap_restart(self):
        e.advance(self.b,self.s,50000,0)
        self.assertEqual(len(self.b["legs"]),8)
        self.b=json.loads(json.dumps(self.b))
        e.advance(self.b,self.s,50000,1)
        self.assertEqual(len(self.b["legs"]),8)
        self.assertIn("Σ SHORT",basket_positions(self.b))
        self.assertIn("Σ LONG",basket_positions(self.b))
        for v in self.b["legs"].values():
            self.assertLessEqual(v["risk"],1.25)
            self.assertGreaterEqual(v["risk"],1)
            self.assertAlmostEqual(e.pnl(v,v["sl"]),-v["risk"])
            self.assertAlmostEqual(e.pnl(v,v["tp"]),v["risk"]*v["target"])
        self.s.update(patterns=[],atr=0)
        e.advance(self.b,self.s,52000,2)
        self.assertEqual(self.b["closed"],8)
        self.assertEqual(len(self.b["eight_stats"]),8)

    def test_daily_limit(self):
        self.s["patterns"]=["E7_ORB_SHORT"]
        e.advance(self.b,self.s,50000,0)
        e.advance(self.b,self.s,48000,1)
        self.s["bar"]+=300000
        e.advance(self.b,self.s,50000,2)
        self.assertFalse(self.b["legs"])
