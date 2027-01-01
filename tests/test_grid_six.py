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
