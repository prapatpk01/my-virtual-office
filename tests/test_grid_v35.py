import sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_v35 as bg
from trading.grid_stats import basket_stats


class MACD(unittest.TestCase):
    def test_macd(self):
        line,signal,hist=list(bg.macd([100]*60+[101]))[-1]
        self.assertAlmostEqual(line,2/13-2/27)
        self.assertAlmostEqual(signal,line*.2)
        self.assertAlmostEqual(hist,line*.8)

    def test_volume_retest(self):
        rows=[[0,99,100,98,99,10]]*20+[[1,99,103,99,102,15],[2,100,102,99.95,101,8]]
        self.assertTrue(bg.retest(rows,1,1))
        self.assertTrue(bg.retest([[t,-o,-l,-h,-c,v] for t,o,h,l,c,v in rows],-1,1))
        rows[-2][-1]=9
        self.assertFalse(bg.retest(rows,1,1))

    @patch("trading.basket_grid_v35.detect",return_value=[("IFVG","SHORT")])
    def test_no_rsi_or_ifvg(self,_):
        s=dict(hour="LONG",quarter="LONG",micro="LONG",atr=200,ema=(50000,)*3,bar=1)
        rows=[[i,50000,50001,49999,50000,10] for i in range(200)]
        bg.evaluate(s,rows)
        self.assertEqual(s["trigger"],"WAIT_MACD")
        rows[-1][4]=50001
        bg.evaluate(s,rows)
        self.assertEqual(s["trigger"],"MACD_CROSS_LONG")
        b=dict(cash=300.,legs={},closed=0,cooldown=0)
        bg.advance(b,s,50001,1)
        msg=basket_stats(b,s,1)
        self.assertIn("MACD",msg)
        self.assertNotIn("RSI",msg)
        self.assertNotIn("IFVG",msg)
