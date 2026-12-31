import sys, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_v32_macd as grid
from trading.basket_grid import entry_side


class ClassicMACD(unittest.TestCase):
    @patch("trading.basket_grid_v35.detect",return_value=[("IFVG","SHORT")])
    def test_signal(self,_):
        rows=[[i,50000,50001,49999,50000,1] for i in range(200)]
        for rsi in (1,99):
            s=dict(hour="RANGE",atr=100,ema=(50000,)*3,rsi=rsi)
            grid.evaluate(s,rows)
            self.assertEqual(entry_side(s),"PAUSE")
        rows[-1][4]=50001
        s.update(hour="LONG")
        grid.evaluate(s,rows)
        self.assertEqual(entry_side(s),"LONG")
        self.assertEqual(s["patterns"],["MACD_CROSS_LONG"])

    def test_classic_exit_and_adds(self):
        b=dict(cash=300.,legs={},closed=0,cooldown=0)
        s=dict(hour="LONG",atr=100,bar=1,trigger="MACD_CROSS_LONG",patterns=["MACD_CROSS_LONG"])
        tick=grid.BasketGrid.process
        self.assertEqual(tick(b,s,50000,0),"OPEN_MACD_CROSS_LONG")
        self.assertEqual(b["basket"]["stop"],49000)
        self.assertEqual(tick(b,s,50500,1),"HOLD")
        self.assertEqual(tick(b,s,49800,2),"ADD")
        self.assertEqual(tick(b,s,49600,3),"ADD")
        self.assertEqual(tick(b,s,49890,4),"CLOSE_TP")
        self.assertGreater(b["cash"],300)
