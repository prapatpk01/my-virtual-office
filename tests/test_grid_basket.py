import sys,json,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.basket_grid import advance,trigger
from trading.grid_stats import stats

class Basket(unittest.TestCase):
    def setUp(self):
        self.b=dict(cash=300,legs={},closed=0,cooldown=0,v2=True)
        self.s=dict(hour="SHORT",bar=1,atr=100,rsi=71,trigger="RSI4",ema=(2,1,3))
    def test_short(self):
        self.assertEqual(trigger(self.s,[1]*200),"RSI4")
        for i in range(5):
            advance(self.b,self.s,50000+200*i,i)
            self.b=json.loads(json.dumps(self.b))
        self.assertEqual(self.b["legs"]["basket5"]["entry"],50400)
        self.assertIn("5/5",stats(self.b,None,True,5))
        self.assertEqual(advance(self.b,self.s,50000,6),"CLOSE_TP")
        self.assertEqual(self.b["closed"],1)
        self.assertEqual(advance(self.b,self.s,50000,7),"WAIT_NEW_BAR")
    def test_long_exit(self):
        self.s.update(hour="LONG",rsi=29)
        advance(self.b,self.s,50000,0)
        self.s.update(rsi=70)
        self.assertEqual(advance(self.b,self.s,49900,300),"CLOSE_RSI")
        self.assertLess(self.b["cash"],300)
    def test_stop(self):
        advance(self.b,self.s,50000,0)
        self.assertEqual(advance(self.b,self.s,51000,60),"CLOSE_SL")
        self.assertEqual(advance(self.b,self.s,51000,61),"COOLDOWN")
    def test_cross(self):
        self.s.update(ema=(1,2,3),rsi=50)
        self.assertEqual(trigger(self.s,[1]*200),"EMA_CROSS")
