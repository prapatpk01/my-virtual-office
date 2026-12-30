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
        self.assertEqual(advance(self.b,self.s,49900,300),"HOLD")
        self.assertEqual(self.b["cash"],300)
        self.assertEqual(advance(self.b,self.s,50600,301),"CLOSE_TP")
    def test_stop(self):
        advance(self.b,self.s,50000,0)
        self.assertEqual(advance(self.b,self.s,51000,60),"CLOSE_SL")
        self.assertEqual(advance(self.b,self.s,51000,61),"COOLDOWN")
    def test_cross(self):
        self.s.update(ema=(1,2,3),rsi=50)
        self.assertEqual(trigger(self.s,[1]*200),"EMA_CROSS")

    def test_recycle_restart_and_accounting(self):
        for x in (50000,50200):
            advance(self.b,self.s,x,1)
        self.assertEqual(advance(self.b,self.s,49700,2),"PARTIAL_TP")
        self.b=json.loads(json.dumps(self.b))
        self.assertEqual(self.b['basket']['fills'],[50000])
        self.assertEqual(self.b['closed'],0)
        self.assertEqual(advance(self.b,self.s,50200,3),"ADD")
        self.assertEqual(advance(self.b,self.s,50400,4),"ADD")
        self.assertEqual(advance(self.b,self.s,50150,5),"HOLD")
        self.assertEqual(advance(self.b,self.s,50100,6),"CLOSE_TP")
        self.assertAlmostEqual(self.b['cash']-300,self.b['history'][0]['net'])
        self.assertEqual(self.b['closed'],1)
        self.s['bar']=300001
        self.assertEqual(advance(self.b,self.s,50000,301),"OPEN_RSI4")

    def test_strict_boundary(self):
        advance(self.b,self.s,50000,0)
        tp=self.b['legs']['basket1']['tp']
        self.assertEqual(advance(self.b,self.s,tp,1),"HOLD")
        self.assertEqual(advance(self.b,self.s,tp-1,2),"CLOSE_TP")

    def test_range_replay_and_recycle(self):
        self.s.update(hour="RANGE",rsi=79.4,ema=(48600,48600,48500))
        self.s["trigger"]=trigger(self.s,[48677.7]*200)
        self.assertEqual(advance(self.b,self.s,48677.7,1),"OPEN_RANGE_RSI_SHORT")
        self.assertEqual(advance(self.b,self.s,48873,2),"ADD")
        self.assertEqual(advance(self.b,self.s,49068,3),"ADD")
        self.assertEqual(advance(self.b,self.s,48700,4),"CLOSE_TP")
        self.assertEqual(advance(self.b,self.s,48700,5),"WAIT_NEW_BAR")
        self.s.update(bar=300001,rsi=25)
        self.s["trigger"]=trigger(self.s,[48700]*200)
        self.assertEqual(advance(self.b,self.s,48700,301),"OPEN_RANGE_RSI_LONG")
        self.assertEqual(self.b["basket"]["d"],1)
        self.s["hour"]="SHORT"
        self.assertEqual(advance(self.b,self.s,48505,302),"ADD_PAUSED")

    def test_band_both_and_guards(self):
        self.s.update(hour="RANGE",ema=(50000,50000,50000))
        for price,rsi,want in [(50120,59,"BAND_SHORT"),(49880,41,"BAND_LONG"),(50000,50,"WAIT_BAND_OR_RSI")]:
            self.s.update(rsi=rsi)
            self.assertEqual(trigger(self.s,[price]*200),want)
        self.s.update(rsi=80,detail="VOLATILITY_GUARD")
        self.assertEqual(trigger(self.s,[50120]*200),"VOLATILITY_GUARD")
        self.s.update(hour="UNKNOWN")
        self.assertEqual(trigger(self.s,[50120]*200),"WAIT_H1")
