import sys,json,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.basket_grid_v33 import advance,trigger
from trading.grid_stats import stats

class Basket(unittest.TestCase):
    def setUp(self):
        self.b=dict(cash=300,legs={},closed=0,cooldown=0,v2=True)
        self.s=dict(hour="SHORT",prev_rsi=80,delta=-10,bar=1,atr=100,rsi=71,trigger="RSI4",ema=(2,1,3))
    def test_short(self):
        self.assertEqual(trigger(self.s,[1]*200),"RSI4")
        for i in range(5):
            self.s["bar"]=i+1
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
        self.assertEqual(advance(self.b,self.s,50800,301),"CLOSE_TP")
    def test_stop(self):
        advance(self.b,self.s,50000,0)
        self.assertEqual(advance(self.b,self.s,51000,60),"CLOSE_SL")
        self.assertEqual(advance(self.b,self.s,51000,61),"COOLDOWN")
    def test_cross(self):
        self.s.update(ema=(1,2,3),prev_rsi=50,rsi=50)
        self.assertEqual(trigger(self.s,[1]*200),"EMA_CROSS")

    def test_recycle_restart_and_accounting(self):
        for x in (50000,50200):
            self.s["bar"]+=1
            advance(self.b,self.s,x,1)
        self.assertEqual(advance(self.b,self.s,49550,2),"PARTIAL_TP")
        self.b=json.loads(json.dumps(self.b))
        self.assertEqual(self.b['basket']['fills'],[50000])
        self.assertEqual(self.b['closed'],0)
        self.s["bar"]+=1
        self.assertEqual(advance(self.b,self.s,50200,3),"ADD")
        self.s["bar"]+=1
        self.assertEqual(advance(self.b,self.s,50400,4),"ADD")
        self.assertEqual(advance(self.b,self.s,50150,5),"HOLD")
        self.assertEqual(advance(self.b,self.s,49850,6),"CLOSE_TP")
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
        self.s.update(hour="RANGE",prev_rsi=85,rsi=79.4,ema=(48600,48600,48500))
        self.s["trigger"]=trigger(self.s,[48677.7]*200)
        self.assertEqual(advance(self.b,self.s,48677.7,1),"OPEN_RANGE_RSI_SHORT")
        self.s["bar"]+=1
        self.assertEqual(advance(self.b,self.s,48873,2),"ADD")
        self.s["bar"]+=1
        self.assertEqual(advance(self.b,self.s,49068,3),"ADD")
        self.assertEqual(advance(self.b,self.s,48500,4),"CLOSE_TP")
        self.assertEqual(advance(self.b,self.s,48700,5),"WAIT_NEW_BAR")
        self.s.update(bar=300001,prev_rsi=18,rsi=25)
        self.s["trigger"]=trigger(self.s,[48700]*200)
        self.assertEqual(advance(self.b,self.s,48700,301),"OPEN_RANGE_RSI_LONG")
        self.assertEqual(self.b["basket"]["d"],1)
        self.s["hour"]="SHORT"
        self.assertEqual(advance(self.b,self.s,48505,302),"ADD_PAUSED")

    def test_band_both_and_guards(self):
        self.s.update(hour="RANGE",ema=(50000,50000,50000))
        for price,rsi,want in [(50120,59,"BAND_SHORT"),(49880,41,"BAND_LONG"),(50000,50,"WAIT_BAND_OR_RSI")]:
            self.s.update(rsi=rsi,prev_rsi=50)
            self.assertEqual(trigger(self.s,[price]*200),want)
        self.s.update(rsi=80,detail="VOLATILITY_GUARD")
        self.assertEqual(trigger(self.s,[50120]*200),"VOLATILITY_GUARD")
        self.s.update(hour="UNKNOWN")
        self.assertEqual(trigger(self.s,[50120]*200),"WAIT_H1")

    def test_trail_restart(self):
        advance(self.b,self.s,50000,0)
        self.s["ema"]=(1,2,3)
        self.s["rsi"]=35
        self.assertEqual(advance(self.b,self.s,49200,1),"HOLD")
        self.assertEqual(self.b["basket"]["target"],.8)
        self.b=json.loads(json.dumps(self.b))
        self.assertEqual(advance(self.b,self.s,49400,2),"CLOSE_TP")
        self.assertGreater(self.b["cash"],300)

    def test_confirm_each_add(self):
        advance(self.b,self.s,50000,0)
        self.assertEqual(advance(self.b,self.s,50200,1),"ADD_PAUSED")
        self.s.update(bar=2,breakout=1)
        self.assertEqual(advance(self.b,self.s,50200,2),"ADD_PAUSED")
        self.s.update(breakout=0,delta=10,prior_delta=40)
        self.assertEqual(advance(self.b,self.s,50200,3),"ADD")
        self.s.update(bar=3,delta=-10,trigger="WAIT_REVERSAL")
        self.assertEqual(advance(self.b,self.s,50400,4),"WAIT_CONFIRM")

    def test_rsi_turn(self):
        self.s.update(prev_rsi=65)
        self.assertEqual(trigger(self.s,[1]*200),"WAIT_RSI_OR_EMA")
