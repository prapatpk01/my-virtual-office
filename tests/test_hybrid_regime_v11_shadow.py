import sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
from trading.strategies import hybrid_regime_v11 as h
from trading.strategies.hybrid_regime_observer import HybridPaperObserver,plan
def fake(t,o=100.,hi=102.,lo=98.,c=100.,vol=5.):
    return SimpleNamespace(timestamp=t,open=o,high=hi,low=lo,close=c,volume=vol)
class Tests(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.path=Path(self.d.name)/'state.json'
        self.obs=HybridPaperObserver(self.path,'BTC/USDT:USDT')
        self.t=1798416000000
        self.c=dict(side=1,sl=98.,signal=100.,atr=1.,mode='TREND',room=110.)
    def tearDown(self):self.d.cleanup()
    def test_no_live(self):
        self.obs.update([fake(self.t)],[],[],self.t+300000,paper=False)
        self.assertFalse(self.path.exists())
    def test_no_future_candles(self):
        df=h.closed_frame([fake(self.t),fake(self.t+300000)],5,self.t+300000)
        self.assertEqual(len(df),1)
    def test_geometry_and_cost(self):
        self.assertEqual(plan('BTCUSDT',self.c,100.)[1],'PASS')
        self.assertEqual(plan('BTCUSDT',self.c,101.)[1],'ENTRY_GEOMETRY')
        self.assertEqual(plan('BTCUSDT',dict(self.c,sl=99.9),100.)[1],'COST')
    def test_range_room(self):
        self.assertEqual(plan('BTCUSDT',dict(self.c,mode='RANGE',room=102.),100.)[1],'ROOM')
    def test_next_open_stop_priority_and_persistence(self):
        self.obs.state.update(last_m5=self.t,last_m15=self.t,pending=dict(ts=self.t,candidate=self.c))
        b=fake(self.t,o=100.,hi=110.,lo=95.)
        self.obs.update([b],[],[],self.t+300000,paper=True)
        self.assertEqual(self.obs.state['trades'][0]['reason'],'SL')
        self.assertIsNone(self.obs.state['position'])
        restored=HybridPaperObserver(self.path,'BTC/USDT:USDT')
        restored.update([b],[],[],self.t+300000,paper=True)
        self.assertEqual(len(restored.state['trades']),1)
    def test_data_gap_fails_closed(self):
        p,_=plan('BTCUSDT',self.c,100.);p['entry_ts']=self.t
        self.obs.state.update(last_m5=self.t,position=p)
        self.obs.update([fake(self.t+300000)],[],[],self.t+600000,paper=True)
        self.assertTrue(self.obs.state['gap']);self.assertEqual(len(self.obs.state['trades']),0)
if __name__=='__main__':unittest.main()
