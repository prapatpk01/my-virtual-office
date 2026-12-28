import unittest
from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
from research import load, context, signals, simulate, resample, START, MID, END
class TestResearch(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.base,_=load('data/BTCUSDT.json')
 def test_closed_bar_alignment(self):
  b=self.base.iloc[:12]
  h=resample(b,60)
  self.assertEqual(h.index[0],b.index[0]+pd.Timedelta(hours=1))
  self.assertEqual(h.close.iloc[0],b.close.iloc[-1])
 def test_context_prefix_causal(self):
  past=self.base.loc[self.base.index<MID]
  for v in ('baseline','flex'):
   full=context(self.base,'BTCUSDT',v).loc[:MID]
   partial=context(past,'BTCUSDT',v)
   assert_frame_equal(full,partial,check_dtype=False)
 def test_signal_prefix_causal(self):
  past=self.base.loc[self.base.index<MID]
  ctx_full=context(self.base,'BTCUSDT','flex')
  ctx_past=context(past,'BTCUSDT','flex')
  a,_=signals(self.base,'BTCUSDT',15,'score',ctx_full,'flex')
  b,_=signals(past,'BTCUSDT',15,'score',ctx_past,'flex')
  self.assertEqual({t:s for t,s in a.items() if t<=MID},b)
 def test_stop_before_tp_when_ambiguous(self):
  t=pd.Timestamp('2026-11-01T00:00Z')
  bars=pd.DataFrame({'open':[100.0,100.0],'high':[104,100],'low':[97,100],'close':[100,100],'volume':[10.,10.]},index=pd.date_range(t,periods=2,freq='5min'))
  sig={t:dict(side=1,sl=98,signal=100.,atr=2.,mode='TREND',tp2r=2.2,zoneid=1,room=120)}
  trades=simulate(bars,'BTCUSDT',sig,t,t+pd.Timedelta(minutes=10))
  self.assertEqual(len(trades),1);self.assertEqual(trades[0]['reason'],'SL');self.assertLess(trades[0]['net'],0)
 def test_no_entry_before_signal(self):
  t=pd.Timestamp('2026-11-01T00:00Z')
  bars=pd.DataFrame({'open':[100.,101.],'high':[100.,101.],'low':[100.,101.],'close':[100.,101.],'volume':[10.,10.]},index=pd.date_range(t,periods=2,freq='5min'))
  sig={t+pd.Timedelta(minutes=5):dict(side=1,sl=98,signal=101.,atr=3.,mode='TREND',tp2r=2.2,zoneid=1,room=120)}
  trades=simulate(bars,'BTCUSDT',sig,t,t+pd.Timedelta(minutes=10))
  self.assertEqual(trades[0]['entry_time'],(t+pd.Timedelta(minutes=5)).isoformat())
if __name__=='__main__':unittest.main()
