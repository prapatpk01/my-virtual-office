import os,sys,unittest
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'ema_hybrid_bot'),str(root/'hma_bot')]
import pandas as pd
from dual_candidate import evaluate_pair
from trend_hunter_v22.core import Candle
class AdapterTests(unittest.TestCase):
 def setUp(self):
  self.t=1800000000
  self.m=pd.DataFrame({'open':[100]*60,'high':[101]*60,'low':[99]*60,'close':[100]*60},index=pd.date_range(end=pd.Timestamp(self.t-900,unit='s',tz='UTC'),periods=60,freq='15min'))
  self.h=pd.DataFrame({'open':[100]*60,'high':[101]*60,'low':[99]*60,'close':[100]*60},index=pd.date_range(end=pd.Timestamp(self.t-3600,unit='s',tz='UTC'),periods=60,freq='h'))
 def test_xau_abstains(self):
  with patch('dual_candidate.evaluate_native_candidate',return_value=(None,{'arbitration':'WAIT','direction':'LONG','adx':23,'chop':50,'pdi':25,'mdi':10})):
   x=evaluate_pair(object(),'XAU',self.h,self.m,[],[],as_of=self.t,price=100,bid=99.99,ask=100.01)
   self.assertEqual(x.decision.reason,'NO_CANDIDATE')
   self.assertFalse(x.votes[1].enabled)
 def test_stale_fail_closed(self):
  x=evaluate_pair(object(),'XAU',self.h,self.m.iloc[:-1],[],[],as_of=self.t,price=100,bid=99.99,ask=100.01)
  self.assertEqual(x.decision.reason,'ENGINE_DATA_STALE')
 def test_cl_does_not_enter_old_m30(self):
  t=self.t+900
  m=pd.DataFrame({'close':[100]*60},index=pd.date_range(end=pd.Timestamp(t-900,unit='s',tz='UTC'),periods=60,freq='15min'))
  b=[Candle(self.t-(170-i)*1800,100+i*.1,100.2+i*.1,99.9+i*.1,100.1+i*.1) for i in range(171)]
  h=[Candle(self.t-(170-i)*7200,100+i*.1,100.2+i*.1,99.9+i*.1,100.1+i*.1) for i in range(171)]
  with patch('dual_candidate.evaluate_native_candidate',return_value=(None,{'arbitration':'WAIT','direction':'LONG'})),patch('dual_candidate.evaluate_trend_hunter') as hunter:
   x=evaluate_pair(object(),'CL',self.h,m,b,h,as_of=t,price=100,bid=99.99,ask=100.01)
   hunter.assert_not_called();self.assertEqual(x.hunter_status['reason'],'NO_NEW_M30_CLOSE')
if __name__=='__main__':unittest.main()
