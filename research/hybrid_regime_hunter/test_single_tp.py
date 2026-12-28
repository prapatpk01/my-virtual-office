import unittest,math
from single_tp import simulate_single,pd
T=pd.Timestamp('2026-11-01T00:00Z')
def frame(high,low):
 return pd.DataFrame({'open':[100.,100.],'high':[high,100.],'low':[low,100.],'close':[100.,100.],'volume':[10.,10.]},index=pd.date_range(T,periods=2,freq='5min'))
def sig(sl=98,room=110,mode='TREND'):
 return {T:dict(side=1,sl=sl,signal=100.,atr=2.,mode=mode,zoneid=1,room=room)}
class Tests(unittest.TestCase):
 def test_full_tp(self):
  rows,_=simulate_single(frame(104,99),'BTCUSDT',sig(),T,T+pd.Timedelta(minutes=10),1.35)
  self.assertEqual(len(rows),1);self.assertEqual(rows[0]['reason'],'TP_SINGLE');self.assertGreater(rows[0]['net'],0)
 def test_stop_first(self):
  rows,_=simulate_single(frame(104,97),'BTCUSDT',sig(),T,T+pd.Timedelta(minutes=10),1.35)
  self.assertEqual(rows[0]['reason'],'SL');self.assertLess(rows[0]['net'],0)
 def test_no_gate_still_pays_cost(self):
  s=sig(sl=99.8);bars=frame(102,99.99)
  gated,blocks=simulate_single(bars,'BTCUSDT',s,T,T+pd.Timedelta(minutes=10),1.35,.20)
  self.assertEqual(len(gated),0);self.assertGreater(blocks['COST'],0)
  off,_=simulate_single(bars,'BTCUSDT',s,T,T+pd.Timedelta(minutes=10),1.35,math.inf)
  self.assertEqual(len(off),1);self.assertLess(off[0]['R'],1.35)
 def test_range_room(self):
  rows,b=simulate_single(frame(104,99),'BTCUSDT',sig(room=102,mode='RANGE'),T,T+pd.Timedelta(minutes=10),1.5)
  self.assertEqual(len(rows),0);self.assertGreater(b['ROOM'],0)
if __name__=='__main__':unittest.main()
