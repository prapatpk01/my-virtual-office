import unittest
from ema_hybrid_bot.dual_engine import Vote,arbitrate
N='EMA_V31B';T='TH_V22'
class TestDual(unittest.TestCase):
 def test_solo_neutral(self):
  a=arbitrate([Vote(N,1,1,True),Vote(T,0,0,False)])
  self.assertEqual((a.action,a.selected,a.side),('ENTER',N,1))
 def test_strong_opposition(self):
  v=[Vote(N,1,1,True),Vote(T,0,-1,True)]
  self.assertEqual(arbitrate(v).reason,'OPPOSING_STRONG_CONTEXT')
  self.assertEqual(arbitrate(v,policy='OR').action,'ENTER')
 def test_candidate_conflict(self):
  v=[Vote(N,1),Vote(T,-1)]
  for p in ('OR','VETO_CONTEXT','CONSENSUS'):self.assertEqual(arbitrate(v,policy=p).reason,'OPPOSING_CANDIDATES')
 def test_agreement_once_preference(self):
  v=[Vote(N,1,1),Vote(T,1,1)]
  self.assertEqual(arbitrate(v).selected,T)
  self.assertEqual(arbitrate(v,prefer=N).selected,N)
  self.assertEqual(arbitrate(v).agreeing,(N,T))
 def test_disabled_xau(self):
  v=[Vote(N,-1),Vote(T,0,0,ready=False,enabled=False)]
  for p in ('VETO_CONTEXT','CONSENSUS'):self.assertEqual(arbitrate(v,policy=p).selected,N)
 def test_consensus(self):
  self.assertEqual(arbitrate([Vote(N,1),Vote(T)],policy='CONSENSUS').reason,'NEED_BOTH_CANDIDATES')
 def test_position_pending_slots_and_stale(self):
  v=[Vote(N,1),Vote(T)]
  self.assertEqual(arbitrate(v,position_open=True).action,'HOLD')
  self.assertEqual(arbitrate(v,pending=True).reason,'PENDING')
  self.assertEqual(arbitrate(v,slots_available=False).reason,'MAX_POSITIONS')
  self.assertEqual(arbitrate([Vote(N,1),Vote(T,ready=False)]).reason,'ENGINE_DATA_STALE')
 def test_first_valid_ignores_opposing_bias(self):
  v=[Vote(N,1,1,True),Vote(T,0,-1,True)]
  a=arbitrate(v,policy='FIRST_VALID')
  self.assertEqual((a.action,a.selected,a.side,a.reason),('ENTER',N,1,'FIRST_VALID'))
 def test_first_valid_priority_opposite_and_same(self):
  for side in (-1,1):
   a=arbitrate([Vote(N,1),Vote(T,side)],policy='FIRST_VALID')
   self.assertEqual((a.selected,a.side,a.reason),(T,side,'SIMULTANEOUS_PRIORITY'))
 def test_first_valid_own_freshness_and_shared_limits(self):
  v=[Vote(N,1,ready=True),Vote(T,-1,ready=False)]
  self.assertEqual(arbitrate(v,policy='FIRST_VALID').selected,N)
  self.assertEqual(arbitrate(v,policy='FIRST_VALID',position_open=True).action,'HOLD')
  self.assertEqual(arbitrate(v,policy='FIRST_VALID',slots_available=False).reason,'MAX_POSITIONS')
  self.assertEqual(arbitrate([Vote(N,ready=True),Vote(T,-1,ready=False)],policy='FIRST_VALID').reason,'ENGINE_DATA_STALE')
 def test_reject_bad_inputs(self):
  with self.assertRaises(ValueError):arbitrate([Vote(N),Vote(N)])
  with self.assertRaises(ValueError):Vote(T,2)
if __name__=='__main__':unittest.main()
