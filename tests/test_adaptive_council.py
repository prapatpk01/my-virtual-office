import unittest
from trading.adaptive_council import *
def opinions(sides,families=('SK','SMC_STRICT','SMC84'),cands=(True,False,False),fresh=(True,True,True)):
 return [Opinion(v,f,s,c,a) for v,f,s,c,a in zip(VERSIONS,families,sides,cands,fresh)]
class TestCouncil(unittest.TestCase):
 def test_entry(self):
  self.assertEqual(entry(opinions(('LONG','LONG','NEUTRAL'))).action,'PASS')
  self.assertEqual(entry(opinions(('LONG','LONG','SHORT'))).action,'VETO')
  self.assertEqual(entry(opinions(('LONG','NEUTRAL','NEUTRAL'))).action,'WATCH')
  self.assertEqual(entry(opinions(('LONG','LONG','NEUTRAL'),families=('BTC_SIMPLE','BTC_SIMPLE','SMC84'))).reason,'WAIT_INDEPENDENT_VOTE')
  self.assertEqual(entry(opinions(('LONG','LONG','NEUTRAL')),aegis_block=True).reason,'AEGIS_V2')
  self.assertEqual(entry(opinions(('LONG','LONG','NEUTRAL'),fresh=(True,False,True))).action,'WATCH')
  self.assertEqual(entry(opinions(('LONG','SHORT','NEUTRAL'),cands=(True,True,False))).reason,'OPPOSING_CANDIDATES')
 def test_weak_approval_not_a_hard_veto(self):
  a=opinions(('LONG','LONG','SHORT'))
  a[2]=Opinion('V8.4','SMC84','SHORT',False,True,False)
  self.assertEqual(entry(a).action,'PASS')
  a[2]=Opinion('V8.4','SMC84','SHORT',True,True,False)
  self.assertEqual(entry(a).action,'VETO')
 def test_nominal_votes_expose_duplicate(self):
  a=opinions(('LONG','LONG','NEUTRAL'),families=('SIMPLE','SIMPLE','SMC84'))
  d=entry(a,require_independent=False)
  self.assertEqual((d.action,d.support,d.independent),('PASS',2,1))
  self.assertEqual(entry(a).action,'WATCH')
 def test_review(self):
  s=ReviewState('test');v=opinions(('SHORT','SHORT','LONG'))
  self.assertEqual(review(v,'LONG',s,300).action,'HOLD')
  self.assertEqual(review(v,'LONG',s,300).reason,'DUPLICATE_BAR')
  self.assertEqual(review(v,'LONG',s,600).action,'REDUCE')
  self.assertEqual(review(v,'LONG',s,900).reason,'PENDING_EXECUTION_CONFIRMATION')
  mark_filled(s,'REDUCE')
  self.assertEqual(review(v,'LONG',s,1200).action,'HOLD')
  self.assertEqual(review(v,'LONG',s,1500).action,'EXIT')
 def test_critical_and_unanimity(self):
  self.assertEqual(review(opinions(('SHORT','SHORT','LONG')),'LONG',ReviewState('p'),300,aegis_adverse_critical=True).action,'EXIT')
  self.assertEqual(review(opinions(('SHORT','SHORT','SHORT')),'LONG',ReviewState('p'),300).action,'EXIT')
  self.assertEqual(review(opinions(('SHORT','SHORT','LONG'),families=('SAME','SAME','OTHER')),'LONG',ReviewState('p'),300,aegis_adverse_critical=True).action,'HOLD')
 def test_rejection_and_gap(self):
  s=ReviewState('p');v=opinions(('SHORT','SHORT','LONG'))
  review(v,'LONG',s,300)
  self.assertEqual(review(v,'LONG',s,900).action,'HOLD')
  self.assertEqual(review(v,'LONG',s,1200).action,'REDUCE')
  mark_rejected(s,'REDUCE')
  self.assertEqual(review(v,'LONG',s,1500).action,'REDUCE')
if __name__=='__main__':unittest.main()
