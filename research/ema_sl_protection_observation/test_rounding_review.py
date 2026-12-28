import unittest
from rounding_review import rounding_review as r
class R(unittest.TestCase):
 def test_recorded_exact(self):self.assertEqual(r('short','3630.11','3630.11','.01','3604.1'),'EXACT_PRICE_ONLY')
 def test_short_closer(self):self.assertEqual(r('short','3630.11','3630.10','.01','3604.1'),'ONE_TICK_NONINCREASING_RISK_REVIEW')
 def test_short_farther(self):self.assertEqual(r('short','3630.11','3630.12','.01','3604.1'),'INCREASES_RISK')
 def test_long_closer(self):self.assertEqual(r('long','3600.00','3600.01','.01','3604.1'),'ONE_TICK_NONINCREASING_RISK_REVIEW')
 def test_long_farther(self):self.assertEqual(r('long','3600.00','3599.99','.01','3604.1'),'INCREASES_RISK')
 def test_two_ticks(self):self.assertEqual(r('short','3630.11','3630.09','.01','3604.1'),'OUTSIDE_ONE_TICK')
 def test_off_grid(self):self.assertEqual(r('short','3630.11','3630.105','.01','3604.1'),'OFF_TICK')
 def test_invalid(self):self.assertEqual(r('short','3630.11',None,'.01','3604.1'),'INVALID')
if __name__=='__main__':unittest.main()
