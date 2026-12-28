import unittest
from trading.live_execution_rules import fixed_live_size

class FixedSize(unittest.TestCase):
    def test_all_symbols_target_same_notional(self):
        for price in (47900.,58.224,3590.,82.):
            qty,reason=fixed_live_size(price,price*.008,50,50,20,20,5)
            self.assertEqual(reason,"PASS")
            self.assertAlmostEqual(qty*price,400)
    def test_excess_risk_is_rejected_not_reduced(self):
        self.assertEqual(fixed_live_size(58.098,1.1,50,50,20,20,5),(0.,"FIXED_SIZE_RISK_CAP"))
    def test_not_enough_margin(self):
        self.assertEqual(fixed_live_size(100,.9,19,50,20,20,5),(0.,"INSUFFICIENT_MARGIN"))
