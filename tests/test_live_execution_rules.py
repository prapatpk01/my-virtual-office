import unittest
from trading.live_execution_rules import fixed_live_size, adaptive_live_size, live_size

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

class AdaptiveSize(unittest.TestCase):
    def test_target_cap_all_symbols(self):
        for price in (47900.,58.224,3590.,82.):
            q,why=adaptive_live_size(price,price*.005,50,50,20,20,3)
            self.assertEqual(why,"PASS")
            self.assertAlmostEqual(q*price,400)
    def test_wide_stop_reduces_size(self):
        q,why=adaptive_live_size(58.224,.95,50,50,20,20,3)
        self.assertEqual(why,"PASS")
        self.assertAlmostEqual(q*.95,3)
        self.assertLess(q*58.224,400)
    def test_available_margin_caps_size(self):
        q,why=adaptive_live_size(100,.5,10,50,20,20,3)
        self.assertEqual(why,"PASS")
        self.assertAlmostEqual(q*100/20,9.5)
    def test_modes_and_invalid(self):
        self.assertEqual(live_size(100,2,50,50,20,20,5,"fixed"),(0.,"FIXED_SIZE_RISK_CAP"))
        self.assertEqual(live_size(100,2,50,50,20,20,3,"invalid"),(0.,"INVALID_LIVE_SIZING_MODE"))
        self.assertEqual(adaptive_live_size(100,2,0,50,20,20,3),(0.,"INVALID_LIVE_SIZE"))
