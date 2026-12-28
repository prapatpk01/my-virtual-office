import sys,unittest
from pathlib import Path
from decimal import Decimal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
import live_risk as r
class Risk(unittest.TestCase):
    def test_target_both_sides_and_notional(self):
        for side,sl,bid,ask,entry in [('long','97','99.99','100','100'),('short','103','100','100.01','100')]:
            q=r.desired_qty(entry,sl,side,bid,ask)
            self.assertLessEqual(r.estimate(q,entry,sl,side,bid,ask),r.TARGET)
            self.assertLessEqual(q*Decimal(entry),r.MAX_NOTIONAL)
        q=r.desired_qty('100','99.99','long','99.999','100')
        self.assertEqual(q,Decimal('4'))
    def test_hard_cap_and_margin_requote(self):
        self.assertTrue(r.entry_ok('1','100','97','long','99.99','100','25'))
        self.assertFalse(r.entry_ok('1','103','97','long','102.99','103','25'))
        self.assertFalse(r.entry_ok('1','100','97','long','99.99','100','1'))
        self.assertFalse(r.entry_ok('5','100','99','long','99.99','100','100'))
        self.assertFalse(r.entry_ok('1','100','101','long','99.99','100','25'))
    def test_fees_spread_included(self):
        self.assertGreater(r.estimate('1','100','97','long','99.9','100'),Decimal('3.2'))
if __name__=='__main__':unittest.main()
