import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from live_entry_fills import small_drift,apply_late_history

class Drift(unittest.TestCase):
    def setUp(self):
        self.p=dict(entry='100',entry_quote='100',entry_bid='99.99',entry_ask='100',qty='1',initial_qty='1',
            side='long',sl='99',entry_fill_metadata=dict(entry_source='BITGET_FILL_HISTORY',fill_qty='1',fill_vwap='100.04'))
    def test_limits(self):
        self.assertTrue(small_drift(100,100.05,99))
        self.assertFalse(small_drift(100,100.051,99))
        self.assertFalse(small_drift(100,100.04,99.9))
        self.assertFalse(small_drift(100,100.02,100.01))
    def test_long(self):
        self.assertTrue(apply_late_history(self.p,1.35))
        self.assertEqual(self.p['sl'],'99')
        self.assertAlmostEqual(self.p['tp1'],100.04+1.22*1.04)
        self.assertFalse(apply_late_history(self.p,1.35))
    def test_short_single(self):
        self.p.update(side='short',sl='101',trimmed=True,single_tp=True)
        self.assertTrue(apply_late_history(self.p,1.35))
        self.assertAlmostEqual(self.p['tp2'],100.04-1.35*.96)
    def test_mismatch(self):
        self.p['entry_fill_metadata']['fill_qty']='2'
        self.assertTrue(apply_late_history(self.p,1.35))
        self.assertTrue(self.p['history_review_required'])
        self.assertEqual(self.p['entry'],'100')
    def test_after_trim(self):
        self.p['trimmed']=True
        self.assertFalse(apply_late_history(self.p,1.35))
    def test_risk_cap(self):
        self.p.update(sl='94')
        self.assertTrue(apply_late_history(self.p,1.35))
        self.assertTrue(self.p['history_review_required'])
