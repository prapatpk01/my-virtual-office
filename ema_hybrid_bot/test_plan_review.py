import ast,logging,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from live_entry_fills import apply_late_history

class PlanReview(unittest.TestCase):
    def setUp(self):
        tree=ast.parse(Path(__file__).with_name('live_runtime.py').read_text())
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='review_entry_plan')
        env=dict(LOG=logging.getLogger(),apply_late_history=apply_late_history,live_xau=NS(xp=NS(RR=1.35)))
        exec(compile(ast.Module([method],type_ignores=[]),'review','exec'),env)
        self.bot=Mock()
        self.p=dict(side='long',qty='1',initial_qty='1',entry='100',entry_quote='100',
            sl='99',entry_bid='99.99',entry_ask='100.01',tp1=101.22,tp2=102,tp2_r=2,
            fixed_targets=True,opened_at=1000,entry_fill_metadata=dict(
            entry_source='BITGET_FILL_HISTORY',fill_vwap='100.01',fill_qty='1'))
        self.review=lambda age:env['review_entry_plan'](self.bot,'SOL',self.p,1000+age)
    def test_delay(self):
        self.review(299)
        self.assertEqual(self.p['tp2'],102)
        self.review(300)
        self.assertAlmostEqual(self.p['tp2'],102.03)
        self.assertEqual(self.p['sl'],'99')
        self.review(600)
        self.bot.t.ledger.save.assert_called_once()
    def test_retry(self):
        self.p['sl_unverified']=True
        self.review(300)
        self.p['sl_unverified']=False
        self.review(599)
        self.assertEqual(self.p['tp2'],102)
        self.review(600)
        self.assertAlmostEqual(self.p['tp2'],102.03)
    def test_preserve(self):
        for flag in ('trimmed','needs_lock','sl_unverified'):
            self.setUp()
            self.p[flag]=True
            self.review(600)
            self.assertEqual(self.p['tp2'],102)
    def test_bad_history(self):
        self.p['entry_fill_metadata']['fill_qty']='2'
        self.review(300)
        self.assertEqual(self.p['tp2'],102)
        self.assertTrue(self.p['history_review_required'])
