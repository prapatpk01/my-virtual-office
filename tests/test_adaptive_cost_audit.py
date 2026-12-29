import unittest
from unittest.mock import patch
from trading.adaptive_cost_audit import compare
from trading.adaptive_council_shadow import Shadow, side84
from trading.adaptive_hybrid_v93s import smc_preflight, RULES
from trading.adaptive_hybrid_sk import RULES as H_RULES
from test_adaptive_v92 import fixture

def plan(cost, tp1=1.35, tp2=2.10, side='LONG'):
    price=100.; risk=.14/cost; sg=1 if side=='LONG' else -1
    return dict(side=side,entry=price,sl=price-sg*risk,tp1=price+sg*tp1*risk,tp2=price+sg*tp2*risk)

class TestCostAudit(unittest.TestCase):
    def test_sk_relaxation(self):
        for sym in ('SOL','XAU'):
            for side in ('LONG','SHORT'):
                v=compare('V9.3H-SK',sym,plan(.24,1.5,2.5,side),'COST_R_GATE')
                self.assertEqual((v['current'],v['proposed'],v['band']),('COST_R_GATE','PASS','ACCEPTABLE'))
                self.assertGreater(v['net_rr'],1.10)
                self.assertEqual(compare('V9.3H-SK',sym,plan(.26,1.5,2.5,side),'COST_R_GATE')['proposed'],'COST_R_GATE')
    def test_v84_rr_still_required(self):
        self.assertEqual(compare('V8.4','SOL',plan(.16,1.22,1.68),'COST_R_GATE')['proposed'],'PASS')
        self.assertEqual(compare('V8.4','SOL',plan(.19,1.22,1.68),'COST_R_GATE')['proposed'],'NET_RR')
        self.assertEqual(compare('V8.4','SOL',plan(.21,1.22,1.68),'COST_R_GATE')['proposed'],'COST_R_GATE')
    def test_cl_shadow_preserves_candidate_and_original_rules(self):
        sym='CL/USDT:USDT'; s=Shadow();s.cost_audits[sym]={}
        i=fixture(sl=99.3)
        self.assertEqual(smc_preflight(sym,i,100)[1],'COST_R_GATE')
        with self.assertLogs('trading.adaptive_council_shadow',level='INFO') as logs:
            s._audit_smc(sym,300,'V9.3S',i,100,RULES,'COST_R_GATE',.0006,.0001)
            s._audit_smc(sym,300,'V9.3S',i,100,RULES,'COST_R_GATE',.0006,.0001)
        self.assertEqual(len(logs.output),1)
        self.assertEqual(s.cost_audits[sym]['V9.3S']['proposed'],'PASS')
        self.assertEqual(s.plans,{})
        self.assertEqual(RULES['CL']['cost_r'],.15)
        self.assertEqual(H_RULES['CL']['cost_r'],.18)
    def test_old_v84_gate_unchanged(self):
        i={'long_signal':True,'sl':99.2}
        self.assertIsNone(side84(i,100))
        self.assertEqual(side84(i,100,cost_limit=None),'LONG')
    def test_other_failures_and_invalid_input(self):
        self.assertEqual(compare('V9.3H-SK','CL',plan(.18),'QUALITY_GATE')['proposed'],'QUALITY_GATE')
        self.assertIsNone(compare('V8.4','SOL',dict(plan(.18),sl=100),'PASS'))
        self.assertIsNone(compare('V8.4','SOL',plan(.18),'PASS',fee=float('nan')))
    def test_diagnostic_failure_does_not_raise(self):
        s=Shadow();s.cost_audits['CL/USDT:USDT']={}
        with patch('trading.adaptive_council_shadow.cost_audit.compare',side_effect=RuntimeError('test')), self.assertLogs('trading.adaptive_council_shadow',level='ERROR'):
            s._audit_cost('CL/USDT:USDT',300,'V9.3S',plan(.18),'PASS',.0006,.0001)
        self.assertEqual(s.plans,{})

    def test_council_opinions_never_promote_shadow_pass(self):
        sym='CL/USDT:USDT'; s=Shadow(); rows=[None]*200
        with patch('trading.adaptive_council_shadow.valid_window',return_value=True), \
             patch('trading.adaptive_council_shadow.i84.compute',return_value={}), \
             patch('trading.adaptive_council_shadow.i92.compute',return_value=fixture(sl=99.3)):
            opinions=s.opinions(sym,rows,rows,rows,rows,[],300,100)
        self.assertFalse(any(o.candidate for o in opinions))
        self.assertEqual(s.plans[sym],{})
        self.assertEqual(s.cost_audits[sym]['V9.3S']['proposed'],'PASS')
        self.assertEqual(s.cost_audits[sym]['V9.3H-SK']['proposed'],'PASS')
