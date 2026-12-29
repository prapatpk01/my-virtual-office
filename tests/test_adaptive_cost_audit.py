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
    def test_old_v84_gate_unchanged(self):
        i={'long_signal':True,'sl':99.2}
        self.assertIsNone(side84(i,100))
        self.assertEqual(side84(i,100,limit=.20),'LONG')
    def test_other_failures_and_invalid_input(self):
        self.assertEqual(compare('V9.3H-SK','CL',plan(.18),'QUALITY_GATE')['proposed'],'QUALITY_GATE')
        self.assertIsNone(compare('V8.4','SOL',dict(plan(.18),sl=100),'PASS'))
        self.assertIsNone(compare('V8.4','SOL',plan(.18),'PASS',fee=float('nan')))
    def test_flat_live_only(self):
        sym='CL/USDT:USDT'; s=Shadow(); rows=[None]*200
        with patch('trading.adaptive_council_shadow.valid_window',return_value=True), patch('trading.adaptive_council_shadow.i84.compute',return_value={}), patch('trading.adaptive_council_shadow.i92.compute',return_value=fixture(sl=99.3)):
            for active in (False,True,False):
                ops=s.opinions(sym,rows,rows,rows,rows,[],300,100,live_entry=active)
                self.assertEqual([x.candidate for x in ops],[active,active,False])
                self.assertEqual(len(s.plans[sym]),2 if active else 0)
    def test_execution_gate_mock(self):
        from test_adaptive_council_live import CouncilLiveTest
        from test_adaptive_council_bot import plan as fixture_plan, vote
        import time
        for cost,ok in ((.16,True),(.19,False),(.21,False)):
            case=CouncilLiveTest();case.setUp()
            try:
                b=case.make()
                p={**fixture_plan(),**plan(cost,1.22,1.68)}
                with patch.dict('os.environ',COUNCIL_LIVE_SIZING='adaptive',COUNCIL_LIVE_MAX_LOSS_USDT='3'):
                    result=b.council_open('V8.4',p,vote(),100,int(time.time()),50,50,0,5,20,True)
                self.assertEqual(bool(result),ok)
                self.assertEqual(bool(case.calls),ok)
            finally:case.tearDown()
