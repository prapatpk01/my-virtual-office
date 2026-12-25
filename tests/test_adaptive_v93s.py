import os,tempfile,time,unittest
from unittest.mock import patch
from trading.adaptive_hybrid_v93s import HybridV93SBot,BUILD,rule_for,budgets,smc_preflight
from trading.adaptive_simple_v93_bot import SimpleV93Bot
from test_adaptive_v92 import fixture
from test_adaptive_simple_v93 import diag,KW
class TestV93S(unittest.TestCase):
    def test_routes_gates_and_budgets(self):
        for x in ('BTC','XAU','SOL','CL','ETH'):
            b=HybridV93SBot(x+'/USDT:USDT')
            self.assertEqual(b.simple_route,x=='BTC')
            self.assertIsNone(b.on_bar(fixture(),price=100))
        i=fixture();i['quality_long']['score']=94
        self.assertEqual(smc_preflight('SOL/USDT:USDT',i,100)[1],'QUALITY_GATE')
        i['quality_long']['score']=95
        self.assertEqual(smc_preflight('SOL/USDT:USDT',i,100)[1],'PASS')
        self.assertEqual(smc_preflight('CL/USDT:USDT',fixture(sl=99.2),100)[1],'COST_R_GATE')
        self.assertEqual(smc_preflight('CL/USDT:USDT',fixture(sl=99),100)[1],'PASS')
        self.assertEqual(budgets('SOL/USDT:USDT',1000,1000,0,5,20),(2.5,10.))
        self.assertEqual(budgets('BTC/USDT:USDT',1000,1000,0,5,20),(5.,20.))
    def test_new_smc_restart_partial_close_and_cohort(self):
        with tempfile.TemporaryDirectory() as d:
            sym='SOL/USDT:USDT';path=d+'/state.json'
            b=HybridV93SBot(sym,state_file=path)
            self.assertIsNone(b.smc_bar(fixture(),100,1000,False,1000,1000,0,5,20))
            self.assertIsNone(b.smc_bar(fixture(),100,1000,True,1000,1000,0,5,20))
            e=b.smc_bar(fixture(),100,1300,True,1000,1000,0,5,20)
            self.assertEqual(e['event'],'OPEN');self.assertEqual(e['entry_build'],BUILD)
            self.assertLessEqual(b.position.size*100,200.000001);self.assertLessEqual(b.position.initial_risk_usdt,2.500001)
            self.assertAlmostEqual(b.position.tp1,101.62);self.assertAlmostEqual(b.position.tp2,102.52)
            b=HybridV93SBot(sym,state_file=path)
            self.assertEqual(b.position.entry_build,BUILD);self.assertEqual(b.smc_last,1300)
            with patch('trading.adaptive_hybrid_v93s.time.time',return_value=b.position.opened_at+28800):
                b.accrue_funding(100,b.position.opened_at+28800)
                self.assertLess(b.position.funding_total,0)
                expected=b.position.funding_total
                e=b.check_price(b.position.tp1);self.assertEqual(e['entry_build'],BUILD)
                close=b.check_price(b.position.tp2)
                self.assertEqual(close['entry_build'],BUILD)
                self.assertAlmostEqual(e['funding_usdt']+close['funding_usdt'],expected)
            self.assertFalse(b.position_open);self.assertFalse(b.simple_route)
    def test_migration_non_btc_simple_managed_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            sym='SOL/USDT:USDT';path=d+'/state.json'
            old=SimpleV93Bot(sym,state_file=path)
            old.simple_bar((600,100,100.1,99.9,100,1),diag(sym),**KW)
            old.simple_bar((900,100,100.1,99.9,100,1),**KW)
            old_tp,old_sl=old.position.tp,old.position.sl
            b=HybridV93SBot(sym,state_file=path)
            self.assertTrue(b.simple_route);self.assertEqual((b.position.tp,b.position.sl),(old_tp,old_sl))
            self.assertEqual(b.position.entry_build,"")
            e=b.simple_bar((1200,100,103,99.9,102,1),diag(sym,1500),**dict(KW,allowed=False))
            self.assertEqual(e[0]['entry_build'],'');self.assertFalse(b.position_open);self.assertFalse(b.simple_route);self.assertIsNone(b.simple_pending)
    def test_btc_simple_cohort_and_no_smc(self):
        b=HybridV93SBot("BTC/USDT:USDT")
        self.assertIsNone(b.smc_bar(fixture(),100,1000,True,1000,1000,0,5,20))
        b.simple_bar((600,100,100.1,99.9,100,1),diag(b.symbol),**KW)
        es=b.simple_bar((900,100,103,99.9,102,1),**KW)
        self.assertEqual([e['entry_build'] for e in es],[BUILD,BUILD])
        with self.assertRaises(RuntimeError):HybridV93SBot(b.symbol,paper=False)
if __name__=='__main__':unittest.main()
