import tempfile, unittest, time, os
from unittest.mock import patch
from pathlib import Path
from trading.adaptive_cost_audit import compare,single_tp_plan
from trading.adaptive_council_live import CouncilLiveBot
from trading.adaptive_council_shadow import Shadow
from trading.adaptive_simple_v93_bot import STYLE as SIMPLE
from trading.adaptive_sk_quality import STYLE as SK
from test_adaptive_council_bot import vote,plan
from test_adaptive_v92 import fixture
from test_adaptive_cost_audit import plan as economics_plan

class SingleLiveTP(unittest.TestCase):
    def test_gross_and_cost_gates(self):
        for side in ('LONG','SHORT'):
            for cost, expected in ((.20,'PASS'),(.245,'PASS'),(.25,'NET_RR'),(.26,'COST_R_GATE')):
                p=single_tp_plan(economics_plan(cost,side=side))
                self.assertEqual(p['tp1'],p['tp2'])
                self.assertAlmostEqual(abs(p['tp']-p['entry'])/abs(p['entry']-p['sl']),1.12)
                self.assertEqual(compare('V9.3H-SK','SOL',p,'PASS')['proposed'],expected)
    def test_live_candidates_have_one_target(self):
        sym='CL/USDT:USDT'; s=Shadow(); rows=[None]*200
        with patch('trading.adaptive_council_shadow.valid_window',return_value=True), patch('trading.adaptive_council_shadow.i84.compute',return_value={}), patch('trading.adaptive_council_shadow.i92.compute',return_value=fixture(sl=99.3)):
            for active in (False,True):
                s.opinions(sym,rows,rows,rows,rows,[],300,100,live_entry=active)
                for p in s.plans[sym].values():
                    if active:self.assertTrue(p['single_tp']);self.assertAlmostEqual(p['tp1'],100+1.12*(100-p['sl']));self.assertEqual(p['tp1'],p['tp2'])
    def test_all_engines_long_short_full_close_and_restart(self):
        for symbol, origin, style in [('BTC','V9.3H-SK',SIMPLE),('BTC','V9.3S',SIMPLE),('SOL','V9.3H-SK',SK),('XAU','V9.3H-SK',SK),('CL','V9.3H-SK','SMC_MTF_V2'),('CL','V9.3S','SMC_MTF_V2'),('SOL','V9.3S','SMC_MTF_V2'),('XAU','V8.4','SMC_MTF_V2')]:
            for side in ('LONG','SHORT'):
                with self.subTest(symbol=symbol,origin=origin,side=side), tempfile.TemporaryDirectory() as root, patch.dict(os.environ,COUNCIL_LIVE_SIZING='adaptive',COUNCIL_LIVE_MAX_LOSS_USDT='3'):
                    calls=[]
                    def callback(kind,p):
                        calls.append((kind,dict(p)))
                        if kind.startswith('OPEN'):
                            return dict(_filled_coins=p['size'],_entry_avg_px=100.,_entry_fee=.01,_entry_fee_ccy='USDT',_confirmed_sl=p['sl'],_confirmed_tp=p['tp2'],_sl_algo_id='oid')
                        return dict(_exit_fill_sz=p['size'],_exit_avg_px=p['price'],_exit_fee=.01,_exit_fee_ccy='USDT',_remaining_protected=True)
                    def make():return CouncilLiveBot(symbol+'/USDT:USDT',20,20,False,str(Path(root)/'state.json'),callback,5)
                    b=make();p=plan(origin,side,style)
                    e=b.council_open(origin,p,vote(origin,side),100.,int(time.time()),50,50,0,5,20,True)
                    self.assertIsNotNone(e);self.assertTrue(e['single_tp'])
                    target=100+(1 if side=='LONG' else -1)*1.12
                    self.assertAlmostEqual(calls[0][1]['tp2'],target);self.assertEqual(calls[0][1]['tp1'],calls[0][1]['tp2'])
                    b=make();self.assertTrue(b.position.single_tp);qty=b.position.size
                    self.assertIsNone(b.check_price(100+(1 if side=='LONG' else -1)*1.11))
                    ev=b.check_price(target);self.assertEqual((ev['event'],ev['reason']),('CLOSE','TP'));self.assertAlmostEqual(ev['size'],qty)
                    self.assertIsNone(make().position)
                    self.assertEqual(len(calls),2);self.assertEqual(calls[-1][0],'CLOSE_'+side)
