import ast
import asyncio
import unittest
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock,Mock
import live_single_tp as s
from live_entry_fills import apply_late_history
from trade_journal import close_evidence

class StructuralSingle(unittest.TestCase):
    def test_structure_buffer_and_cost(self):
        for side,d in [('long',1),('short',-1)]:
            stop,meta=s.make_stop(100,side,100-d*1.8,1,engine='FIB',tf='15M')
            self.assertAlmostEqual(stop,100-d*2)
            q=(100,99.99,100.01)
            self.assertEqual(meta['buffer_atr'],.2)
            for preferred in (1.25,1.35):
                meta.update(preferred_r=preferred,room=None)
                r,rr,why=s.choose_target(q,100,stop,side,meta)
                self.assertEqual((r,why),(preferred,'PASS'))
                self.assertGreaterEqual(rr,1.05)
                self.assertAlmostEqual(s.fill_target(100,stop,side,r),100+d*2*r)
            meta.update(preferred_r=1.35,room=100+d*2.55)
            self.assertEqual(s.choose_target(q,100,stop,side,meta)[0],1.25)
            meta['room']=100+d*2
            self.assertEqual(s.choose_target(q,100,stop,side,meta)[2],'TP_ROOM')
            self.assertFalse(s.validate_stop(100,100+d,side,meta))
            with self.assertRaises(ValueError):s.make_stop(100,side,100+d,1,engine='SMC',tf='5M')
    def test_lower_target_only_if_net_rr_fits(self):
        q=(100,99.99,100.01)
        for side,d in [('long',1),('short',-1)]:
            stop,meta=s.make_stop(100,side,100-d*.8,1,engine='FIB',tf='15M')
            meta.update(preferred_r=1.15,room=None)
            self.assertEqual(s.choose_target(q,100,stop,side,meta)[0],1.25)
            meta['room']=100+d*1.20
            self.assertIsNone(s.choose_target(q,100,stop,side,meta)[0])
            self.assertEqual(s.quality(q,100,100-d*.4,side,1.35)[1],'COST_R')
            stop,meta=s.make_stop(100,side,100-d*3,1,engine='SMC',tf='5M')
            meta.update(preferred_r=1.15,room=None)
            self.assertEqual(s.choose_target(q,100,stop,side,meta)[0],1.15)
    def test_late_fill_keeps_selected_r_and_stop(self):
        for side,d in [('long',1),('short',-1)]:
            p=dict(single_tp=True,tp_profile='ADAPTIVE_SINGLE_1.15_1.35',tp2_r=1.25,side=side,
                   qty='1',initial_qty='1',entry='100',entry_quote='100',sl=str(100-d*2),
                   entry_bid='99.99',entry_ask='100.01',
                   entry_fill_metadata=dict(entry_source='BITGET_FILL_HISTORY',fill_vwap='100.01',fill_qty='1'))
            self.assertTrue(apply_late_history(p,1.35))
            self.assertEqual(p['tp1'],0)
            self.assertAlmostEqual(p['tp2'],100.01+(100.01-(100-d*2))*1.25)
            self.assertEqual(close_evidence('TP_SINGLE',p,(100,100,100),1)['target'],p['tp2'])
    def test_single_manager_full_close_and_recheck(self):
        tree=ast.parse(Path(__file__).with_name('live_runtime.py').read_text())
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.AsyncFunctionDef) and n.name=='manage')
        env=dict(time=time,Decimal=Decimal,positive=Decimal,pr=NS(quote=lambda x:x),new_client_oid=lambda:'oid')
        exec(compile(ast.Module([method],type_ignores=[]),'single','exec'),env)
        for side,d in [('long',1),('short',-1)]:
            for reclaims in (False,True):
                p=dict(strategy_version='FIVE_V1',market='SOLUSDT',side=side,
                       fixed_targets=True,qty='5.9',single_tp=True,trimmed=False,exit_orders=[],
                       entry='100',sl=str(100-d*2),tp1=0,tp2=100+d*2.5)
                target=p['tp2'];second=100 if reclaims else target+d*.01
                t=Mock(snapshot=AsyncMock(),order=AsyncMock(return_value=(Decimal('5.9'),target,'oid')))
                t.ex.fetch_ticker=AsyncMock(side_effect=[(target,target,target),(second,second,second)])
                t.confirmed_fill_metadata.return_value={}
                bot=Mock(t=t,data=dict(positions={'SOL':p},states={},closed=[]))
                bot.positions.return_value={}
                asyncio.run(env['manage'](bot,'SOL',p,{}))
                if reclaims:t.order.assert_not_awaited()
                else:
                    t.order.assert_awaited_once_with('SOLUSDT',side,'close',Decimal('5.9'),'oid',reason='TP_SINGLE')
                    self.assertEqual(bot.data['closed'][0]['reason'],'TP_SINGLE')
                    self.assertFalse(bot.data['positions'])
                    bot.finish_lock.assert_not_called()

class V53Limits(unittest.TestCase):
    def test_live_rr_and_atr_boundaries(self):
        self.assertEqual(s.LIVE_MIN_NET_RR,.95)
        for side,d in [('long',1),('short',-1)]:
            self.assertTrue(s.risk_ok(100,100-d*1.2,.5,side))
            self.assertFalse(s.risk_ok(100,100-d*1.26,.6,side))
            self.assertFalse(s.risk_ok(100,100-d*1.2,.45,side))
            self.assertFalse(s.risk_ok(100,100-d*.34,.5,side))
            q=(100,99.995,100.005)
            self.assertEqual(s.quality(q,100,100-d*.75,side,1.35)[1],'PASS')
            self.assertEqual(s.quality(q,100,100-d*.75,side,1.25)[1],'NET_RR_BLOCK')
