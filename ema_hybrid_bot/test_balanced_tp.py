import unittest
from decimal import Decimal
from live_entry_fills import apply_late_history
from adaptive_v22 import execution_quality
from primary_runtime import plan

class BalancedTP(unittest.TestCase):
    def test_both_directions_and_late_vwap(self):
        for side,d in [('long',1),('short',-1)]:
            sl,t1,t2=plan(100,1,side,2.)
            self.assertEqual((sl,t1,t2),(100-d,100+d*1.22,100+d*2))
            rr,status=execution_quality(dict(bid=100,ask=100),100,sl,side,0,.6,2.)
            self.assertAlmostEqual(rr,(1.532-.02)/1.02)
            for profile,r in [({},1.68),({'tp2_r':2},2)]:
                p=dict(**profile,side=side,qty='1',initial_qty='1',entry='100',entry_quote='100',
                    sl=str(sl),entry_bid='99.99',entry_ask='100.01',
                    entry_fill_metadata=dict(entry_source='BITGET_FILL_HISTORY',fill_vwap='100.01',fill_qty='1'))
                self.assertTrue(apply_late_history(p,1.35))
                self.assertAlmostEqual(p['tp2'],100.01+(100.01-sl)*r)
                self.assertAlmostEqual(p['tp1'],100.01+(100.01-sl)*1.22)
                self.assertEqual(p['sl'],str(sl))
                self.assertFalse(apply_late_history(p,1.35))

    def test_trim_and_runner(self):
        import ast,asyncio,time
        from pathlib import Path
        from types import SimpleNamespace as NS
        from unittest.mock import AsyncMock,Mock
        tree=ast.parse(Path(__file__).with_name('live_runtime.py').read_text())
        method=next(n for n in ast.walk(tree) if isinstance(n,ast.AsyncFunctionDef) and n.name=='manage')
        env=dict(time=time,Decimal=Decimal,positive=Decimal,pr=NS(quote=lambda t:t),new_client_oid=lambda:'test',
                 apply_late_history=apply_late_history,live_xau=NS(ENGINE='XAU',xp=NS(RR=1.35)))
        exec(compile(ast.Module([method],type_ignores=[]),'manage','exec'),env)
        for side,d in [('long',1),('short',-1)]:
            for profile,trim in [({'tp1_share':'0.60'},Decimal('.6')),({},Decimal('.7'))]:
                p=dict(**profile,strategy_version='FIVE_V1',market='XAUUSDT',side=side,qty='1',trimmed=False,exit_orders=[],
                       tp1=100+d*1.22,tp2=100+d*(2 if profile else 1.68))
                t=Mock(snapshot=AsyncMock())
                t.ex.fetch_ticker=AsyncMock(side_effect=[(x,x,x) for x in (p['tp1'],p['tp2'])])
                t.order=AsyncMock(side_effect=[(trim,101,'a'),(1-trim,102,'b')])
                t.confirmed_fill_metadata.return_value={}
                bot=Mock(t=t,data=dict(positions={'XAU':p},states={},closed=[]),finish_lock=AsyncMock())
                bot.amount.side_effect=lambda s,x:x
                bot.positions.side_effect=[{('XAUUSDT',side):{'total':1-trim}},{}]
                asyncio.run(env['manage'](bot,'XAU',p,{}))
                bot.finish_lock.assert_awaited_once()
                p['needs_lock']=False
                asyncio.run(env['manage'](bot,'XAU',p,{}))
                self.assertEqual([c.args[3] for c in t.order.await_args_list],[trim,1-trim])
                self.assertFalse(bot.data['positions'])
