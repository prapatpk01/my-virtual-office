import ast, unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,AsyncMock
import five_vote as fv

class ExitPolicy(unittest.IsolatedAsyncioTestCase):
    async def test_missing_stop_is_not_an_exit(self):
        tree=ast.parse(Path(__file__).with_name('live_runtime.py').read_text())
        methods=[n for n in ast.walk(tree) if getattr(n,'name','') in ('manage','check_protection')]
        pr=NS(quote=lambda t:t,frames=AsyncMock(),evaluate=Mock())
        poll=AsyncMock(return_value=(fv.Decision('EXIT','TEST'),dict(zip(fv.NAMES,[-1,-1,0,0,0])),{}))
        env=dict(time=NS(time=lambda:9001),Decimal=Decimal,positive=Decimal,pr=pr,
                 five_vote=NS(poll=poll,decide=fv.decide),new_client_oid=lambda:'oid')
        exec(compile(ast.Module(methods,type_ignores=[]),'policy','exec'),env)
        for side,d in [('long',1),('short',-1)]:
            p=dict(strategy_version='FIVE_V1',market='SOLUSDT',side=side,entry='100',qty='1',
                   fixed_targets=True,opened_at=9000,sl=str(100-d),tp1=100+1.22*d,tp2=100+2*d,
                   trimmed=False,exit_orders=[],emergency_exit=True)
            t=Mock(snapshot=AsyncMock(),order=AsyncMock(return_value=(Decimal(1),100-d,'id')))
            t.confirmed_fill_metadata.return_value={}
            bot=Mock(t=t,data=dict(positions={'SOL':p},states={},closed=[]))
            bot.positions.return_value={}
            bot.stop.side_effect=ValueError('missing')
            env['check_protection'](bot,'SOL',p,{})
            self.assertTrue(bot.data['pilot_halted'])
            t.ex.fetch_ticker=AsyncMock(return_value=(100,99.99,100.01))
            await env['manage'](bot,'SOL',p,{})
            self.assertNotIn('health_ts',p)
            p['opened_at']=8100
            await env['manage'](bot,'SOL',p,{})
            t.order.assert_not_awaited()
            t.ex.fetch_ticker.return_value=(100-d,100-d,100-d)
            await env['manage'](bot,'SOL',p,{})
            t.order.assert_awaited_once_with('SOLUSDT',side,'close',Decimal(1),'oid',reason='SL')
