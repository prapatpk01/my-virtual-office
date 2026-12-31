import ast,unittest,asyncio,logging
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock,AsyncMock
from decimal import Decimal, ROUND_DOWN
import live_risk as lr
from adaptive_v22 import execution_quality
import live_log
import live_single_tp as single
class Requote(unittest.TestCase):
    def test_scan(self):
        tree=ast.parse(Path(__file__).with_name('live_runtime.py').read_text())
        methods=[next(n for n in ast.walk(tree) if getattr(n,'name','')==name) for name in ('EntryConstraint','resize_entry','scan')]
        class Submitted(Exception):pass
        env=dict(lr=lr,Decimal=Decimal,TP1_SHARE=Decimal('.60'),TP2_R=2.,FEE=.0006,
                 LOG=logging.getLogger(),live_log=live_log,execution_quality=execution_quality,single=single,
                 live_xau=NS(SYMBOL='XAU'),time=NS(time=lambda:9001),new_client_oid=lambda:'test',
                 pr=NS(root=lambda s:s,frames=AsyncMock(),quote=lambda x:(x['last'],x['bid'],x['ask']),evaluate=Mock()))
        exec(compile(ast.Module(methods,type_ignores=[]),'entry','exec'),env)
        for side,d in [('long',1),('short',-1)]:
            for shift,balance,reason in [(.04,30,None),(-.04,30,None),(.07,30,'PRICE_DRIFT'),(0,20,'CROSS_MARGIN'),(0,None,'CROSS_MARGIN')]:
                bot=Mock(pilot=False,data={'states':{},'positions':{}})
                sl=100-d*1.2
                plans=live_log.Plans(FIB=sl)
                _,meta=single.make_stop(100,side,100-d*1.1,.5,engine='FIB',tf='15M')
                plans.single_plans={'FIB':dict(meta,preferred_r=1.35,room=None)}
                env['five_vote']=NS(poll=AsyncMock(return_value=(NS(action='ENTER',side=d,selected='FIB',stop=sl),{},plans)))
                px=100+d*shift
                bot.t.ex.fetch_ticker=AsyncMock(side_effect=[dict(last=x,bid=x,ask=x) for x in (100,px)])
                bot.t.snapshot=AsyncMock(return_value={'balance':{'cross_available':balance}})
                bot.t.permissions=AsyncMock(return_value=dict(order_write=True,position_write=True,withdrawal_write=False))
                bot.market.return_value={'id':'BTCUSDT'}
                bot.t.account=AsyncMock()
                bot.amount.side_effect=lambda s,q:q.quantize(Decimal('.001'),rounding=ROUND_DOWN)
                bot.price.side_effect=lambda s,q:Decimal(str(q))
                bot.t.order=AsyncMock(side_effect=Submitted)
                if reason:
                    asyncio.run(env['scan'](bot,'BTC',{}))
                    self.assertIn(reason,bot.alert.call_args.args[0])
                    bot.t.order.assert_not_awaited()
                else:
                    with self.assertRaises(Submitted):asyncio.run(env['scan'](bot,'BTC',{}))
                    bot.t.order.assert_awaited_once()
                    qty=bot.t.order.await_args.args[3]
                    initial=bot.amount('BTC',lr.desired_qty(100,sl,side,100,100))
                    self.assertLessEqual(qty,initial)
                    self.assertLessEqual(lr.estimate(qty,px,sl,side,px,px),lr.TARGET)
                    if shift>0:self.assertLess(qty,initial)
                    self.assertEqual(bot.t.order.await_args.args[-1],str(sl))
