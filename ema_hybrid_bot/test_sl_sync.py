import ast,unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock,Mock
from types import SimpleNamespace as NS

class DelayedSync(unittest.IsolatedAsyncioTestCase):
    async def test_no_crossed_be_order(self):
        tree=ast.parse(Path(__file__).with_name('live_runtime.py').read_text())
        method=next(n for n in ast.walk(tree) if getattr(n,'name','')=='finish_lock')
        env=dict(Decimal=Decimal,positive=lambda x:Decimal(str(x)),PRODUCT='USDT-FUTURES')
        exec(compile(ast.Module([method],type_ignores=[]),'sync','exec'),env)
        p=dict(side='short',entry='59.488',risk='.421',sl='59.909',market='SOLUSDT',qty='2.4',pretrim_qty='5.9')
        bot=Mock()
        bot.price.side_effect=lambda s,v:v.quantize(Decimal('.001'))
        bot.t.snapshot=AsyncMock()
        bot.t.mutate=AsyncMock()
        bot.stop.return_value=dict(orderId='stop',triggerType='fill_price',planType='loss_plan',size='5.9')
        bot.t.ex.fetch_ticker=AsyncMock(return_value=dict(last=59.483))
        self.assertTrue(await env['finish_lock'](bot,'SOL',p,{}))
        self.assertEqual(bot.t.mutate.call_args.args[1]['triggerPrice'],'59.909')
        self.assertEqual(bot.t.mutate.call_args.args[1]['size'],'2.4')
        self.assertTrue(bot.t.mutate.call_args.args[2]['resize_only'])
        bot.stop.return_value['size']='2.4'
        bot.t.mutate.reset_mock()
        self.assertFalse(await env['finish_lock'](bot,'SOL',p,{}))
        bot.t.mutate.assert_not_awaited()
        bot.t.ex.fetch_ticker.return_value=dict(last=59.30)
        self.assertTrue(await env['finish_lock'](bot,'SOL',p,{}))
        self.assertEqual(bot.t.mutate.call_args.args[1]['triggerPrice'],'59.425')
