"""Exercise actual Telegram command dispatch, read-only state and brand."""
import os,sys,types,runpy,unittest
from pathlib import Path
from unittest.mock import AsyncMock,patch
from types import SimpleNamespace as NS
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'ema_hybrid_bot'))
try:import ccxt.async_support
except ImportError:
    ccxt=types.ModuleType('ccxt');ccxt.async_support=types.ModuleType('ccxt.async_support')
    sys.modules['ccxt']=ccxt;sys.modules['ccxt.async_support']=ccxt.async_support
Bot=runpy.run_path(str(root/'ema_hybrid_bot'/'main.py'),run_name='ema_logic_test')['Bot']
from main_core import _ema_runtime_text
from tri_core_display import BRAND
class LogicTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        b=self.b=Bot.__new__(Bot)
        b.cfg=NS(paper=True,exchange_id='bitget',symbols=['BTC/USDT:USDT','SOL/USDT:USDT','CL/USDT:USDT','XAU/USDT:USDT'],max_positions=4,margin_per_position_usd=20,leverage=20)
        b.active_policy='DUAL_FIRST_VALID_PAPER';b.xau_paper_enabled=True;b._cooldown_seconds=1800
        b.tg=NS(send_text=AsyncMock(return_value=True));b.client=NS(create_order=AsyncMock(side_effect=AssertionError("read-only")))
        b.state={'XAU':{'pos':None}};b.ema_journal=[];b._save_state=lambda: (_ for _ in ()).throw(AssertionError("read-only"))
    async def test_command_current_profile(self):
        with patch.dict(os.environ,{'EMA_XAU_PROFILE':'H4_H1_M15'}):await self.b._handle_cmd('/logic@BotName')
        parts=[c.args[0] for c in self.b.tg.send_text.await_args_list]
        self.assertTrue(all(len(p)<=3500 for p in parts));s='\n'.join(parts)
        for token in [BRAND,'V2.2','V3.1B','XAU V1.1','4.5 ATR','0.20R','1.35R','1.8 ATR','Max 4','FIRST VALID','PAPER','MT5 XAUUSD signal-only']:
            self.assertIn(token,s)
        self.assertNotIn('0.25R',s)
        for p in parts:self.assertEqual(p,_ema_runtime_text(p))
        self.b.client.create_order.assert_not_awaited()
        self.assertEqual(self.b.state,{'XAU':{'pos':None}});self.assertEqual(self.b.ema_journal,[])
    async def test_help_brand(self):
        await self.b._handle_cmd('/help')
        s=self.b.tg.send_text.await_args.args[0];self.assertIn('/logic',s);self.assertIn(BRAND,s)
    async def test_fallback_and_disabled(self):
        with patch.dict(os.environ,{'EMA_XAU_PROFILE':'H2_H1'}):await self.b._handle_cmd('/logic')
        s='\n'.join(c.args[0] for c in self.b.tg.send_text.await_args_list);self.assertIn('floor 2.5 ATR',s);self.assertNotIn('floor 4.5 ATR',s)
        self.b.tg.send_text.reset_mock();self.b.xau_paper_enabled=False;await self.b._handle_cmd('/logic')
        s='\n'.join(c.args[0] for c in self.b.tg.send_text.await_args_list);self.assertIn('DISABLED',s);self.assertNotIn(BRAND,s)
if __name__=='__main__':unittest.main()
