"""Offline actual PAPER order, risk sizing, single TP and gate tests."""
import os,sys,types,runpy,tempfile,unittest
from pathlib import Path
from unittest.mock import AsyncMock,patch
from types import SimpleNamespace as NS
import pandas as pd
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'ema_hybrid_bot'))
try:import ccxt.async_support
except ImportError:
    ccxt=types.ModuleType('ccxt');ccxt.async_support=types.ModuleType('ccxt.async_support')
    sys.modules['ccxt']=ccxt;sys.modules['ccxt.async_support']=ccxt.async_support
Bot=runpy.run_path(str(root/'ema_hybrid_bot'/'main.py'),run_name='ema_xau_test')['Bot']
from exchange_client import ExchangeClient
import xau_paper_engine as xp
class XauTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        b=self.b=Bot.__new__(Bot);self.sym='XAU/USDT:USDT'
        b.cfg=NS(paper=True,max_positions=4,margin_per_position_usd=20.,leverage=20,fee_rate=.0006,exchange_id='bitget',state_dir=self.tmp.name,symbols=[self.sym])
        b.state={self.sym:{}};self.st=b.state[self.sym];b._view={};b.strat=NS(strategy_version='V3.1B')
        b._save_state=lambda:None;b._symbol_cooldowns={};b._cooldown_path=os.path.join(self.tmp.name,'cool.json');b._cooldown_seconds=1800
        b.ema_journal=[];b._ema_journal_path=os.path.join(self.tmp.name,'journal.jsonl')
        b.tg=NS(send_text=AsyncMock(return_value=True),_send_photo=AsyncMock(return_value=True))
        b._frame=AsyncMock(return_value=None);b._xau_paper_calendar=NS(refresh=lambda n:None,known=lambda n:True,blackout=lambda n:False,events=())
        c=b.client=ExchangeClient.__new__(ExchangeClient);c.paper=True;c._paper_positions={};c._paper_balance={'USDT':300.};c._fee_rate=.0006
        c._exchange=NS(market=lambda s:{'limits':{'cost':{'min':1}}})
        self.px=3600.
        async def ticker(s):return {'last':self.px,'bid':self.px-.01,'ask':self.px+.01}
        async def quantize(s,a):return a,a
        c.fetch_ticker=ticker;c.quantize_amount=quantize
        self.now=pd.Timestamp('2026-12-28T08:00Z')
        self.p=dict(side=1,signal=3600.,sl=3540.,atr=24.,room=3700.,trigger='EMA',triggers=['EMA'],adx=25,chop=45,fib=None)
    async def enter(self):
        with patch('xau_paper_engine.evaluate',return_value=('CANDIDATE',self.p,None)),patch('main_core.ema_build_entry_chart',return_value=None):
            await self.b._scan_xau_paper(self.sym,self.st,self.now)
    async def test_open_single_close(self):
        await self.enter()
        p=self.st['pos'];amount=p['amount']
        self.assertEqual(p['engine'],xp.ENGINE);self.assertTrue(p['single_tp'])
        self.assertAlmostEqual(p['tp'],3681.)
        self.assertLessEqual(amount*(60+3600*.0014),.75000001)
        await self.enter();self.assertEqual(len(self.b.client._paper_positions),1)
        # Use the same time for management to avoid closed-session wall clock.
        with patch('pandas.Timestamp.now',return_value=self.now),patch('accounting_v21.settle_funding',AsyncMock()):
            self.px=3674.;await self.b._manage_xau_paper(self.sym,self.st)
            self.assertEqual(self.st['pos']['amount'],amount)
            self.px=3682.;await self.b._manage_xau_paper(self.sym,self.st)
        self.assertIsNone(self.st['pos']);self.assertEqual(self.b.ema_journal[0]['engine'],xp.ENGINE)
        self.assertEqual(self.b.ema_journal[0]['exit_type'],'TP_SINGLE')
        self.assertGreater(self.b._symbol_cooldown_remaining(self.sym),0)
    async def test_sl(self):
        await self.enter();self.px=3539.
        with patch('accounting_v21.settle_funding',AsyncMock()):await self.b._manage_xau_paper(self.sym,self.st)
        self.assertIsNone(self.st['pos']);self.assertEqual(self.b.ema_journal[0]['exit_type'],'SL')
    async def test_live_block(self):
        self.b.cfg.paper=False;await self.enter();self.assertFalse(self.b.client._paper_positions)
    async def test_calendar_block(self):
        self.b._xau_paper_calendar.known=lambda n:False
        await self.enter();self.assertFalse(self.b.client._paper_positions)
    async def test_cost_block(self):
        self.p.update(sl=3580.,atr=8.);await self.enter();self.assertFalse(self.b.client._paper_positions)
    async def test_stale(self):
        self.now+=pd.Timedelta(minutes=6);await self.enter();self.assertFalse(self.b.client._paper_positions)
    async def test_m15_profile_order_and_single_tp(self):
        self.p.update(atr=60/4.5,profile=xp.M15_VERSION)
        self.now=pd.Timestamp('2026-12-28T08:15Z')
        with patch.dict(os.environ,{'EMA_XAU_PROFILE':'H4_H1_M15'}),patch('xau_paper_engine.evaluate_m15',return_value=('CANDIDATE',self.p,None)) as evaluate:
            await self.b._scan_xau_paper(self.sym,self.st,self.now)
            self.assertTrue(evaluate.called)
        self.assertEqual(self.b._frame.await_count,2)
        p=self.st['pos'];self.assertEqual(p['strategy_version'],xp.M15_VERSION)
        self.assertEqual(p['entry_tf'],'15m');self.assertEqual(p['context_tf'],'4h/1h')
        self.assertAlmostEqual(p['tp'],3681.);self.assertTrue(p['single_tp'])
        self.assertLessEqual(p['amount']*(60+3600*.0014),.75000001)
        self.px=3682.
        with patch('accounting_v21.settle_funding',AsyncMock()):
            await self.b._manage_xau_paper(self.sym,self.st)
        self.assertEqual(self.b.ema_journal[0]['strategy_version'],xp.M15_VERSION)
        self.assertEqual(self.b.ema_journal[0]['exit_type'],'TP_SINGLE')
    def test_m15_max_stop_and_cost(self):
        self.p.update(atr=60/4.5,profile=xp.M15_VERSION)
        self.assertEqual(xp.executable(self.p,3600,3599.99,3600.01,.0006)[0],'PASS')
        self.p.update(atr=10)
        self.assertEqual(xp.executable(self.p,3600,3599.99,3600.01,.0006)[0],'STOP_RANGE')
        self.p.update(atr=60/4.5)
        self.assertEqual(xp.executable(self.p,3600,3590,3610,.0006)[0],'COST_GATE')
    def test_m15_prepare_rejects_incomplete(self):
        ix=pd.date_range('2026-12-01',periods=1300,freq='15min',tz='UTC')
        d=pd.DataFrame(dict(open=100,high=101,low=99,close=100,volume=1),index=ix)
        asof=ix[-1].floor('15min')
        x=xp.prepare(d,asof,15)
        self.assertIsNotNone(x);self.assertEqual(x.index[-1],asof)
        self.assertIsNone(xp.prepare(d,asof+pd.Timedelta(minutes=30),15))
if __name__=='__main__':unittest.main()
