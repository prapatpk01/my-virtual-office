"""Offline integration: actual main entry point + actual ExchangeClient PAPER orders."""
import os,sys,types,runpy,tempfile,unittest
from pathlib import Path
from unittest.mock import AsyncMock,patch
from types import SimpleNamespace as NS
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'ema_hybrid_bot'))
try:import ccxt.async_support
except ImportError:
    ccxt=types.ModuleType('ccxt');ccxt.async_support=types.ModuleType('ccxt.async_support')
    sys.modules['ccxt']=ccxt;sys.modules['ccxt.async_support']=ccxt.async_support
runtime=runpy.run_path(str(root/'ema_hybrid_bot'/'main.py'),run_name='ema_runtime_test')
Bot=runtime['Bot']
from exchange_client import ExchangeClient
from dual_engine import Vote,Arbitration
from trend_hunter_v22.core import Decision,Levels
from monitoring_v221 import DecisionHistory
import primary_runtime as pr
import main_core
import pandas as pd

class RuntimeTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        b=self.bot=Bot.__new__(Bot)
        self.sym='BTC/USDT:USDT'
        b.cfg=NS(paper=True,max_positions=2,margin_per_position_usd=20.,leverage=20,fee_rate=.0006,exchange_id='okx',state_dir=self.tmp.name,symbols=[self.sym])
        b.state={self.sym:{}};self.st=b.state[self.sym];b._view={};b.strat=NS(strategy_version='V3.1B')
        b._save_state=lambda:None;b._shadow=pr.ShadowLedger(os.path.join(self.tmp.name,'shadow.json'))
        b._symbol_cooldowns={};b._cooldown_path=os.path.join(self.tmp.name,'cool.json');b._cooldown_seconds=1800
        b._decision_history=DecisionHistory();b.ema_journal=[];b._ema_journal_path=os.path.join(self.tmp.name,'journal.jsonl')
        b.tg=NS(send_text=AsyncMock(return_value=True),_send_photo=AsyncMock(return_value=True))
        b._primary_data=AsyncMock(return_value=(None,None,None,None,15,60))
        c=b.client=ExchangeClient.__new__(ExchangeClient);c.paper=True;c._paper_positions={};c._paper_balance={'USDT':300.};c._fee_rate=.0006
        c._exchange=NS(market=lambda s:{'limits':{'cost':{'min':1}}})
        self.px=100.
        async def ticker(s):return {'last':self.px,'bid':self.px-.005,'ask':self.px+.005}
        async def quantize(s,a):return a,a
        c.fetch_ticker=ticker;c.quantize_amount=quantize
        self.hunter=Decision(1800000000,'ENTER','LONG','PULLBACK','SIGNAL_CONFIRMED',Levels(100,99,101.22,101.68,100.15,.7,.3),{'atr':1/1.8,'quality_score':90})
        self.result=NS(decision=Arbitration('ENTER','TH_V22',1,'SOLO_PASS'),hunter_signal=self.hunter,hunter_status={'reason':'SIGNAL_CONFIRMED'},votes=(Vote('EMA_V31B',0,1,True),Vote('TH_V22',1,1,True)))
    async def enter(self):
        with patch('primary_runtime.evaluate',return_value=self.result) as evaluate,patch('main_core.ema_build_entry_chart',return_value=None):
            await self.bot._scan_primary(self.sym,self.st)
            if evaluate.called:self.assertIs(evaluate.call_args.args[-1],True)
    async def test_entry_tp1_tp2_ledger_and_cooldown(self):
        await self.enter()
        p=self.st['pos'];self.assertEqual(p['engine'],'TH_V22');self.assertAlmostEqual(p['amount'],4.)
        self.assertAlmostEqual(p['tp1_price'],101.22)
        await self.enter();self.assertAlmostEqual(self.bot.client._paper_positions[self.sym+'||long']['amount'],4.)
        self.px=101.3;await main_core.Bot._manage(self.bot,self.sym,self.st)
        self.assertTrue(p['tp1_done']);self.assertAlmostEqual(p['amount'],1.2);self.assertAlmostEqual(p['sl'],100.15)
        self.px=101.8;await main_core.Bot._manage(self.bot,self.sym,self.st)
        self.assertIsNone(self.st['pos']);self.assertEqual(len(self.bot.ema_journal),1)
        self.assertEqual(self.bot.ema_journal[0]['engine'],'TH_V22')
        self.assertEqual(self.bot.ema_journal[0]['strategy_version'],pr.VERSION)
        self.assertEqual(self.bot.ema_journal[0]['exit_type'],'TP2')
        self.assertGreater(self.bot._symbol_cooldown_remaining(self.sym),0)
        self.assertIn('last_exit_ts',self.st['hunter'])
    async def test_stop_loss(self):
        await self.enter();self.px=98.9;await main_core.Bot._manage(self.bot,self.sym,self.st)
        self.assertEqual(self.bot.ema_journal[0]['exit_type'],'SL')
        self.assertLess(self.bot.ema_journal[0]['net_pnl'],0)
    async def test_live_block(self):
        self.bot.cfg.paper=False
        with self.assertRaises(RuntimeError):await self.enter()
        self.assertEqual(self.bot.client._paper_positions,{})
    async def test_veto_no_fill(self):
        self.result.decision=Arbitration('WAIT',None,0,'OPPOSING_STRONG_CONTEXT')
        await self.enter();self.assertEqual(self.bot.client._paper_positions,{})
    async def test_xau_no_fill(self):
        await self.bot._scan_primary('XAU/USDT:USDT',{})
        self.assertEqual(self.bot.client._paper_positions,{})
    async def test_shadow_isolation_and_restart(self):
        shadow=self.bot._shadow
        self.assertTrue(shadow.open(self.sym,'EMA_V31B',100,99,101.22,101.68,1,1800000000,'E'))
        shadow.mark(self.sym,101.3,1800000900)
        reloaded=pr.ShadowLedger(shadow.path)
        self.assertTrue(reloaded.data['positions'][self.sym]['trim'])
        reloaded.mark(self.sym,101.7,1800001800)
        self.assertEqual(len(reloaded.data['closed']),1)
        self.assertEqual(reloaded.data['closed'][0]['engine'],'EMA_V31B')
        self.assertEqual(self.bot.client._paper_balance['USDT'],300.)
        self.assertEqual(self.bot.ema_journal,[])
    def ema_candidate(self,side=1,score=80,support=True):
        self.result.decision=Arbitration('ENTER','EMA_V31B',side,'SOLO_PASS')
        self.result.native_signal=NS(side=NS(value='long' if side==1 else 'short'),stop_loss=99.1 if side==1 else 100.9,atr15=1.)
        self.result.native_status={'score':score,'trigger':'CROSS','event':'event-1','ema13':100.}
        self.result.hunter_signal=None
        self.result.hunter_status={'reason':'NO_VALID_TRIGGER'}
        self.result.votes=(Vote('EMA_V31B',side,side,True),Vote('TH_V22',0,side,support))
    async def test_ema_secondary_actual_paper_tp1_tp2(self):
        self.ema_candidate()
        await self.enter()
        p=self.st['pos']
        self.assertEqual(p['engine'],'EMA_V31B')
        self.assertEqual(p['strategy_version'],pr.VERSION)
        self.assertEqual(self.st['v31b']['consumed_event'],'event-1')
        self.assertAlmostEqual(p['sl'],99.1);self.assertAlmostEqual(p['tp1_price'],101.098)
        self.assertAlmostEqual(p['tp'],101.512)
        self.assertEqual(self.bot._shadow.data['positions'],{})
        # waiting before TP1 must not invoke inherited dynamic exit
        with patch.object(main_core.base.Bot,'_manage',AsyncMock(side_effect=AssertionError('legacy exit'))) as old:
            self.px=100.5;await main_core.Bot._manage(self.bot,self.sym,self.st)
            old.assert_not_awaited()
        self.px=101.15;await main_core.Bot._manage(self.bot,self.sym,self.st)
        self.assertTrue(p['tp1_done']);self.assertAlmostEqual(p['amount'],1.2)
        self.assertAlmostEqual(p['sl'],100.135)
        self.assertAlmostEqual(self.bot.client._paper_positions[self.sym+'||long']['sl'],100.135)
        self.px=101.6;await main_core.Bot._manage(self.bot,self.sym,self.st)
        self.assertIsNone(self.st['pos']);self.assertEqual(len(self.bot.ema_journal),1)
        self.assertEqual(self.bot.ema_journal[0]['engine'],'EMA_V31B')
        self.assertEqual(self.bot.ema_journal[0]['strategy_version'],pr.VERSION)
        self.assertEqual(self.bot.ema_journal[0]['exit_type'],'TP2')
        self.assertGreater(self.bot._symbol_cooldown_remaining(self.sym),0)
    async def test_ema_short_sl(self):
        self.ema_candidate(side=-1)
        await self.enter()
        self.assertEqual(self.st['pos']['side'],'short')
        self.px=101;await main_core.Bot._manage(self.bot,self.sym,self.st)
        self.assertEqual(self.bot.ema_journal[0]['engine'],'EMA_V31B')
        self.assertEqual(self.bot.ema_journal[0]['exit_type'],'SL')
    async def test_ema_score_and_support_guards(self):
        self.ema_candidate(score=79)
        await self.enter();self.assertFalse(self.bot.client._paper_positions)
        self.st.pop('primary_scan_ts',None)
        self.ema_candidate(support=False)
        await self.enter();self.assertEqual(self.st['pos']['engine'],'EMA_V31B')
    async def test_selective_retained_support_gate(self):
        self.bot.active_policy=pr.SELECTIVE_VERSION
        self.ema_candidate(support=False)
        await self.enter();self.assertFalse(self.bot.client._paper_positions)
    async def test_first_valid_ema_opposite_context_and_stale_th(self):
        self.ema_candidate()
        self.result.votes=(Vote('EMA_V31B',1,1,True),Vote('TH_V22',0,-1,True,ready=False))
        await self.enter()
        self.assertEqual(self.st['pos']['engine'],'EMA_V31B')
        self.assertEqual(self.st['pos']['strategy_version'],pr.VERSION)
    async def test_first_valid_priority_actual_fill(self):
        self.ema_candidate()
        self.result.hunter_signal=self.hunter
        self.result.hunter_status={'reason':'SIGNAL_CONFIRMED'}
        self.result.votes=(Vote('EMA_V31B',-1,-1,True),Vote('TH_V22',1,1,True))
        self.result.decision=Arbitration('ENTER','TH_V22',1,'SIMULTANEOUS_PRIORITY')
        await self.enter()
        self.assertEqual(self.st['pos']['engine'],'TH_V22')
        self.assertEqual(self.st['pos']['side'],'long')
        self.assertEqual(len(self.bot.client._paper_positions),1)
    def test_policy_config(self):
        with patch.dict(os.environ,{'EMA_DUAL_POLICY':'FIRST_VALID'}):self.assertEqual(pr.configured_version(),pr.VERSION)
        with patch.dict(os.environ,{'EMA_DUAL_POLICY':'SELECTIVE'}):self.assertEqual(pr.configured_version(),pr.SELECTIVE_VERSION)

    async def test_ema_fill_keeps_original_structural_stop(self):
        self.ema_candidate()
        real=self.bot.client.create_order
        async def drift(*args,**kwargs):
            self.px=100.04
            return await real(*args,**kwargs)
        with patch.object(self.bot.client,'create_order',side_effect=drift):
            await self.enter()
        p=self.st['pos']
        self.assertAlmostEqual(p['entry'],100.04);self.assertAlmostEqual(p['sl'],99.1)
        self.assertAlmostEqual(p['tp'],100.04+1.68*.94)
    async def test_ema_invalid_fill_closed_not_orphaned(self):
        self.ema_candidate()
        real=self.bot.client.create_order
        async def drift(*args,**kwargs):
            self.px=98.9
            return await real(*args,**kwargs)
        with patch.object(self.bot.client,'create_order',side_effect=drift):
            await self.enter()
        self.assertFalse(self.bot.client._paper_positions)
        self.assertIsNone(self.st['pos'])
        self.assertEqual(self.bot.ema_journal[0]['engine'],'EMA_V31B')
    async def test_shadow_no_new_entries_after_promotion(self):
        self.ema_candidate()
        with patch('primary_runtime.evaluate',side_effect=AssertionError('shadow not allowed to scan')):
            await self.bot._shadow_tick(self.sym)
        self.assertFalse(self.bot._shadow.data['positions'])
        self.bot._shadow.open(self.sym,'EMA_V31B',100,99,101.22,101.68,1,1800000000,'E')
        self.px=101.8
        await self.bot._shadow_tick(self.sym)
        self.assertFalse(self.bot._shadow.data['positions'])
        self.assertEqual(len(self.bot._shadow.data['closed']),1)
        self.assertEqual(self.bot.client._paper_balance['USDT'],300.)
    async def test_cl_frame_route(self):
        m=object();h=object();self.bot._entry_frames=AsyncMock(return_value=(m,m,h,h))
        self.bot._frame=AsyncMock(side_effect=['CL30','CL2h'])
        data=await pr.frames(self.bot,'CL/USDT:USDT')
        self.assertEqual(data[2:],('CL30','CL2h',30,120))
    async def test_scan_logging_preserves_decision_and_dedup(self):
        self.result.decision=Arbitration('WAIT',None,0,'NO_CANDIDATE')
        self.result.hunter_status={'reason':'LOW_ADX_OR_INVALID_ATR','diagnostics':{'adx':17.4,'ema_fast':101,'ema_exit':100,'ema_signal':99}}
        self.result.native_status={'adx':23.,'chop':53.,'score':73,'threshold':55,'rvol':1.3,'arbitration':'EMA_QUALITY_WAIT'}
        with self.assertLogs('precision_structure',level='INFO') as logs:
            await self.enter()
        self.assertEqual(len(logs.output),1)
        msg=logs.output[0]
        self.assertNotIn('\n',msg)
        for token in ('[DUAL PAPER | SCAN]','V2.2 PRIORITY','ADX=17.40/18','Score=N/A/85','V3.1B INDEPENDENT','ADX=23.00/22','RVOL=1.30x','[DUAL PAPER | DECISION]','WAIT:NO_CANDIDATE'):
            self.assertIn(token,msg)
        self.assertFalse(self.bot.client._paper_positions)
        with self.assertNoLogs('precision_structure',level='INFO'):
            await self.enter()
    async def test_disabled_gate_dedup(self):
        with patch.dict(os.environ,{'EMA_XAU_PAPER_ENABLED':'false'}),self.assertLogs('precision_structure',level='INFO') as logs:
            await self.bot._scan_primary('XAU/USDT:USDT',{})
            await self.bot._scan_primary('XAU/USDT:USDT',{})
        self.assertEqual(len(logs.output),1)
        self.assertIn('SYMBOL_DISABLED',logs.output[0])
    def test_closed_time_conversion(self):
        t=1800000000
        df=pd.DataFrame({'open':[100,100],'high':[101,101],'low':[99,99],'close':[100,100]},index=pd.to_datetime([t-900,t],unit='s',utc=True))
        self.assertEqual([x.ts for x in pr.closed_candles(df,15,t)],[t])
if __name__=='__main__':unittest.main()
