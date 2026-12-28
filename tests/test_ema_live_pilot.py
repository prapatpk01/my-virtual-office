import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'hma_bot'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from bitget_live import Ledger,Transport,armed,pilot_requested,pilot_symbols,pilot_used,pilot_can_open

ENV=dict(PAPER_TRADING='false',BITGET_LIVE_ARMED='true',BITGET_DEMO='false',
         EXCHANGE_ID='bitget',BITGET_MARGIN_MODE='crossed',EMA_LIVE_PILOT='true')

class PilotTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.ledger=Ledger(self.tmp.name)
        self.ex=type('Ex',(),{})()
        self.ex.privateMixPostV2MixOrderPlaceOrder=AsyncMock(return_value={'code':'00000','data':{'orderId':'id'}})
        self.ex.privateMixGetV2MixOrderDetail=AsyncMock(return_value={'code':'00000','data':dict(state='filled',baseVolume='.004',priceAvg='100000',orderId='id',clientOid='oid',symbol='BTCUSDT',posSide='long',tradeSide='open',marginCoin='USDT')})
        async def fills(params):
            d=self.ex.privateMixGetV2MixOrderDetail.return_value['data']
            return {'code':'00000','data':{'fillList':[dict(tradeId='t',orderId=d['orderId'],symbol=d['symbol'],tradeSide='open',side='buy' if d['posSide']=='long' else 'sell',posMode='hedge_mode',price=d['priceAvg'],baseVolume=d['baseVolume'])]}}
        self.ex.privateMixGetV2MixOrderFills=AsyncMock(side_effect=fills)
        self.t=Transport(self.ex,self.ledger,ENV)
    async def asyncTearDown(self):
        self.ledger.close();self.tmp.cleanup()
    def test_flags(self):
        self.assertTrue(armed(ENV));self.assertTrue(pilot_requested(ENV))
        self.assertFalse(armed(dict(ENV,EMA_LIVE_PILOT='false')))
        self.assertFalse(armed(dict(ENV,EMA_LIVE_EXECUTION_VALIDATED='true')))
        self.assertFalse(armed(dict(ENV,EMA_BITGET_DEMO_VALIDATION='true')))
        self.assertFalse(armed(dict(ENV,BITGET_LIVE_ARMED='false')))
    async def test_non_btc_block(self):
        with self.assertRaises(RuntimeError):
            await self.t.order('SOLUSDT','long','open','.01','oid','99')
        self.ex.privateMixPostV2MixOrderPlaceOrder.assert_not_awaited()
        self.assertFalse(self.ledger.data.get('pilot_attempted',False))
    async def test_single_attempt_persisted(self):
        with patch('bitget_live.asyncio.sleep',new=AsyncMock()):
            await self.t.order('BTCUSDT','long','open','.004','oid','99000')
        self.assertTrue(self.ledger.data['pilot_attempted'])
        self.assertEqual(self.t.confirmed_fill_metadata()['entry_source'],'BITGET_FILL_HISTORY')
        self.t.commit();self.ledger.close();self.ledger=Ledger(self.tmp.name);self.t.ledger=self.ledger
        self.assertTrue(self.ledger.data['pilot_attempted'])
        with self.assertRaises(RuntimeError):
            await self.t.order('BTCUSDT','long','open','.004','second','99000')
        self.ex.privateMixPostV2MixOrderPlaceOrder.assert_awaited_once()
    async def test_timeout_still_consumes_attempt(self):
        self.ex.privateMixPostV2MixOrderPlaceOrder.side_effect=TimeoutError
        with self.assertRaises(TimeoutError):await self.t.order('BTCUSDT','long','open','.004','oid','99000')
        self.assertTrue(self.ledger.data['pilot_attempted'])
        self.assertIsNotNone(self.ledger.data['pending'])
    async def test_close_blocks_foreign_or_oversize(self):
        with self.assertRaises(RuntimeError):await self.t.order('BTCUSDT','long','close','.004','oid')
        self.ledger.data['pilot_attempted']=True
        self.ledger.data['positions']['BTC/USDT:USDT']=dict(market='BTCUSDT',side='long',qty='.004')
        for side,size in [('short','.004'),('long','.005')]:
            with self.assertRaises(RuntimeError):await self.t.order('BTCUSDT',side,'close',size,'oid')
        self.ex.privateMixPostV2MixOrderPlaceOrder.assert_not_awaited()
    async def test_owned_close_allowed(self):
        self.ledger.data['pilot_attempted']=True
        self.ledger.data['positions']['BTC/USDT:USDT']=dict(market='BTCUSDT',side='long',qty='.004')
        self.ex.privateMixGetV2MixOrderDetail.return_value['data']['tradeSide']='close'
        with patch('bitget_live.asyncio.sleep',new=AsyncMock()):await self.t.order('BTCUSDT','long','close','.004','oid')
        self.ex.privateMixPostV2MixOrderPlaceOrder.assert_awaited_once()

    def test_startup_risk_config(self):
        from live_runtime import validate_risk_config,StartupBlock
        for slots in ('1','2','3','4'):
            validate_risk_config(dict(LEVERAGE='20.0',MARGIN_PER_POSITION_USD='20.00',MAX_POSITIONS=slots),True)
        for env,code in [({'LEVERAGE':'10'},'LEVERAGE_NOT_X20'),({'MARGIN_PER_POSITION_USD':'25'},'MARGIN_PER_POSITION_NOT_20'),({'MAX_POSITIONS':'5'},'MAX_POSITIONS_INVALID'),({'MAX_POSITIONS':'bad'},'RISK_CONFIG_NOT_NUMERIC')]:
            with self.assertRaisesRegex(StartupBlock,code):validate_risk_config(env,True)
        with self.assertRaisesRegex(StartupBlock,'MAX_POSITIONS_INVALID'):validate_risk_config({'MAX_POSITIONS':'2'},False)
    def test_scope_opt_in(self):
        wide=dict(ENV,EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE')
        self.assertEqual(pilot_symbols(wide),('BTC/USDT:USDT','SOL/USDT:USDT','CL/USDT:USDT'))
        self.assertFalse(armed(dict(ENV,EMA_LIVE_PILOT_SCOPE='typo')))
        self.assertEqual(pilot_symbols(dict(wide,SYMBOLS='SOL/USDT:USDT,XAU/USDT:USDT')),('SOL/USDT:USDT',))
    def test_xau_explicit_opt_in(self):
        e=dict(ENV,EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE',EMA_XAU_LIVE_PILOT='true')
        self.assertIn('XAU/USDT:USDT',pilot_symbols(e))
        self.assertTrue(pilot_can_open(self.ledger.data,e,'XAU/USDT:USDT'))
        self.assertFalse(pilot_can_open(self.ledger.data,dict(e,EMA_XAU_LIVE_PILOT='false'),'XAU/USDT:USDT'))
    async def test_multi_market_serial_attempts(self):
        self.t.env=dict(ENV,EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE')
        for market,symbol in [('BTCUSDT','BTC/USDT:USDT'),('SOLUSDT','SOL/USDT:USDT'),('CLUSDT','CL/USDT:USDT')]:
            self.ex.privateMixGetV2MixOrderDetail.return_value['data'].update(symbol=market,tradeSide='open')
            with patch('bitget_live.asyncio.sleep',new=AsyncMock()):
                await self.t.order(market,'long','open','.004','oid','99000')
            self.assertIn(market,pilot_used(self.ledger.data))
            self.ledger.data['positions'][symbol]=dict(market=market,side='long',qty='.004')
            self.t.commit()
            other=next(x for x in pilot_symbols(self.t.env) if x!=symbol)
            self.assertFalse(pilot_can_open(self.ledger.data,self.t.env,other))
            self.ex.privateMixGetV2MixOrderDetail.return_value['data']['tradeSide']='close'
            with patch('bitget_live.asyncio.sleep',new=AsyncMock()):
                await self.t.order(market,'long','close','.004','oid')
            self.ledger.data['closed'].append(self.ledger.data['positions'].pop(symbol))
            self.t.commit()
            self.ledger.close();self.ledger=Ledger(self.tmp.name);self.t.ledger=self.ledger
            self.assertFalse(pilot_can_open(self.ledger.data,self.t.env,symbol))
        self.assertFalse(any(pilot_can_open(self.ledger.data,self.t.env,s) for s in pilot_symbols(self.t.env)))
        with self.assertRaises(RuntimeError):await self.t.order('XAUUSDT','long','open','.004','oid','99000')
        self.assertEqual(self.ex.privateMixPostV2MixOrderPlaceOrder.await_count,6)
    async def test_two_slots_and_third_rejected_at_transport(self):
        self.t.env=dict(ENV,EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE',MAX_POSITIONS='2')
        for market,symbol in [('BTCUSDT','BTC/USDT:USDT'),('SOLUSDT','SOL/USDT:USDT')]:
            self.ex.privateMixGetV2MixOrderDetail.return_value['data'].update(symbol=market,tradeSide='open')
            self.assertTrue(pilot_can_open(self.ledger.data,self.t.env,symbol))
            with patch('bitget_live.asyncio.sleep',new=AsyncMock()):
                await self.t.order(market,'long','open','.004','oid','99000')
            self.ledger.data['positions'][symbol]=dict(market=market,side='long',qty='.004')
            self.t.commit()
        self.assertFalse(pilot_can_open(self.ledger.data,self.t.env,'CL/USDT:USDT'))
        with self.assertRaises(RuntimeError):await self.t.order('CLUSDT','long','open','.004','oid','99000')
        self.assertEqual(self.ex.privateMixPostV2MixOrderPlaceOrder.await_count,2)
        del self.ledger.data['positions']['BTC/USDT:USDT']
        self.assertTrue(pilot_can_open(self.ledger.data,self.t.env,'CL/USDT:USDT'))
        self.assertFalse(pilot_can_open(self.ledger.data,self.t.env,'BTC/USDT:USDT'))
        self.ledger.data['positions']['SOL/USDT:USDT']['needs_lock']=True
        self.assertFalse(pilot_can_open(self.ledger.data,self.t.env,'CL/USDT:USDT'))
    async def test_multi_timeout_and_emergency_global_block(self):
        self.t.env=dict(ENV,EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE')
        self.ex.privateMixPostV2MixOrderPlaceOrder.side_effect=TimeoutError
        with self.assertRaises(TimeoutError):await self.t.order('SOLUSDT','long','open','.004','oid','99000')
        self.assertEqual(pilot_used(self.ledger.data),{'SOLUSDT'})
        self.assertFalse(pilot_can_open(self.ledger.data,self.t.env,'BTC/USDT:USDT'))
        self.ledger.data['pending']=None
        self.ledger.data['pilot_halted']=True
        self.assertFalse(pilot_can_open(self.ledger.data,self.t.env,'CL/USDT:USDT'))
    def test_legacy_consumed_and_foreign_history(self):
        e=dict(ENV,EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE')
        self.ledger.data['pilot_attempted']=True
        self.assertFalse(pilot_can_open(self.ledger.data,e,'BTC/USDT:USDT'))
        self.assertTrue(pilot_can_open(self.ledger.data,e,'SOL/USDT:USDT'))
        self.ledger.data['closed']=[{'market':'XAUUSDT'}]
        self.assertFalse(pilot_can_open(self.ledger.data,e,'SOL/USDT:USDT'))

if __name__=='__main__':unittest.main()
