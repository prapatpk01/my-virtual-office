import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from bitget_live import Ledger,Transport,armed,pilot_requested

ENV=dict(PAPER_TRADING='false',BITGET_LIVE_ARMED='true',BITGET_DEMO='false',
         EXCHANGE_ID='bitget',BITGET_MARGIN_MODE='crossed',EMA_LIVE_PILOT='true')

class PilotTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.ledger=Ledger(self.tmp.name)
        self.ex=type('Ex',(),{})()
        self.ex.privateMixPostV2MixOrderPlaceOrder=AsyncMock(return_value={'code':'00000','data':{'orderId':'id'}})
        self.ex.privateMixGetV2MixOrderDetail=AsyncMock(return_value={'code':'00000','data':dict(state='filled',baseVolume='.004',priceAvg='100000',orderId='id',clientOid='oid',symbol='BTCUSDT',posSide='long',tradeSide='open',marginCoin='USDT')})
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

if __name__=='__main__':unittest.main()
