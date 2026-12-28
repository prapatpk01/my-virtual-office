import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from bitget_live import Ledger,Transport,armed,live_requested

ENV=dict(PAPER_TRADING='false',BITGET_LIVE_ARMED='true',BITGET_DEMO='false',EXCHANGE_ID='bitget',BITGET_MARGIN_MODE='crossed',EMA_LIVE_EXECUTION_VALIDATED='true')

class LiveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.ledger=Ledger(self.tmp.name)
        self.exchange=type('Exchange',(),{})()
        self.exchange.privateMixPostV2MixOrderPlaceOrder=AsyncMock(return_value={'code':'00000','data':{'orderId':'id'}})
        self.exchange.privateMixGetV2MixOrderDetail=AsyncMock(return_value={'code':'00000','data':{'state':'filled','baseVolume':'0.01','priceAvg':'100','orderId':'id','symbol':'BTCUSDT','clientOid':'oid','posSide':'long','tradeSide':'open','marginCoin':'USDT','fee':'-0.06'}})
        self.exchange.privateMixGetV2MixOrderFills=AsyncMock(return_value={'code':'00000','data':{'fillList':[
            dict(tradeId='t1',orderId='id',symbol='BTCUSDT',tradeSide='open',side='buy',posMode='hedge_mode',price='99',baseVolume='.004'),
            dict(tradeId='t2',orderId='id',symbol='BTCUSDT',tradeSide='open',side='buy',posMode='hedge_mode',price='102',baseVolume='.006')
        ]}})
        self.t=Transport(self.exchange,self.ledger,ENV)
    async def asyncTearDown(self):
        self.ledger.close();self.tmp.cleanup()
    def test_arm_guard(self):
        self.assertTrue(armed(ENV));self.assertTrue(live_requested(ENV))
        for k in ENV:
            env=dict(ENV);env[k]='bad';self.assertFalse(armed(env),k)
        self.assertFalse(armed({})); self.assertFalse(live_requested({}))
    def test_hedge_payload(self):
        for side,expected in [('long','buy'),('short','sell')]:
            a=self.t.args('BTCUSDT',side,'open','.01','oid','99')
            b=self.t.args('BTCUSDT',side,'close','.007','oid2')
            self.assertEqual(a['side'],expected);self.assertEqual(b['side'],expected)
            self.assertEqual(a['presetStopLossPrice'],'99');self.assertNotIn('reduceOnly',b)
            self.assertNotIn('presetStopLossPrice',b)
    async def test_unarmed_no_write(self):
        self.t.env=dict(ENV,BITGET_LIVE_ARMED='false')
        with self.assertRaises(RuntimeError):await self.t.order('BTCUSDT','long','open','.01','oid','99')
        self.exchange.privateMixPostV2MixOrderPlaceOrder.assert_not_awaited()
        self.assertIsNone(self.ledger.data['pending'])
    async def test_filled_uses_actual_and_intent(self):
        with patch('bitget_live.asyncio.sleep',new=AsyncMock()):
            filled,price,oid=await self.t.order('BTCUSDT','long','open','.02','oid','99')
        self.assertEqual(str(filled),'0.01');self.assertEqual(price,__import__('decimal').Decimal('100.8'));self.assertEqual(oid,'id')
        self.assertEqual(self.ledger.data['pending']['oid'],'oid')
        m=self.t.confirmed_fill_metadata()
        self.assertEqual(m['fee'],'-0.06');self.assertEqual(m['entry_source'],'BITGET_FILL_HISTORY');self.assertEqual(m['fill_count'],2)
        self.assertEqual(m['order_detail_avg'],'100')
        self.exchange.privateMixGetV2MixOrderFills.assert_awaited_once_with(dict(productType='USDT-FUTURES',symbol='BTCUSDT',orderId='id',limit='100'))
        with self.assertRaises(RuntimeError):await self.t.order('BTCUSDT','long','open','.01','other','99')
        self.exchange.privateMixPostV2MixOrderPlaceOrder.assert_awaited_once()
    async def test_delayed_history_keeps_actual_order_detail_and_intent(self):
        self.exchange.privateMixGetV2MixOrderFills.return_value={'code':'00000','data':{'fillList':[]}}
        with patch('bitget_live.asyncio.sleep',new=AsyncMock()):
            filled,price,oid=await self.t.order('BTCUSDT','long','open','.02','oid','99')
        self.assertEqual(str(price),'100');self.assertEqual(str(filled),'0.01')
        self.assertEqual(self.t.confirmed_fill_metadata()['entry_source'],'ORDER_DETAIL_PENDING_HISTORY')
        self.assertIsNotNone(self.ledger.data['pending'])
        self.exchange.privateMixPostV2MixOrderPlaceOrder.assert_awaited_once()
        self.assertEqual(self.exchange.privateMixGetV2MixOrderFills.await_count,2)
    async def test_ambiguous_write_persisted(self):
        self.exchange.privateMixPostV2MixOrderPlaceOrder.side_effect=TimeoutError
        with self.assertRaises(TimeoutError):await self.t.order('BTCUSDT','short','open','.01','oid','101')
        self.ledger.close();self.ledger=Ledger(self.tmp.name);self.t.ledger=self.ledger
        self.assertEqual(self.ledger.data['pending']['oid'],'oid')
        with self.assertRaises(RuntimeError):await self.t.order('BTCUSDT','short','open','.01','other','101')
        self.exchange.privateMixPostV2MixOrderPlaceOrder.assert_awaited_once()
    async def test_fill_identity_mismatch_halts(self):
        self.exchange.privateMixGetV2MixOrderDetail.return_value['data']['clientOid']='foreign'
        with patch('bitget_live.asyncio.sleep',new=AsyncMock()):
            with self.assertRaises(ValueError):
                await self.t.order('BTCUSDT','long','open','.02','oid','99')
        self.assertIsNotNone(self.ledger.data['pending'])
        self.exchange.privateMixPostV2MixOrderPlaceOrder.assert_awaited_once()
    def test_account_mode(self):
        a=dict(marginMode='crossed',posMode='hedge_mode',crossedMarginLeverage='20')
        self.t.check_account(a)
        for k in a:
            with self.assertRaises(ValueError):self.t.check_account(dict(a,**{k:'0'}))

if __name__=='__main__':unittest.main()
