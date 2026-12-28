import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch
from decimal import Decimal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from bitget_live import Ledger, Transport, new_client_oid, decimal_wire
from live_rejected_entry import reconcile_rejected, START_MS, ATTEMPT_BAR, SNAPSHOT_KEYS

class RejectedEntryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.ledger=Ledger(self.tmp.name)
        oid='ema-'+'a'*32
        self.ledger.data.update(pilot_attempted=True,pilot_attempted_markets=['SOLUSDT'],
            states={'SOL/USDT:USDT':{'scan':ATTEMPT_BAR}},pending=dict(kind='open',oid=oid,
            method='privateMixPostV2MixOrderPlaceOrder',args=dict(symbol='SOLUSDT',
            productType='USDT-FUTURES',tradeSide='open',marginMode='crossed',marginCoin='USDT',
            orderType='market',side='buy',size='5.60',presetStopLossExecutePrice='0',clientOid=oid)))
        self.ex=type('Exchange',(),{})()
        self.ex.privateMixGetV2MixOrderDetail=AsyncMock(side_effect=RuntimeError('bitget {"code":"43001"}'))
        self.ex.privateMixGetV2MixOrderOrdersHistory=AsyncMock(return_value={'code':'00000','data':{'entrustedList':[]}})
        self.ex.privateMixGetV2MixOrderFills=AsyncMock(return_value={'code':'00000','data':{'fillList':[]}})
        self.ex.privateMixPostV2MixOrderPlaceOrder=AsyncMock()
        self.t=Transport(self.ex,self.ledger,{})
        self.flat={k:[] for k in SNAPSHOT_KEYS}
        self.t.snapshot=AsyncMock(return_value=self.flat)
        self.end=START_MS+900000
    async def asyncTearDown(self):
        self.ledger.close()
        self.tmp.cleanup()
    def test_payload(self):
        a=Transport.args('SOLUSDT','long','open',Decimal('5.60'),new_client_oid(),Decimal('1E+2'))
        self.assertEqual(a['size'],'5.6')
        self.assertEqual(a['presetStopLossPrice'],'100')
        self.assertNotIn('presetStopLossExecutePrice',a)
        self.assertRegex(a['clientOid'],r'^ema-[0-9a-f]{28}$')
        self.assertEqual(decimal_wire('0.0000100'),'0.00001')
    async def test_recover_only_after_double_verified(self):
        with patch('live_rejected_entry.asyncio.sleep',new=AsyncMock()):
            self.assertTrue(await reconcile_rejected(self.t,self.flat,self.end))
        self.assertEqual(self.ex.privateMixGetV2MixOrderDetail.await_count,2)
        self.assertEqual(self.ex.privateMixGetV2MixOrderFills.await_count,2)
        self.assertIsNone(self.ledger.data['pending'])
        self.assertEqual(self.ledger.data['pilot_attempted_markets'],[])
        self.assertIn('rejected_intent',self.ledger.data['incident_recovery'])
        self.ex.privateMixPostV2MixOrderPlaceOrder.assert_not_awaited()
        self.assertFalse(await reconcile_rejected(self.t,self.flat,self.end))
    async def test_detail_timeout_retains(self):
        self.ex.privateMixGetV2MixOrderDetail.side_effect=TimeoutError()
        self.assertFalse(await reconcile_rejected(self.t,self.flat,self.end))
        self.assertIsNotNone(self.ledger.data['pending'])
    async def test_existing_order_retains(self):
        self.ex.privateMixGetV2MixOrderDetail.side_effect=None
        self.ex.privateMixGetV2MixOrderDetail.return_value={'code':'00000','data':{'state':'filled'}}
        self.assertFalse(await reconcile_rejected(self.t,self.flat,self.end))
        self.assertIsNotNone(self.ledger.data['pending'])
    async def test_fill_retains(self):
        self.ex.privateMixGetV2MixOrderFills.return_value={'code':'00000','data':{'fillList':[dict(tradeId='t',cTime=str(START_MS+1))]}}
        self.assertFalse(await reconcile_rejected(self.t,self.flat,self.end))
        self.assertIsNotNone(self.ledger.data['pending'])
    async def test_foreign_exposure_retains(self):
        self.assertFalse(await reconcile_rejected(self.t,dict(self.flat,positions=[{}]),self.end))
        self.assertIsNotNone(self.ledger.data['pending'])
    async def test_wrong_legacy_intent_retains(self):
        self.ledger.data['pending']['args']['size']='6'
        self.assertFalse(await reconcile_rejected(self.t,self.flat,self.end))
        self.ex.privateMixGetV2MixOrderDetail.assert_not_awaited()
    async def test_new_intent_not_eligible(self):
        self.ledger.data['pending']['submitted_ms']=self.end
        self.assertFalse(await reconcile_rejected(self.t,self.flat,self.end))
