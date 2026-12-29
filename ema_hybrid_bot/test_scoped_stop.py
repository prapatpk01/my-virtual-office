import unittest
from unittest.mock import AsyncMock,patch
from types import SimpleNamespace as NS
import bitget_live as b
from live_protection import stop_for
from live_emergency_audit import latest_closed

class Protection(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.p=dict(market='SOLUSDT',side='short',qty='5.5',sl='59.785')
        self.row=dict(symbol='SOLUSDT',posSide='short',orderId='test',marginCoin='USDT',
            tradeSide='close',planType='loss_plan',orderType='market',triggerType='fill_price',
            triggerPrice='59.785',size='5.5',executePrice='',planStatus='not_trigger')
    def test_strict(self):
        for field,value in [('planStatus','cancelled'),('triggerPrice','59.7'),('size','5'),('posSide','long'),
                            ('tradeSide','open'),('orderType','limit'),('stopLossTriggerPrice','60')]:
            with self.assertRaises(ValueError):stop_for([dict(self.row,**{field:value})],self.p)
        for rows in ([],[self.row]*2):
            with self.assertRaises(ValueError):stop_for(rows,self.p)
    def test_latest(self):
        rows=[dict(market=m,closed_at=t,entry_order='x',emergency_exit=True) for t,m in enumerate(['XAUUSDT','SOLUSDT'])]
        self.assertEqual(latest_closed(dict(closed=rows))['market'],'SOLUSDT')
    async def test_fallback(self):
        for scoped in ([dict(self.row,symbol='solusdt')],[],[dict(self.row,planStatus='cancelled')]):
            ex=NS()
            for name,method,extra in b.READS:
                data={'entrustedList':[]}
                if name=='accounts':data=[dict(marginCoin='USDT',accountEquity='200')]
                if name=='positions':data=[dict(symbol='SOLUSDT',total='5.5')]
                if not hasattr(ex,method):setattr(ex,method,AsyncMock(return_value=dict(code='00000',data=data)))
            async def pending(params):
                return dict(code='00000',data=dict(entrustedList=scoped if params.get('symbol') else []))
            ex.privateMixGetV2MixOrderOrdersPlanPending=pending
            snap=await b.Transport.snapshot(NS(ex=ex))
            if scoped and scoped[0]['planStatus']=='not_trigger':
                self.assertEqual(stop_for(snap['protection'],self.p)['size'],'5.5')
            else:
                with self.assertRaises(ValueError):stop_for(snap['protection'],self.p)
