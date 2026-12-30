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
    def test_live_pending(self):
        row=dict(self.row,planStatus='live')
        self.assertEqual(stop_for([row],self.p),row)
        p=dict(self.p,qty='2.4')
        with self.assertRaises(ValueError):stop_for([row],p)
        self.assertEqual(stop_for([row],p,allow_old_size='5.5'),row)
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

    def test_continuous(self):
        env=dict(EMA_LIVE_PILOT='true',EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE',MAX_POSITIONS='2',EMA_XAU_LIVE_PILOT='true')
        state=dict(pilot_halted=True,sol_reentry_used=True,xau_reentry_used=True,pending=None,
                   positions={},pilot_attempted_markets=list(b.PILOT_MARKETS),
                   closed=[dict(reason='UNVERIFIED_SL_EMERGENCY_EXIT')])
        t=NS(env=env,ledger=NS(data=state))
        for market,symbol in b.PILOT_MARKETS.items():
            for _ in range(3):
                self.assertTrue(b.pilot_can_open(state,env,symbol))
                b.Transport.enforce_pilot(t,'privateMixPostV2MixOrderPlaceOrder',
                                          dict(symbol=market,tradeSide='open'),dict(kind='open'))
                state['positions'][symbol]=dict(market=market,entry_order='a',sl_unverified=True)
                self.assertFalse(b.pilot_can_open(state,env,symbol))
                state['positions'].clear()
        state['pending']=dict(kind='open')
        self.assertFalse(b.pilot_can_open(state,env,symbol))
        state['pending']=None
        for m in ('BTCUSDT','SOLUSDT'):
            state['positions'][b.PILOT_MARKETS[m]]=dict(market=m,entry_order='a')
        self.assertFalse(b.pilot_can_open(state,env,symbol))

    async def test_terminal_only(self):
        from unittest.mock import Mock
        a=dict(symbol='SOLUSDT',clientOid='x',tradeSide='open')
        snap=dict(orders=[],positions=[],protection=[],trigger=[],trailing=[])
        for status,qty,ok in [('filled','1',False),('live','0',False),('cancelled','1',False),('cancelled','0',True)]:
            detail=dict(a,state=status,baseVolume=qty)
            ex=NS(privateMixGetV2MixOrderDetail=AsyncMock(return_value=dict(code='00000',data=detail)))
            t=NS(ledger=NS(data=dict(pending=dict(kind='open',args=a,oid='x'),positions={})),ex=ex,commit=Mock())
            self.assertEqual(await b.Transport.clear_unfilled_entry(t,snap),ok)
            self.assertEqual(t.commit.called,ok)
