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

    async def test_sol_review_once(self):
        from unittest.mock import Mock
        row=dict(self.p,initial_qty='5.5',engine='FIB',opened_at=1798560920,closed_at=1798560936,
                 emergency_exit=True,emergency_reason='SL_NOT_VERIFIED',reason='UNVERIFIED_SL_EMERGENCY_EXIT',
                 entry_order='a',exit_orders=[dict(id='b')])
        state=dict(pilot_halted=True,pending=None,positions={},states={},pilot_attempted_markets=['SOLUSDT','XAUUSDT'],
            reviewed_xau_exit=dict(entry='x',exit='y'),closed=[dict(row,market='XAUUSDT',entry_order='x',exit_orders=[dict(id='y')]),row])
        env=dict(PAPER_TRADING='false',BITGET_LIVE_ARMED='true',BITGET_DEMO='false',EXCHANGE_ID='bitget',
                 EMA_LIVE_PILOT='true',EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE')
        snap=dict(positions=[],orders=[],trigger=[],trailing=[],protection=[])
        def detail(args):
            a=args['orderId']=='a'
            return dict(code='00000',data=dict(args,state='filled',tradeSide='open' if a else 'close',posSide='short',
                marginCoin='USDT',baseVolume='5.5',priceAvg='59.351' if a else '59.331',presetStopLossPrice='59.785'))
        plan=dict(self.row,cTime='1798560923000')
        ex=NS(privateMixGetV2MixOrderDetail=AsyncMock(side_effect=detail),
              privateMixGetV2MixOrderOrdersPlanHistory=AsyncMock(return_value=dict(code='00000',data=dict(entrustedList=[plan]))))
        t=NS(ledger=NS(data=state,save=Mock()),env=env,ex=ex,snapshot=AsyncMock(return_value=snap))
        ready=dict(flat=True,readiness_ok=True)
        self.assertFalse(await b.review_sol_exit(t,snap,ready))
        plan['planStatus']='cancelled'
        self.assertFalse(await b.review_sol_exit(t,dict(snap,orders=[1]),ready))
        self.assertTrue(await b.review_sol_exit(t,snap,ready))
        self.assertTrue(b.pilot_can_open(state,env,b.PILOT_MARKETS['SOLUSDT']))
        state['sol_reentry_used']=True
        self.assertFalse(b.pilot_can_open(state,env,b.PILOT_MARKETS['SOLUSDT']))
        state['pilot_halted']=True
        self.assertFalse(await b.review_sol_exit(t,snap,ready))
        t.ledger.save.assert_called_once()
