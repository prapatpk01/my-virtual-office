"""XAU pilot isolated mocks, no exchange requests."""
import sys,unittest,time
from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock,Mock,patch
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'hma_bot'))
sys.path.insert(0,str(root/'ema_hybrid_bot'))
import live_xau as x
import test_ema_live_lifecycle as lifecycle
from test_ema_live_lifecycle import position,snap

class Gold(unittest.IsolatedAsyncioTestCase):
    def test_qty_cap(self):
        q,cap=x.planned_qty('200','4000','20','.15')
        self.assertLessEqual(q*Decimal('4000'),Decimal('400'))
        self.assertLessEqual(q*Decimal('20')*Decimal('1.15'),cap)
        self.assertEqual(cap,Decimal('.5'))
    async def test_contract_unknown_no_trade(self):
        t=SimpleNamespace(ex=SimpleNamespace(publicMixGetV2MixMarketContracts=AsyncMock(return_value={'code':'00000','data':[{'symbol':'XAUUSDT','symbolStatus':'restrictedAPI','minLever':'1','maxLever':'50'}]})))
        self.assertFalse(await x.market_allowed(SimpleNamespace(t=t)))
    async def test_scan_disabled_no_order(self):
        r=SimpleNamespace(pilot=True,t=SimpleNamespace(env={'EMA_XAU_LIVE_PILOT':'false','EMA_LIVE_PILOT':'true','EMA_LIVE_PILOT_SCOPE':'ALL_ELIGIBLE'},order=AsyncMock()),data={'positions':{},'closed':[],'pending':None,'states':{}})
        await x.scan(r,x.SYMBOL,{})
        r.t.order.assert_not_awaited()
    async def test_full_entry_with_verified_stop_mock(self):
        import pandas as pd
        from bitget_live import pilot_symbols
        case=lifecycle.Lifecycle();case.setUp()
        try:
            r=case.runner;r.pilot=True;r.t.env={'EMA_XAU_LIVE_PILOT':'true','EMA_LIVE_PILOT':'true','EMA_LIVE_PILOT_SCOPE':'ALL_ELIGIBLE'}
            r.amount=lambda s,q:Decimal(str(q)).quantize(Decimal('.1'),rounding='ROUND_DOWN');r._frame=AsyncMock(return_value=None);r.market=lambda s:{'id':'XAUUSDT'}
            r.t.ex.fetch_ticker.return_value=dict(last=100,bid=99.99,ask=100)
            r.t.permissions=AsyncMock(return_value=dict(order_write=True,position_write=True,withdrawal_write=False))
            r.t.account=AsyncMock(return_value={});r.t.check_account=Mock()
            r.t.order.return_value=(Decimal('0.1'),Decimal('100'),'entry')
            fresh=snap();fresh['balance']=dict(equity=Decimal('2000'),cross_available=Decimal('1000'))
            p=dict(position(),market='XAUUSDT',qty='0.1',sl='98')
            r.t.snapshot.side_effect=[fresh,snap(p)]
            cal=Mock();cal.known.return_value=True;cal.blackout.return_value=False
            candidate=dict(side=1,signal=100,sl=98,atr=1,room=1000,profile='XAU_V11_PAPER')
            when=pd.Timestamp('2026-12-28T10:00:30Z')
            with patch('live_xau.calendar',return_value=cal),patch('live_xau.xp.m15_profile',return_value=False),patch('live_xau.xp.evaluate',return_value=('CANDIDATE',candidate,None)),patch('live_xau.market_allowed',new=AsyncMock(return_value=True)),patch('live_xau.pd.Timestamp') as clock:
                clock.now.return_value=when
                await x.scan(r,x.SYMBOL,fresh)
            self.assertEqual(r.data['positions'][x.SYMBOL]['tp2'],102.7);self.assertTrue(r.data['positions'][x.SYMBOL]['single_tp'])
            r.t.order.assert_awaited_once()
        finally:case.tearDown()
    async def test_single_tp_close_full_both_directions(self):
        for side,d in [('long',1),('short',-1)]:
            case=lifecycle.Lifecycle();case.setUp()
            try:
                r=case.runner;p=dict(position(side),market='XAUUSDT',engine=x.ENGINE,tp2=100+d*2.7,trimmed=True,opened_at=int(time.time()))
                r.data['positions'][x.SYMBOL]=p;r.t.ex.fetch_ticker.return_value=dict(last=100+d*3,bid=100+d*3-.01,ask=100+d*3+.01)
                r.t.snapshot.side_effect=[snap(p),snap()]
                r.t.order.return_value=(Decimal('10'),Decimal(str(100+d*3)),'id')
                with patch('live_xau.calendar',return_value=Mock()):await r.manage(x.SYMBOL,p,snap(p))
                self.assertEqual(r.t.order.call_args.args[3],Decimal('10'));self.assertEqual(r.data['closed'][-1]['reason'],'TP_SINGLE')
                r.t.mutate.assert_not_awaited()
            finally:case.tearDown()

if __name__=='__main__':unittest.main()
