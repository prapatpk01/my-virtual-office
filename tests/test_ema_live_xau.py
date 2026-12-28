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
from live_runtime import Runner,EntryConstraint,exchange_error_code

class Gold(unittest.IsolatedAsyncioTestCase):
    def test_qty_cap(self):
        import live_risk as lr
        q=lr.desired_qty('4000','3980','long','3999.9','4000')
        self.assertLessEqual(q*Decimal('4000'),Decimal('400'))
        self.assertLessEqual(lr.estimate(q,'4000','3980','long','3999.9','4000'),lr.TARGET)
        self.assertEqual(lr.HARD_CAP,Decimal('5'))
    def test_contract_entry_limits(self):
        c=dict(minTradeNum='0.01',sizeMultiplier='0.01',minTradeUSDT='5',maxMarketOrderQty='2',pricePlace='2',priceEndStep='5')
        for qty,entry,sl,reason in [
            ('.01','4000','3990','PASS'),('.001','4000','3990','BELOW_MIN_LOT'),
            ('.015','4000','3990','QTY_STEP_MISMATCH'),('3','4000','3990','ABOVE_MAX_MARKET_QTY'),
            ('.01','100','99','BELOW_MIN_NOTIONAL'),('.01','4000','3990.01','SL_TICK_MISMATCH')]:
            self.assertEqual(x.contract_entry_reason(c,qty,entry,sl),reason)
        self.assertEqual(x.contract_entry_reason({},'.01','4000','3990'),'CONTRACT_METADATA_INVALID')
    def test_ccxt_precision_error_before_mutation(self):
        class InvalidOrder(Exception):pass
        r=Runner.__new__(Runner)
        r.market=lambda s:dict(contractSize=1,limits=dict(amount=dict(min='.001')))
        r.t=SimpleNamespace(ex=SimpleNamespace(amount_to_precision=Mock(side_effect=InvalidOrder('not enough precision')),
              price_to_precision=Mock(side_effect=InvalidOrder('not enough precision'))),order=AsyncMock())
        with self.assertRaisesRegex(EntryConstraint,'BELOW_MIN_LOT'):r.amount(x.SYMBOL,'.0001')
        r.t.ex.amount_to_precision.assert_not_called()
        with self.assertRaisesRegex(EntryConstraint,'QTY_PRECISION_OR_ZERO'):r.amount(x.SYMBOL,'.01')
        with self.assertRaisesRegex(EntryConstraint,'PRICE_PRECISION'):r.price(x.SYMBOL,3990)
        r.t.order.assert_not_awaited()
        self.assertEqual(exchange_error_code(InvalidOrder('bitget {"code":"43001","msg":"secret"}')),'43001')
        self.assertEqual(exchange_error_code(InvalidOrder('secret')),'N/A')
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
    async def test_xau_precision_block_does_not_consume_attempt(self):
        import pandas as pd
        case=lifecycle.Lifecycle();case.setUp()
        try:
            r=case.runner;r.pilot=True;r.t.env={'EMA_XAU_LIVE_PILOT':'true','EMA_LIVE_PILOT':'true','EMA_LIVE_PILOT_SCOPE':'ALL_ELIGIBLE'}
            r.amount=Mock(side_effect=EntryConstraint('QTY_PRECISION_OR_ZERO'))
            r._frame=AsyncMock(return_value=None)
            r.t.ex.fetch_ticker.return_value=dict(last=100,bid=99.99,ask=100)
            fresh=snap();fresh['balance']=dict(equity=Decimal('2000'),cross_available=Decimal('1000'))
            r.t.snapshot.return_value=fresh
            cal=Mock();cal.known.return_value=True;cal.blackout.return_value=False
            candidate=dict(side=1,signal=100,sl=98,atr=1,room=1000,profile='XAU_V11_PAPER')
            when=pd.Timestamp('2026-12-28T10:00:30Z')
            with patch('live_xau.calendar',return_value=cal),patch('live_xau.xp.m15_profile',return_value=False),patch('live_xau.xp.evaluate',return_value=('CANDIDATE',candidate,None)),patch('live_xau.pd.Timestamp') as clock:
                clock.now.return_value=when
                with self.assertLogs('ema_xau_live',level='INFO') as logs:await x.scan(r,x.SYMBOL,fresh)
            self.assertTrue(any('QTY_PRECISION_OR_ZERO' in line for line in logs.output))
            r.t.order.assert_not_awaited();r.t.mutate.assert_not_awaited()
            self.assertIsNone(r.data['pending'])
            self.assertFalse(r.data.get('pilot_attempted_markets'))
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
