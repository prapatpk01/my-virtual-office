"""Mock exchange lifecycle: no network, no real order."""
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import AsyncMock, Mock
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'hma_bot'))
sys.path.insert(0,str(root/'ema_hybrid_bot'))
from bitget_live import Ledger
from live_runtime import Runner
from live_protection import stop_for

S='BTC/USDT:USDT'

def position(side='long'):
    d=1 if side=='long' else -1
    return dict(market='BTCUSDT',side=side,qty='10',initial_qty='10',entry='100',
                sl=str(100-d*2),risk='2',tp1=100+d*2.44,tp2=100+d*3.36,
                trimmed=False,exit_orders=[])

def snap(p=None, *, stop_size=None, stop_price=None, plan_type='loss_plan'):
    if p is None:return dict(positions=[],protection=[],orders=[],trigger=[],trailing=[])
    return dict(positions=[dict(symbol=p['market'],holdSide=p['side'],marginCoin='usdt',
                               total=p['qty'],marginMode='crossed',posMode='hedge_mode',leverage='20')],
                protection=[dict(symbol=p['market'],posSide=p['side'],marginCoin='usdt',planType=plan_type,
                                 triggerPrice=stop_price or p['sl'],executePrice='0',triggerType='mark_price',
                                 planStatus='not_trigger',orderId='stop-id',size=stop_size or p['qty'])],
                orders=[],trigger=[],trailing=[])

class Lifecycle(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.ledger=Ledger(self.tmp.name)
        self.runner=Runner.__new__(Runner)
        self.runner.data=self.ledger.data
        self.runner.t=Mock()
        self.runner.t.ledger=self.ledger
        self.runner.t.commit=Mock(side_effect=self.commit)
        self.runner.t.confirmed_fill_metadata=Mock(return_value={'fee':'-.1','totalProfits':'1'})
        self.runner.t.order=AsyncMock()
        self.runner.t.mutate=AsyncMock(side_effect=self.mutate)
        self.runner.t.ex.fetch_ticker=AsyncMock()
        self.runner.t.snapshot=AsyncMock()
        self.runner.amount=lambda s,x:Decimal(str(x))
        self.runner.price=lambda s,x:Decimal(str(x))
    def tearDown(self):
        self.ledger.close(); self.tmp.cleanup()
    def commit(self):
        self.ledger.data['pending']=None;self.ledger.save()
    async def mutate(self,method,args,intent):
        self.ledger.data['pending']=dict(intent,args=args,method=method);self.ledger.save()
    def test_documented_pos_side(self):
        p=position(); self.assertEqual(stop_for(snap(p)['protection'],p)['orderId'],'stop-id')
        rows=snap(p)['protection'];rows[0]['holdSide']='short'
        with self.assertRaises(ValueError):stop_for(rows,p)
    def test_missing_unsafe_or_wrong_stop(self):
        p=position()
        for key,value in [('planStatus','triggered'),('executePrice','99'),('size','1'),('posSide','short'),('triggerType','unknown')]:
            rows=snap(p)['protection'];rows[0][key]=value
            with self.assertRaises(ValueError,msg=key):stop_for(rows,p)
    def test_blank_execution_fields(self):
        p=position();rows=snap(p)['protection'];rows[0]['executePrice']=''
        with self.assertRaises(ValueError):stop_for(rows,p)
        rows[0]['orderType']='market';self.assertEqual(stop_for(rows,p)['orderId'],'stop-id')
    async def test_tp1_then_tp2_both_directions(self):
        for side,d in [('long',1),('short',-1)]:
            p=position(side);self.ledger.data['positions'][S]=p
            rem=dict(p,qty='3.0')
            lock=str(Decimal('100')+d*Decimal('.30'))
            self.runner.t.ex.fetch_ticker.return_value=dict(last=100+d*2.6,bid=100+d*2.6-.01,ask=100+d*2.6+.01)
            self.runner.t.snapshot.side_effect=[snap(p),snap(rem,stop_size='10'),snap(rem,stop_price=lock)]
            self.runner.t.order.return_value=(Decimal('7.0'),Decimal('102.6' if d==1 else '97.4'),'trim')
            await self.runner.manage(S,p,snap(p))
            self.assertEqual(p['qty'],'3.0');self.assertEqual(Decimal(p['sl']),Decimal(lock))
            self.assertTrue(p['trimmed']);self.assertFalse(p['needs_lock'])
            self.assertIsNone(self.ledger.data['pending'])
            self.assertEqual(self.runner.t.mutate.call_args.args[1]['size'],'3.0')
            self.assertEqual(self.runner.t.order.call_args.args[3],Decimal('7.0'))
            self.runner.t.ex.fetch_ticker.return_value=dict(last=100+d*3.6,bid=100+d*3.6-.01,ask=100+d*3.6+.01)
            self.runner.t.snapshot.side_effect=[snap(p),snap()]
            self.runner.t.order.return_value=(Decimal('3'),Decimal('103.6' if d==1 else '96.4'),'runner')
            await self.runner.manage(S,p,snap(p))
            self.assertNotIn(S,self.ledger.data['positions'])
            self.assertEqual(self.ledger.data['closed'][-1]['reason'],'TP2')
            self.assertEqual(self.runner.t.order.call_args.args[3],Decimal('3'))
    async def test_restart_lock_confirmation_no_write(self):
        p=dict(position(),qty='3',trimmed=True,needs_lock=True,pretrim_qty='10')
        self.ledger.data['positions'][S]=p
        self.ledger.data['pending']=dict(kind='lock',symbol=S,target='100.30',stop_id='stop-id')
        self.ledger.save()
        self.ledger.close();self.ledger=Ledger(self.tmp.name)
        self.runner.data=self.ledger.data;self.runner.t.ledger=self.ledger
        p=self.ledger.data['positions'][S]
        with self.assertRaises(ValueError):self.runner.confirm_lock(snap(p))
        self.assertIsNotNone(self.ledger.data['pending'])
        self.runner.confirm_lock(snap(p,stop_price='100.30'))
        self.assertIsNone(self.ledger.data['pending'])
        self.assertFalse(p['needs_lock']);self.assertEqual(p['sl'],'100.30')
        self.runner.t.mutate.assert_not_awaited()
        self.runner.t.order.assert_not_awaited()
    async def test_pilot_emergency_exit_owned_leg(self):
        self.runner.pilot=True
        p=dict(position(),emergency_exit=True)
        self.ledger.data['positions'][S]=p
        exposed=snap(p);exposed['protection']=[]
        self.runner.t.snapshot.side_effect=[exposed,snap()]
        self.runner.t.order.return_value=(Decimal('10'),Decimal('99'),'emergency')
        await self.runner.manage(S,p,exposed)
        self.assertNotIn(S,self.ledger.data['positions'])
        self.assertEqual(self.ledger.data['closed'][-1]['reason'],'UNVERIFIED_SL_EMERGENCY_EXIT')
        self.runner.t.order.assert_awaited_once()
    async def test_risk_cap_emergency_with_second_owned_protected_leg(self):
        self.runner.pilot=True
        a=dict(position(),market='XAUUSDT',emergency_exit=True,emergency_reason='RISK_CAP_AFTER_FILL')
        b=position();gold='XAU/USDT:USDT'
        self.ledger.data['positions'].update({gold:a,S:b})
        both=snap(a);both['protection']=snap(b)['protection'];both['positions']+=snap(b)['positions']
        self.runner.t.snapshot.side_effect=[both,snap(b)]
        self.runner.t.order.return_value=(Decimal('10'),Decimal('99'),'emergency')
        await self.runner.emergency_close(gold,a)
        self.assertIn(S,self.ledger.data['positions']);self.assertNotIn(gold,self.ledger.data['positions'])
        self.assertEqual(self.ledger.data['closed'][-1]['reason'],'RISK_CAP_EMERGENCY_EXIT')
        self.assertEqual(self.runner.t.order.call_args.args[0],'XAUUSDT')
    async def test_pilot_emergency_foreign_block(self):
        self.runner.pilot=True
        p=dict(position(),emergency_exit=True);self.ledger.data['positions'][S]=p
        exposed=snap(p);exposed['protection']=[];exposed['orders']=[{'id':'foreign'}]
        self.runner.t.snapshot.return_value=exposed
        with self.assertRaises(RuntimeError):await self.runner.manage(S,p,exposed)
        self.runner.t.order.assert_not_awaited()
    async def test_foreign_orders_block_close(self):
        p=position();self.ledger.data['positions'][S]=p
        self.runner.t.ex.fetch_ticker.return_value=dict(last=103,bid=102.99,ask=103.01)
        bad=snap(p);bad['orders']=[{'id':'foreign'}]
        self.runner.t.snapshot.return_value=bad
        with self.assertRaises(ValueError):await self.runner.manage(S,p,snap(p))
        self.runner.t.order.assert_not_awaited()

if __name__=='__main__':unittest.main()
