import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from bitget_live import review_xau_exit, pilot_can_open, PILOT_MARKETS

class Review(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env=dict(PAPER_TRADING='false',BITGET_LIVE_ARMED='true',BITGET_DEMO='false',
            EXCHANGE_ID='bitget',EMA_LIVE_PILOT='true',EMA_LIVE_PILOT_SCOPE='ALL_ELIGIBLE',EMA_XAU_LIVE_PILOT='true')
        self.snap={k:[] for k in ('positions','orders','protection','trigger','trailing')}
        row=dict(market='XAUUSDT',side='short',reason='UNVERIFIED_SL_EMERGENCY_EXIT',
            emergency_reason='SL_OR_FILL_INVALID',emergency_exit=True,entry_order='a',
            closed_at=1798456526,sl='3630.11',initial_qty='.09',exit_orders=[dict(id='b')])
        self.state=dict(pilot_halted=True,pilot_attempted_markets=['XAUUSDT'],pending=None,positions={},closed=[row])
        self.details=[dict(code='00000',data=dict(orderId=i,symbol='XAUUSDT',state='filled',tradeSide=a,
            posSide='short',marginCoin='USDT',baseVolume='.09',priceAvg=p)) for i,a,p in
            [('a','open','3604.1'),('b','close','3603.75')]]
        self.t=SimpleNamespace(env=self.env,ledger=SimpleNamespace(data=self.state,save=Mock()),
            ex=SimpleNamespace(privateMixGetV2MixOrderDetail=AsyncMock(side_effect=self.details)),
            snapshot=AsyncMock(return_value=self.snap))
    async def review(self):
        return await review_xau_exit(self.t,self.snap,dict(flat=True,readiness_ok=True))
    async def test_scoped_once(self):
        self.assertTrue(await self.review())
        for m,s in PILOT_MARKETS.items():
            self.assertTrue(pilot_can_open(self.state,self.env,s))
        self.state['pilot_halted']=True
        self.assertFalse(await self.review())
        self.assertFalse(pilot_can_open(self.state,self.env,PILOT_MARKETS['BTCUSDT']))
    async def test_partial(self):
        self.details[1]['data']['baseVolume']='.08'
        self.assertFalse(await self.review())
    async def test_new_exposure(self):
        self.t.snapshot.return_value=dict(self.snap,orders=[{}])
        self.assertFalse(await self.review())
    async def test_pending(self):
        self.state['pending']={'kind':'open'}
        self.assertFalse(await self.review())
    async def test_save_failure(self):
        self.t.ledger.save.side_effect=OSError()
        with self.assertRaises(OSError):await self.review()
        self.assertTrue(self.state['pilot_halted'])

    async def test_one_fresh_attempt(self):
        from bitget_live import Transport
        self.assertTrue(await self.review())
        t=Transport(self.t.ex,self.t.ledger,self.env)
        t.enforce_pilot('privateMixPostV2MixOrderPlaceOrder',dict(symbol='XAUUSDT',tradeSide='open'),dict(kind='open'))
        self.assertFalse(pilot_can_open(self.state,self.env,PILOT_MARKETS['XAUUSDT']))
    async def test_wrong_review(self):
        self.assertTrue(await self.review())
        self.state['reviewed_xau_exit']['exit']='other'
        self.assertFalse(pilot_can_open(self.state,self.env,PILOT_MARKETS['XAUUSDT']))
