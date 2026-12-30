import unittest,sys,tempfile,os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock,Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.smart_grid import Grid, BTC, candidate, indicators, reconcile, enabled

class Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ex = Mock()
        ex.price_to_precision.side_effect=lambda s,x:str(x)
        ex.market.return_value=dict(contractSize=1,limits=dict(amount=dict(min=.0001),cost=dict(min=5)))
        ex.amount_to_precision.side_effect=lambda s,x:str(int(x*10000)/10000)
        conn = SimpleNamespace(paper=True,_exchange=ex,_private=AsyncMock())
        self.g=Grid(dict(leverage=20),conn,[],AsyncMock(),tmp.name+"/test.json")
        self.addCleanup(self.g.lock.close)
        self.g.init_book()
        self.b=self.g.book
        self.b.update(anchor=100000,step=500,last=100000)
        self.s=dict(regime="BOTH",rsi=50,bar=1)

    async def test_cap_and_hedge(self):
        for p in (99500,99000,98500,100500,101000):
            self.b["last"]=100000
            pick=candidate(self.b,self.s,p)
            await self.g.enter(*pick,p)
        self.assertEqual(len(self.b["legs"]),5)
        self.assertIsNone(candidate(self.b,self.s,101500))
        self.g.conn._private.assert_not_called()

    def test_filters(self):
        for regime in ("SHORT","PAUSE"):
            self.assertIsNone(candidate(self.b,dict(self.s,regime=regime),99500))
        self.assertIsNone(candidate(self.b,self.s,97000))
        self.b["last"]=99499
        self.assertIsNone(candidate(self.b,self.s,99490))

    async def test_stop_first(self):
        await self.g.enter(*candidate(self.b,self.s,99500),99500)
        await self.g.paper_exits(99000,98000,101000,50)
        self.assertLess(self.b["cash"],300)
        self.assertFalse(self.b["legs"])
        self.assertEqual(self.b["cooldown"],3650)

    async def test_profit(self):
        await self.g.enter(*candidate(self.b,self.s,100500),100500)
        await self.g.paper_exits(99250,99250,100000,0)
        self.assertGreater(self.b["cash"],300)

    def test_reconcile(self):
        legs={"long1":dict(side="long",qty="1",sl=10,tp=20)}
        pos=[dict(holdSide="long",total="1",symbol="BTCUSDT",posMode="hedge_mode")]
        plans=[dict(holdSide="long",planType=k+"_plan",triggerPrice=str(p),size="1") for k,p in (("loss",10),("profit",20))]
        self.assertEqual(reconcile(legs,pos,plans),legs)
        self.assertEqual(reconcile(legs,[],[]),{})
        with self.assertRaises(RuntimeError):
            reconcile(legs,pos,plans[:1])
        with self.assertRaises(RuntimeError):
            reconcile({},pos,[])

    def test_closed(self):
        def bars(t):
            return [[i*t,100,101,99,100] for i in range(401)]
        m,h=bars(900000),bars(3600000)[:101]
        now=360000000
        s=indicators(m,h,now)
        m[-1][4]=10000
        self.assertEqual(indicators(m,h,now),s)
        with self.assertRaises(ValueError):
            indicators(m[:-2],h,now)

    async def test_range_hedge_path(self):
        for p in (99500,100500):
            await self.g.paper_exits(p,p,p,0)
            await self.g.enter(*candidate(self.b,self.s,p),p)
            self.b["last"]=p
        self.assertEqual(set(self.b["legs"]),{"long1","short1"})

    async def test_five_levels_trend(self):
        self.s["regime"]="LONG"
        for p in (99500,99000,98500,98000,97500):
            await self.g.paper_exits(p,p,p,0)
            await self.g.enter(*candidate(self.b,self.s,p),p)
            self.b["last"]=p
        self.assertEqual(len(self.b["legs"]),5)
        self.assertIsNone(candidate(self.b,self.s,97000))
