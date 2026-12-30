import unittest,sys,tempfile,os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock,Mock,patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.smart_grid_v11 import Grid, BTC, candidate, indicators, reconcile, enabled, arm, entry_check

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
        self.s=dict(regime="BOTH",rsi=40,bar=1)

    async def test_cap_and_hedge(self):
        for p in (99500,99000,98500,100500,101000):
            self.b["last"]=100000
            self.s["rsi"]=40 if p<100000 else 60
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
        self.s["rsi"]=60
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
        m=[[i*300000,100,101,99,100] for i in range(1201)]
        q,h=bars(900000),bars(3600000)[:101]
        now=360000000
        s=indicators(m,q,h,now)
        m[-1][4]=10000
        self.assertEqual(indicators(m,q,h,now),s)
        with self.assertRaises(ValueError):
            indicators(m[:-2],q,h,now)

    async def test_full_profit_before_opposite_level(self):
        await self.g.enter(*candidate(self.b,self.s,99500),99500)
        self.assertEqual(self.b["legs"]["long1"]["tp"],100250)
        await self.g.paper_exits(100500,100500,100500,0)
        self.assertFalse(self.b["legs"])
        self.assertEqual(self.b["closed"],1)

    async def test_stop_before_third_level(self):
        self.s["regime"]="LONG"
        for p in (99500,99000):
            await self.g.enter(*candidate(self.b,self.s,p),p)
            self.b["last"]=p
        await self.g.paper_exits(98500,98500,98500,1)
        self.assertEqual(set(self.b["legs"]),{"long2"})
        self.assertEqual(self.b["cooldown"],3601)

    async def test_short_risk_and_structure(self):
        self.s["rsi"]=60
        await self.g.enter(*candidate(self.b,self.s,100500),100500)
        v=self.b["legs"]["short1"]
        self.assertEqual((v["tp"],v["sl"]),(99750,101500))
        self.assertLessEqual(float(v["qty"])*(1000+100500*.0016),.9)
        self.g.signal=dict(micro="LONG",quarter="RANGE",ema=(3,2,1))
        await self.g.paper_exits(100600,100600,100600,1)
        self.assertTrue(self.b["legs"])
        self.g.signal["quarter"]="LONG"
        await self.g.paper_exits(100600,100600,100600,2)
        self.assertFalse(self.b["legs"])
        self.assertEqual(self.b["cooldown"],902)
        self.g.conn._private.assert_not_called()

    async def test_live_structure_mock(self):
        self.g.signal=dict(micro="SHORT",quarter="SHORT",ema=(1,2,3))
        self.b["legs"]={k:dict(side=side,qty=".001",sl=1) for k,side in
                        (("long1","long"),("long2","long"),("short1","short"))}
        self.g.conn.paper=False
        self.g.api=AsyncMock(return_value={"entrustedList":[]})
        self.g.submit=AsyncMock()
        self.assertTrue(await self.g.technical_close())
        self.g.submit.assert_awaited_once_with(BTC,self.b["structure_exit"],"exit","0.002",orderType="market")
        self.assertEqual(self.b["structure_exit"]["side"],"long")

    def test_bias(self):
        from trading.smart_grid_v11 import direction
        for h,q,m,x,r,expected in [
            ("LONG","RANGE","LONG",(3,2,1),45,"LONG"),
            ("SHORT","SHORT","SHORT",(1,2,3),60,"SHORT"),
            ("LONG","SHORT","LONG",(3,2,1),50,"PAUSE"),
            ("LONG","LONG","SHORT",(3,2,1),50,"PAUSE"),
            ("LONG","LONG","LONG",(3,1,2),50,"LONG"),
            ("LONG","LONG","LONG",(3,2,1),75,"PAUSE"),
            ("RANGE","RANGE","SHORT",(1,2,3),50,"PAUSE")]:
            self.assertEqual(direction(h,q,m,*x,r),expected)

    def test_confirmed_swings(self):
        from trading.smart_grid_v11 import dow,wilder
        prices=[10,11,14,11,9,12,16,14,11,13,14]
        rows=[[0,p,p+1,p-1,p] for p in prices]
        self.assertEqual(dow(rows[:-1]),"UNKNOWN")
        self.assertEqual(dow(rows),"LONG")
        self.assertEqual(dow([[0,0,30-r[3],30-r[2],30-r[4]] for r in rows]),"SHORT")
        self.assertEqual(wilder([1,2,3,4,6],4),3.375)

    def test_turns(self):
        from trading.smart_grid_v11 import setup
        up=("LONG","RANGE","LONG",3,2,1)
        down=("RANGE","SHORT","SHORT",1,2,3)
        self.assertEqual(setup(*up,18,24,1),("LONG","OS_REBOUND"))
        self.assertEqual(setup(*down,85,77,-1),("SHORT","OB_REJECTION"))
        self.assertEqual(setup(*up,30,36,1)[0],"LONG")
        self.assertEqual(setup(*down,70,63,-1)[0],"SHORT")
        self.assertEqual(setup(*up,22,14,-1)[0],"PAUSE")
        self.assertEqual(setup(*down,74,88,1)[0],"PAUSE")
        self.assertEqual(setup(*up,23,34,-1)[0],"PAUSE")
        self.assertEqual(setup("LONG","SHORT","LONG",3,2,1,20,25,1)[0],"PAUSE")
        self.assertEqual(setup(*down,20,25,1)[0],"PAUSE")
        self.assertEqual(setup(*up,90,82,-1)[0],"PAUSE")

    def test_turn_price_and_repeat(self):
        s=dict(self.s,trigger="OS_REBOUND",regime="LONG",rsi=22)
        self.b["last"]=99500
        self.assertIsNotNone(candidate(self.b,s,99500))
        self.assertIsNotNone(candidate(self.b,s,99600))
        self.assertIsNone(candidate(self.b,s,99650))
        self.b["turn_bar"]=1
        self.assertIsNone(candidate(self.b,s,99500))

    def test_adaptive_interval(self):
        self.g.signal = dict(regime="PAUSE")
        self.assertEqual(self.g.interval(100),60)
        self.g.signal = dict(regime="SHORT")
        self.assertEqual(self.g.interval(100),15)
        self.b["cooldown"]=200
        self.assertEqual(self.g.interval(100),60)
        self.b["legs"]["long1"]={"pending":True}
        self.assertEqual(self.g.interval(100),15)
        self.g.signal = dict(regime="PAUSE")
        self.assertEqual(self.g.interval(100),15)

    async def test_candle_cache(self):
        counts={"5m":0,"15m":0,"1h":0}
        async def fetch(sym,tf,limit):
            counts[tf]+=1
            step={"5m":300,"15m":900,"1h":3600}[tf]
            return [[i*step*1000,100,101,99,100] for i in range(now//step-100,now//step+1)]
        self.g.ex.fetch_ohlcv=fetch
        for offset in (0,15,60,299,300,600,900,3600):
            now=360000+offset
            await self.g.refresh(now)
        self.assertEqual(counts,{"5m":5,"15m":3,"1h":2})

    async def test_idle_to_turn_after_60_seconds(self):
        self.g.signal=dict(self.s,bar=300000,mid=100000,step=500,regime="LONG",
                           trigger="OS_REBOUND",rsi=24,hour="LONG",quarter="RANGE",
                           micro="LONG",ema=(3,2,1),atr=400)
        self.g.ex.fetch_ticker=AsyncMock(return_value={"last":99500})
        self.b["sample"]=541
        self.b["sample_limit"]=75
        await self.g.tick(602)
        self.assertIn("long1",self.b["legs"])

    def test_range_reachable_and_avoids_chasing(self):
        from trading.smart_grid_v11 import setup
        self.assertEqual(setup("RANGE","RANGE","RANGE",3,2,1,48,40,-1),("BOTH","RANGE_GRID"))
        self.assertEqual(setup("LONG","SHORT","RANGE",3,2,1,20,25,1)[0],"PAUSE")
        self.assertEqual(entry_check(self.b,dict(self.s,rsi=50),99500)[1],"WAIT_RANGE_RSI")
        self.assertEqual(candidate(self.b,dict(self.s,rsi=40),99500)[0],"long1")
        self.assertEqual(candidate(self.b,dict(self.s,rsi=60),100500)[0],"short1")

    def test_turn_with_ema55_disagreement(self):
        from trading.smart_grid_v11 import setup
        self.assertEqual(setup("SHORT","RANGE","RANGE",3,2,1,73,59,-1),("SHORT","OB_REJECTION"))
        self.assertEqual(setup("SHORT","RANGE","LONG",3,2,1,73,59,-1)[0],"PAUSE")

    def test_anchor_persistence_and_old_state_migration(self):
        s=dict(self.s,regime="SHORT",trigger="PULLBACK",mid=100000,step=500,bar=300000)
        self.b.update(model="M5_RSI_TURN",last=99999)
        arm(self.b,s,100000)
        self.assertEqual(self.b["last"],99999)
        arm(self.b,dict(s,mid=100100,bar=600000),100100)
        self.assertEqual(self.b["anchor"],100000)
        arm(self.b,dict(s,mid=100150,bar=2100000),100150)
        self.assertEqual(self.b["anchor"],100150)
        self.b["legs"]["short1"]={"side":"short"}
        arm(self.b,dict(s,regime="LONG",mid=101000,bar=2400000),101000)
        self.assertEqual(self.b["anchor"],100150)

    def test_first_entry_no_stale_cross(self):
        s=dict(self.s,regime="LONG",trigger="PULLBACK",mid=100000,step=500,bar=300000)
        arm(self.b,s,99490)
        self.b["last"]=99490
        self.assertEqual(candidate(self.b,s,99490)[0],"long1")
        self.b["first_entry_bar"]=s["bar"]
        self.assertIsNone(candidate(self.b,s,99490))

    async def test_small_size_reason_preserves_turn(self):
        self.g.signal=dict(self.s,bar=300000,mid=100000,step=500,regime="LONG",
                           trigger="OS_REBOUND",rsi=24,hour="LONG",quarter="RANGE",
                           micro="LONG",ema=(3,2,1),atr=400)
        self.g.ex.fetch_ticker=AsyncMock(return_value={"last":99500})
        self.g.ex.market.return_value["limits"]["amount"]["min"]=1
        self.b["sample"]=541
        self.b["sample_limit"]=75
        await self.g.tick(602)
        self.assertEqual(self.b["entry_reason"],"SIZE_BELOW_MINIMUM")
        self.assertNotIn("turn_bar",self.b)
        self.assertFalse(self.b["legs"])

    async def test_experiment_live_rejected_before_exchange_import(self):
        from trading.smart_grid_v11 import run
        with self.assertRaisesRegex(RuntimeError,"PAPER-only"):
            await run({"paper":False},None)
