import asyncio, os, tempfile, unittest, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.sentinel_live import Live, enabled, fills_summary

class Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ,{"PAPER_TRADING":"false"})
        env.start()
        self.addCleanup(env.stop)
        self.config = dict(exchange="bitget",paper=False,bitget_demo=False,
                           futures=True,hedge_mode=True,margin_mode="cross",max_positions=2,
                           leverage=20,api_key="fake",api_secret="fake",api_passphrase="fake")
        self.conn = SimpleNamespace(paper=False,_exchange=SimpleNamespace(),_raw_symbol=lambda s:s,
                                    _private=AsyncMock(side_effect=TimeoutError()))
        self.path = Path(self.tmp.name)/"test.json"
        self.bot = Live(self.config,self.conn,[],AsyncMock(),self.path)
        self.addCleanup(self.bot.lock.close)

    def test_guards(self):
        self.assertTrue(enabled(self.config))
        for k,v in dict(paper=True,api_key="",bitget_demo=True,max_positions=3,leverage=21).items():
            self.assertFalse(enabled(dict(self.config,**{k:v})))
        with patch.dict(os.environ,{"PAPER_TRADING":"true"}):
            self.assertFalse(enabled(self.config))

    def test_single_switch(self):
        old=dict(SENTINEL_LIVE_ARMED="false", BITGET_DEMO_TRADING="true",
                 BITGET_ALLOW_LIVE_TRADING="false", BITGET_READONLY_DIAGNOSTIC="true")
        for value in ("true","false","0","", "typo"):
            with patch.dict(os.environ,dict(old,PAPER_TRADING=value),clear=True):
                self.assertEqual(enabled(self.config),value=="false")
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(enabled(self.config))

    async def test_timeout_recovery(self):
        state = self.bot.book["TEST"] = dict(side="short",bar=1)
        with self.assertRaises(TimeoutError):
            await self.bot.submit("TEST",state,"entry","1",orderType="limit")
        self.bot.lock.close()
        recovered = Live(self.config,self.conn,[],AsyncMock(),self.path)
        self.addCleanup(recovered.lock.close)
        self.assertEqual(recovered.book["TEST"]["pending"],state["pending"])
        with self.assertRaises(TimeoutError):
            await recovered.settle("TEST",recovered.book["TEST"])
        self.assertEqual([c.args[1] for c in self.conn._private.await_args_list],["POST","GET"])

    async def test_entry_and_trim(self):
        state = self.bot.book["TEST"] = dict(side="long",bar=1,sl=95,tp1=107.5)
        for action,qty,px in (("entry","1","100"),("trim","0.5","108")):
            state["lock_target"]=100.75
            state["pending"]=dict(action=action,clientOid="oid",size=qty)
            self.bot.api=AsyncMock(side_effect=[dict(state="filled",orderId="123",clientOid="oid",baseVolume=qty),
                 dict(fillList=[dict(tradeId="one",orderId="123",baseVolume=qty,price=px)])])
            await self.bot.settle("TEST",state)
        self.assertEqual(state["entry"],100)
        self.assertEqual(state["qty"],"0.5")
        self.assertEqual(state["move"],100.75)
        self.assertTrue(state["tp1_hit"])

    def test_duplicate_fills(self):
        row=dict(tradeId="one",orderId="123",baseVolume="1",price="100")
        with self.assertRaises(ValueError):
            fills_summary([row,row],"123","2")

    async def test_missing_stop(self):
        self.bot.protection=AsyncMock(return_value=None)
        self.bot.close_position=AsyncMock()
        state=dict(side="short",qty="2",entry=100)
        row=dict(holdSide="short",total="2",openPriceAvg="100")
        await self.bot.manage("TEST",state,row)
        self.bot.close_position.assert_awaited_once()

    async def test_unknown_position(self):
        self.bot.close_position=AsyncMock()
        with self.assertRaises(RuntimeError):
            await self.bot.manage("TEST",dict(side="short",qty="2"),dict(holdSide="long"))
        self.bot.close_position.assert_not_awaited()

    async def test_raw_hedge_order_parameters(self):
        for side,expected in (("long","buy"),("short","sell")):
            for action in ("entry","exit"):
                state = self.bot.book["TEST"] = dict(side=side,bar=1)
                self.conn._private = AsyncMock(return_value={"code":"00000","data":{"orderId":"1"}})
                await self.bot.submit("TEST",state,action,"1",orderType="market")
                params = self.conn._private.await_args.args[2]
                self.assertEqual(params["side"],expected)
                self.assertEqual(params["tradeSide"],"open" if action=="entry" else "close")
                self.assertEqual(params["marginMode"],"crossed")

    async def test_paper_never_writes(self):
        with patch.dict(os.environ,{"PAPER_TRADING":"true"}):
            with self.assertRaises(RuntimeError):
                await self.bot.api("order/place-order","TEST",True)
        self.conn._private.assert_not_called()

    async def test_fixed_target_protection(self):
        pos=dict(side="long",sl=95,tp=110,qty="1")
        sl=dict(planType="loss_plan",holdSide="long",triggerPrice="95",size="1")
        tp=dict(planType="profit_plan",holdSide="long",triggerPrice="110",size="1")
        self.bot.plans=AsyncMock(return_value=[sl,tp])
        self.assertEqual(await self.bot.protection("TEST",pos),sl)
        self.bot.plans=AsyncMock(return_value=[sl])
        self.assertIsNone(await self.bot.protection("TEST",pos))

    async def test_classic_request_namespace(self):
        import ast
        path = Path(__file__).resolve().parents[1]/"app/trading/connectors/bitget_conn.py"
        fn = next(n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.AsyncFunctionDef) and n.name=="_private")
        scope = {}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),scope)
        request = AsyncMock(return_value={"code":"00000","data":[]})
        for method in ("GET","POST"):
            await scope["_private"](SimpleNamespace(_exchange=SimpleNamespace(request=request)),"v2/mix/position/all-position",method,{"productType":"USDT-FUTURES"})
            self.assertEqual(request.await_args.args[1],["private","mix"])
            self.assertEqual(request.await_args.args[2],method)

    async def test_credentials_mapped(self):
        from trading.sentinel_live import verify_access
        ex=SimpleNamespace(apiKey="fake",secret="fake",password="other",fetch_balance=AsyncMock(return_value={"USDT":{"free":0}}))
        with self.assertRaises(RuntimeError):
            await verify_access(ex,self.config)
        ex.fetch_balance.assert_not_awaited()
        ex.password="fake"
        await verify_access(ex,self.config)
        ex.fetch_balance.assert_awaited_once_with({"productType":"USDT-FUTURES"})

    def test_safe_status(self):
        from trading.sentinel_live import credential_status
        for value, status in [("abc","PRESENT"),(" abc","OUTER_WHITESPACE"),('"abc"',"QUOTED"),("abc\u200b","CONTROL_CHARACTER"),("*****","PLACEHOLDER")]:
            self.assertEqual(credential_status(value),status)


class KeyFormattingTests(unittest.TestCase):
    def test_mobile_paste(self):
        from trading.sentinel_live import clean_bitget_key
        for raw in ('\ufeff“Ab-12”\u200b', ' BITGET_API_KEY="Ab-12" ', "'Ab-12'", "Ab-12"):
            self.assertEqual(clean_bitget_key(raw), "Ab-12")
        self.assertEqual(clean_bitget_key('""'), "")
        self.assertEqual(clean_bitget_key("A b"), "A b")
