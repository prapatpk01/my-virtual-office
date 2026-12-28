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
        env = patch.dict(os.environ,{"PAPER_TRADING":"false","SENTINEL_LIVE_ARMED":"true","BITGET_DEMO":"false"})
        env.start()
        self.addCleanup(env.stop)
        self.config = dict(exchange="bitget",paper=False,bitget_allow_live=True,bitget_demo=False,
                           futures=True,hedge_mode=True,margin_mode="cross",max_positions=2,
                           leverage=20,api_key="fake",api_secret="fake",api_passphrase="fake")
        self.conn = SimpleNamespace(paper=False,_exchange=SimpleNamespace(),_raw_symbol=lambda s:s,
                                    _private=AsyncMock(side_effect=TimeoutError()))
        self.path = Path(self.tmp.name)/"test.json"
        self.bot = Live(self.config,self.conn,[],AsyncMock(),self.path)
        self.addCleanup(self.bot.lock.close)

    def test_guards(self):
        self.assertTrue(enabled(self.config))
        for k,v in dict(paper=True,bitget_allow_live=False,api_key="",bitget_demo=True,max_positions=3,leverage=21).items():
            self.assertFalse(enabled(dict(self.config,**{k:v})))
        with patch.dict(os.environ,{"SENTINEL_LIVE_ARMED":"false"}):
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
