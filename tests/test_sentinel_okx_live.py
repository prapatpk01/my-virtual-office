import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, AsyncMock

from trading.sentinel_okx_live import OKXLive, OKXConnector, enabled, ack

SYMBOL="BTC/USDT:USDT"
CONFIG=dict(exchange="okx",paper=False,futures=True,hedge_mode=True,margin_mode="cross",
            max_positions=2,leverage=20,api_key="test",api_secret="test",api_passphrase="test")
ARMS={"PAPER_TRADING":"false"}

def ok(data):
    return {"code":"0","data":data}

class Exchange:
    def __init__(self):
        self.posts=[]
        self.pos=[]
        self.algos=[]
        self.detail={}
        self.fills=[]
    def market(self,s):
        return {"id":"BTC-USDT-SWAP","contractSize":.01}
    def amount_to_precision(self,s,n):
        return str(int(n))
    def price_to_precision(self,s,n):
        return str(n)
    async def private_get_account_positions(self,p):
        return ok(self.pos)
    async def private_get_trade_orders_algo_pending(self,p):
        return ok([a for a in self.algos if a["ordType"]==p["ordType"]])
    async def private_post_trade_order(self,p):
        self.posts.append(p)
        return ok([{"sCode":"0","clOrdId":p["clOrdId"],"ordId":"1"}])
    async def private_get_trade_order(self,p):
        return ok([self.detail])
    async def private_get_trade_fills(self,p):
        return ok(self.fills)
    async def private_post_trade_amend_algos(self,p):
        self.posts.append(p)
        return ok([{"sCode":"0","algoId":p["algoId"]}])

class Tests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.dir=tempfile.TemporaryDirectory()
        self.ex=Exchange()
        self.notify=AsyncMock()
        self.strategy=SimpleNamespace(symbol=SYMBOL,restore_quant_position=lambda s:None,
                                      tick_open_position=lambda mark:SimpleNamespace(action="hold",new_sl=None))
        self.live=OKXLive(CONFIG,OKXConnector(self.ex),[self.strategy],self.notify,Path(self.dir.name)/"book.json")

    def tearDown(self):
        self.live.lock.close()
        self.dir.cleanup()

    def test_guard(self):
        with patch.dict(os.environ,ARMS,clear=True):
            self.assertTrue(enabled(CONFIG))
            self.assertFalse(enabled(dict(CONFIG,paper=True)))
            self.assertFalse(enabled(dict(CONFIG,exchange="bitget")))
        with patch.dict(os.environ,{},clear=True):
            self.assertFalse(enabled(CONFIG))

    def test_ack_reject(self):
        with self.assertRaises(RuntimeError):
            ack(ok([{"sCode":"51008"}]))

    async def test_no_write_disarmed(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(RuntimeError):
                await self.live.submit(SYMBOL,{"side":"long"},"entry","0.02",price="100",presetStopLossPrice="90")
        self.assertEqual(self.ex.posts,[])

    async def test_entry_long_and_short(self):
        with patch.dict(os.environ,ARMS,clear=True):
            for side,entry_side in (("long","buy"),("short","sell")):
                state={"side":side,"bar":1}
                self.live.book[SYMBOL]=state
                await self.live.submit(SYMBOL,state,"entry","0.02",price="100",presetStopLossPrice="90",presetStopSurplusPrice="115")
                body=self.ex.posts[-1]
                self.assertEqual((body["side"],body["posSide"],body["ordType"],body["sz"]),(entry_side,side,"fok","2"))
                self.assertEqual(body["attachAlgoOrds"][0]["slOrdPx"],"-1")
                self.assertEqual(state["pending"]["clientOid"],body["clOrdId"])
                self.assertIn("algo_client_id",state)

    async def test_close_direction(self):
        with patch.dict(os.environ,ARMS,clear=True):
            for side,close_side in (("long","sell"),("short","buy")):
                await self.live.submit(SYMBOL,{"side":side},"exit","0.02")
                self.assertEqual(self.ex.posts[-1]["side"],close_side)
                self.assertEqual(self.ex.posts[-1]["posSide"],side)

    async def test_fill_reconciliation(self):
        with patch.dict(os.environ,ARMS,clear=True):
            state={"side":"long","bar":1,"sl":90.0}
            self.live.book[SYMBOL]=state
            await self.live.submit(SYMBOL,state,"entry","0.02",price="100",presetStopLossPrice="90")
            oid=state["pending"]["clientOid"]
            self.ex.detail={"clOrdId":oid,"instId":"BTC-USDT-SWAP","posSide":"long","state":"filled","ordId":"1","accFillSz":"2"}
            self.ex.fills=[{"tradeId":"a","ordId":"1","instId":"BTC-USDT-SWAP","posSide":"long","fillSz":"1","fillPx":"99"},
                           {"tradeId":"b","ordId":"1","instId":"BTC-USDT-SWAP","posSide":"long","fillSz":"1","fillPx":"100"}]
            await self.live.settle(SYMBOL,state)
            self.assertEqual(state["entry"],99.5)
            self.assertEqual(state["qty"],"0.02")
            self.assertNotIn("pending",state)

    async def test_submit_uncertain_journal_persisted(self):
        self.ex.private_post_trade_order=AsyncMock(side_effect=TimeoutError)
        with patch.dict(os.environ,ARMS,clear=True):
            state={"side":"long","bar":1}
            self.live.book[SYMBOL]=state
            with self.assertRaises(TimeoutError):
                await self.live.submit(SYMBOL,state,"entry","0.02",price="100",presetStopLossPrice="90")
            self.assertIn("pending",state)
            with self.assertRaises(ValueError):
                await self.live.submit(SYMBOL,state,"entry","0.02",price="100",presetStopLossPrice="90")
            self.assertEqual(self.ex.private_post_trade_order.await_count,1)

    async def test_position_contracts_and_foreign_hedge(self):
        self.ex.pos=[dict(instId="BTC-USDT-SWAP",posSide="long",pos="2",avgPx="100",markPx="110",mgnMode="cross",posId="42",lever="20")]
        self.assertEqual((await self.live.positions())["BTC-USDT-SWAP"]["total"],"0.02")
        self.ex.pos.append(dict(self.ex.pos[0],posSide="short"))
        with self.assertRaises(ValueError):
            await self.live.positions()

    async def test_protection_owner(self):
        self.ex.algos=[dict(ordType="conditional",algoClOrdId="mine",instId="BTC-USDT-SWAP",
                           posSide="long",side="sell",tdMode="cross",algoId="A",slTriggerPx="90",slTriggerPxType="mark",slOrdPx="-1",sz="2")]
        self.assertTrue(await self.live.owned_protection(SYMBOL,{"side":"long","algo_client_id":"mine"}))
        self.assertIsNone(await self.live.owned_protection(SYMBOL,{"side":"long","algo_client_id":"theirs"}))

    async def test_amend_has_durable_intent(self):
        with patch.dict(os.environ,ARMS,clear=True):
            state={"side":"long","qty":"0.01","resize":True}
            self.live.book[SYMBOL]=state
            await self.live.amend_stop(SYMBOL,state,{"algoId":"A"},101)
            self.assertEqual(self.ex.posts[-1]["newSz"],"1")
            self.assertEqual(state["amend_pending"]["sl"],"101")
            self.assertEqual(self.ex.posts[-1]["cxlOnFail"],False)

    def test_lower_leverage_within_cap(self):
        self.assertEqual(self.live.leverage_for(dict(marginMode="crossed",posMode="hedge_mode",crossedMarginLeverage=3)),3)
        with self.assertRaises(RuntimeError):
            self.live.leverage_for(dict(marginMode="crossed",posMode="hedge_mode",crossedMarginLeverage=21))

    def test_single_switch(self):
        for value in ("true", "", "0", "no", "typo"):
            with patch.dict(os.environ, {"PAPER_TRADING":value,"OKX_ALLOW_LIVE_TRADING":"true","SENTINEL_LIVE_ARMED":"true"}, clear=True):
                self.assertFalse(enabled(CONFIG))
        with patch.dict(os.environ, {"PAPER_TRADING":"false","OKX_ALLOW_LIVE_TRADING":"false","SENTINEL_LIVE_ARMED":"false"},clear=True):
            self.assertTrue(enabled(CONFIG))
            self.assertFalse(enabled(dict(CONFIG,api_key="")))
