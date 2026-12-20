import tempfile
import unittest
from pathlib import Path

from ema_hybrid_bot.bitget_demo import Blocked, Rehearsal, demo_client, guard_request


def ok(data):
    return {"code": "00000", "data": data}


class Venue:
    def __init__(self):
        self.size = 0
        self.posted = []
        self.details = {}
        self.stop = "99"
        self.silent_after_acceptance = False
        self.mark = "100"
        self.side = "long"
        self.pos_mode = "hedge_mode"

    async def publicMixGetV2MixMarketContracts(self, params):
        return ok([{"symbol": "BTCUSDT", "symbolStatus": "normal", "symbolType": "perpetual",
                    "supportMarginCoins": ["USDT"], "minTradeNum": "0.01",
                    "sizeMultiplier": "0.01", "priceEndStep": "1", "pricePlace": "2",
                    "maxMarketOrderQty": "100", "minTradeUSDT": "5"}])

    async def publicMixGetV2MixMarketTicker(self, params):
        return ok([{"symbol": "BTCUSDT", "lastPr": self.mark}])

    async def privateMixGetV2MixAccountAccount(self, params):
        return ok({"posMode": self.pos_mode, "marginMode": "crossed", "crossedMarginLeverage": "20"})

    async def privateMixGetV2MixPositionAllPosition(self, params):
        return ok([{"symbol": "BTCUSDT", "holdSide": self.side, "posMode": "hedge_mode",
                    "total": f"{self.size / 100:.2f}", "stopLossId": "native-sl",
                    "takeProfitId": "native-tp"}] if self.size else [])

    async def privateMixGetV2MixOrderOrdersPending(self, params):
        return ok({"entrustedList": None})

    async def privateMixGetV2MixOrderOrdersPlanPending(self, params):
        def plan(kind, order_id, price):
            return {"symbol": "BTCUSDT", "posSide": self.side, "planType": kind,
                    "orderId": order_id, "triggerPrice": price}
        return ok({"entrustedList": [plan("pos_loss", "native-sl", self.stop),
                   plan("pos_profit", "native-tp", "102" if self.side == "long" else "98")]
                   if self.size and params["planType"] == "profit_loss" else []})

    async def privateMixPostV2MixOrderPlaceOrder(self, params):
        self.posted.append(params)
        qty = round(float(params["size"]) * 100)
        opening = params["tradeSide"] == "open"
        assert params["side"] == ("buy" if self.side == "long" else "sell")
        assert "reduceOnly" not in params
        if opening:
            assert "presetStopLossPrice" in params and "presetStopSurplusPrice" in params
        self.size += qty if opening else -qty
        oid = params["clientOid"]
        self.details[oid] = {"clientOid": oid, "orderId": f"id-{len(self.posted)}",
                             "symbol": "BTCUSDT", "posSide": self.side, "posMode": "hedge_mode",
                             "state": "filled", "baseVolume": params["size"], "priceAvg": "100"}
        if self.silent_after_acceptance:
            raise TimeoutError("test connection lost")
        return ok(self.details[oid])

    async def privateMixGetV2MixOrderDetail(self, params):
        return ok(self.details[params["clientOid"]])

    async def privateMixPostV2MixOrderModifyTpslOrder(self, params):
        self.posted.append(params)
        assert params["orderId"] == "native-sl" and params["size"] == ""
        self.stop = params["triggerPrice"]
        return ok({"orderId": "native-sl"})


class TestDemo(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.ema-bitget-demo.json"
        self.venue = Venue()

    def executor(self):
        return Rehearsal(self.venue, self.path)

    async def open(self, side="long"):
        return await self.executor().start("BTCUSDT", side, "0.10",
            "99" if side == "long" else "101", "102" if side == "long" else "98", "crossed", 20)

    async def test_restart_after_entry_and_tp1_then_lock_and_exit(self):
        self.assertFalse((await self.open())["filled"])
        self.assertEqual((await self.executor().status())["risk"], "1")
        self.venue.mark = "101.50"
        await self.executor().advance("trim")
        self.assertEqual((await self.executor().status())["remaining"], "0.03")
        with self.assertRaises(Blocked):
            await self.executor().advance("trim")
        await self.executor().advance("lock")
        resumed = await self.executor().status()
        self.assertEqual(resumed["risk"], "1")
        self.assertEqual(resumed["stop"]["triggerPrice"], "100.15")
        await self.executor().advance("exit")
        self.assertEqual((await self.executor().status())["status"], "flat")
        self.assertEqual(len(self.venue.posted), 4)

    async def test_lost_response_never_submits_twice(self):
        self.venue.silent_after_acceptance = True
        with self.assertRaises(Blocked):
            await self.open()
        with self.assertRaises(Blocked):
            await self.open()
        self.assertEqual(len(self.venue.posted), 1)
        self.assertEqual((await self.executor().status())["status"], "protected")

    async def test_short_uses_sell_on_hedge_close(self):
        self.venue.side, self.venue.stop = "short", "101"
        await self.open("short")
        await self.executor().advance("exit")
        self.assertEqual([p["side"] for p in self.venue.posted], ["sell", "sell"])

    async def test_unknown_or_changed_stop_blocks_write(self):
        await self.open()
        await self.executor().status()
        self.venue.stop = "98"
        with self.assertRaises(Blocked):
            await self.executor().advance("trim")
        self.assertEqual(len(self.venue.posted), 1)

    async def test_position_mode_mismatch_and_precision_fail_closed(self):
        self.venue.pos_mode = "one_way_mode"
        with self.assertRaises(Blocked):
            await self.open()
        self.assertEqual(self.venue.posted, [])
        self.assertFalse(self.path.exists())

    async def test_incomplete_venue_fill_blocks_write(self):
        await self.open()
        next(iter(self.venue.details.values()))["state"] = "partially_filled"
        with self.assertRaises(Blocked):
            await self.executor().advance("trim")
        self.assertEqual(len(self.venue.posted), 1)

    def test_demo_host_routes_and_credentials_are_gated(self):
        base = "https://api.bitget.com/api/v2/mix/order/place-order"
        with self.assertRaises(Blocked):
            guard_request(base, "POST", {})
        with self.assertRaises(Blocked):
            guard_request(base.replace("api.bitget.com", "bitget.com"), "POST", {"paptrading": "1"})
        with self.assertRaises(Blocked):
            guard_request(base.replace("place-order", "cancel-order"), "POST", {"paptrading": "1"})
        guard_request(base, "POST", {"paptrading": "1"})
        with self.assertRaises(Blocked):
            demo_client({"PAPER_TRADING":"true", "EMA_BITGET_DEMO_EXECUTION":"yes",
                         "BITGET_API_KEY":"real-credential"})
        with self.assertRaises(Blocked):
            demo_client({"PAPER_TRADING":"true", "EMA_BITGET_DEMO_EXECUTION":"yes",
                         "BITGET_API_KEY":"same", "EMA_BITGET_DEMO_API_KEY":"same",
                         "EMA_BITGET_DEMO_API_SECRET":"sample", "EMA_BITGET_DEMO_API_PASSPHRASE":"sample"})


if __name__ == "__main__":
    unittest.main()
