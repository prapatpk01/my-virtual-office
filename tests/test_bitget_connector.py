"""Unit tests for Bitget Classic hedge-mode order semantics.

These tests cover the non-obvious Classic V2 side/tradeSide contract and guard regressions.
"""
import os
import sys
import unittest
from types import SimpleNamespace

APP_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app"))
if APP_ROOT not in sys.path:
    sys.path.insert(0, APP_ROOT)

from trading.connectors.bitget_conn import BitgetConnector


class BitgetHedgeOrderMappingTests(unittest.TestCase):
    def test_open_long(self):
        self.assertEqual(BitgetConnector._map_hedge_order("buy", "long"), ("buy", "open"))

    def test_close_long(self):
        self.assertEqual(BitgetConnector._map_hedge_order("sell", "long"), ("buy", "close"))

    def test_open_short(self):
        self.assertEqual(BitgetConnector._map_hedge_order("sell", "short"), ("sell", "open"))

    def test_close_short(self):
        self.assertEqual(BitgetConnector._map_hedge_order("buy", "short"), ("sell", "close"))

    def test_requires_position_side(self):
        with self.assertRaises(ValueError):
            BitgetConnector._map_hedge_order("buy", None)


if __name__ == "__main__":
    unittest.main()


class BitgetHistoryNormalizationTests(unittest.IsolatedAsyncioTestCase):
    def _connector(self, rows):
        connector = object.__new__(BitgetConnector)
        connector.paper = False
        connector._exchange = SimpleNamespace(
            safe_symbol=lambda raw_symbol, marketType=None: raw_symbol,
            market=lambda symbol: {"id": "BTCUSDT"},
        )

        async def fake_private(path, method="POST", params=None):
            if path == "v2/mix/order/orders-plan-history":
                return {"data": {"entrustedList": []}}
            self.assertEqual(path, "v2/mix/order/orders-history")
            return {"data": {"entrustedList": rows, "endId": None}}

        connector._private = fake_private
        return connector

    async def test_aggregate_partial_and_final_close_into_one_round_trip(self):
        rows = [
            {
                "symbol": "BTCUSDT", "posSide": "long", "tradeSide": "open",
                "status": "filled", "baseVolume": "1", "priceAvg": "100",
                "fee": "-0.10", "cTime": "1000", "uTime": "1000",
                "leverage": "20",
            },
            {
                "symbol": "BTCUSDT", "posSide": "long", "tradeSide": "close",
                "status": "filled", "baseVolume": "0.4", "priceAvg": "110",
                "totalProfits": "4", "fee": "-0.04", "cTime": "2000",
                "uTime": "2100", "leverage": "20",
            },
            {
                "symbol": "BTCUSDT", "posSide": "long", "tradeSide": "close",
                "status": "filled", "baseVolume": "0.6", "priceAvg": "120",
                "totalProfits": "12", "fee": "-0.06", "cTime": "3000",
                "uTime": "3100", "leverage": "20",
            },
        ]
        connector = self._connector(rows)
        result = await connector.fetch_positions_history(limit=10)
        self.assertEqual(len(result), 1)
        trade = result[0]
        self.assertEqual(trade["symbol"], "BTCUSDT")
        self.assertEqual(trade["side"], "long")
        self.assertAlmostEqual(trade["entry_px"], 100.0)
        self.assertAlmostEqual(trade["close_px"], 116.0)
        self.assertAlmostEqual(trade["size"], 1.0)
        self.assertAlmostEqual(trade["realized_pnl"], 15.8)
        self.assertEqual(trade["open_ts"], 1000)
        self.assertEqual(trade["close_ts"], 3100)

    async def test_close_order_history_maps_bitget_fields(self):
        rows = [
            {
                "symbol": "BTCUSDT", "posSide": "short", "tradeSide": "close",
                "status": "filled", "baseVolume": "0.25", "priceAvg": "95",
                "totalProfits": "1.25", "fee": "-0.01", "cTime": "1000",
                "uTime": "1100", "orderId": "close-1",
            }
        ]
        connector = self._connector(rows)
        result = await connector.fetch_closed_orders_raw("BTC/USDT:USDT", limit=5)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0]["reduce_only"])
        self.assertEqual(result[0]["pos_side"], "short")
        self.assertAlmostEqual(result[0]["amount"], 0.25)
        self.assertAlmostEqual(result[0]["pnl"], 1.25)
        self.assertAlmostEqual(result[0]["fee"], 0.01)
