"""Run the actual shared ExchangeClient with a fake CCXT public-only client."""
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

SYMBOL = "BTC/USDT:USDT"


class PublicOnly:
    def __init__(self, config):
        self.config = config
        self.price = 100.0
        self.calls = []

    async def load_markets(self):
        self.calls.append("load_markets")

    def market(self, symbol):
        return {"contractSize": 1, "precision": {"amount": 0.1},
                "limits": {"amount": {"min": 0.1}}}

    async def fetch_ticker(self, symbol, params):
        self.calls.append("fetch_ticker")
        assert params == {"productType": "USDT-FUTURES"}
        return {"last": self.price}

    async def close(self):
        pass

    def __getattr__(self, name):
        raise AssertionError("Unexpected private or write operation: " + name)


def load_exchange():
    ccxt = types.ModuleType("ccxt")
    ccxt.__path__ = []
    async_ccxt = types.ModuleType("ccxt.async_support")
    async_ccxt.bitget = PublicOnly
    async_ccxt.okx = PublicOnly
    ccxt.async_support = async_ccxt
    name = "_ema_mock_exchange_client"
    path = Path(__file__).resolve().parents[1] / "signal_regime_bot/exchange_client.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"ccxt": ccxt, "ccxt.async_support": async_ccxt, name: module}):
        spec.loader.exec_module(module)
    return module.ExchangeClient


class PaperExecutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cls = load_exchange()
        self.client = self.cls("fixture", "fixture", "fixture", True, exchange_id="bitget")

    async def test_live_guard_blocks_constructor(self):
        with self.assertRaisesRegex(RuntimeError, "PAPER-only"):
            self.cls("fixture", "fixture", "fixture", False, exchange_id="bitget")

    async def test_market_partial_tp_then_runner_exit(self):
        c = self.client
        await c.create_order(SYMBOL, "buy", 1, "long", tp_price=120, sl_price=90)
        self.assertAlmostEqual(await c.fetch_position_amount(SYMBOL, "long"), 1)
        c._exchange.price = 110
        trim = await c.create_order(SYMBOL, "sell", 0.7, "long", reduce_only=True)
        self.assertAlmostEqual(trim.amount, 0.7)
        self.assertAlmostEqual(await c.fetch_position_amount(SYMBOL, "long"), 0.3)
        self.assertTrue(await c.move_sl_to_breakeven(SYMBOL, "long", 101, 0.3, 120))
        c._exchange.price = 120
        await c.create_order(SYMBOL, "sell", 0.3, "long", reduce_only=True)
        self.assertEqual(await c.fetch_position_amount(SYMBOL, "long"), 0)

    async def test_below_min_trim_does_not_close_all(self):
        c = self.client
        await c.create_order(SYMBOL, "sell", 1, "short")
        with self.assertRaisesRegex(ValueError, "below minimum"):
            await c.create_order(SYMBOL, "buy", 0.01, "short", reduce_only=True)
        self.assertEqual(await c.fetch_position_amount(SYMBOL, "short"), 1)

    async def test_limit_cancel_and_fill_go_to_paper_only(self):
        c = self.client
        order = await c.create_limit_order(SYMBOL, "buy", 1, "long", 90)
        self.assertEqual((await c.fetch_order(order.order_id, SYMBOL))["status"], "open")
        self.assertEqual((await c.cancel_order(order.order_id, SYMBOL))["status"], "canceled")
        order = await c.create_limit_order(SYMBOL, "buy", 1, "long", 90)
        c._exchange.price = 89
        self.assertEqual((await c.fetch_order(order.order_id, SYMBOL))["status"], "closed")
        self.assertEqual(await c.fetch_position_amount(SYMBOL, "long"), 1)

    async def test_reduce_only_cannot_open_position(self):
        c = self.client
        with self.assertRaisesRegex(ValueError, "increase exposure"):
            await c.create_order(SYMBOL, "buy", 1, "long", reduce_only=True)
        self.assertEqual(await c.fetch_position_amount(SYMBOL, "long"), 0)
