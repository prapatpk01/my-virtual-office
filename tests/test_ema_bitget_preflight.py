import unittest
from decimal import Decimal

from ema_hybrid_bot.bitget_preflight import READS, run_probe


ENV = {
    "PAPER_TRADING": "true", "BITGET_API_KEY": "fixture-key",
    "BITGET_API_SECRET": "fixture-secret", "BITGET_API_PASSPHRASE": "fixture-pass",
}


class FakeExchange:
    def __init__(self, settings):
        self.settings = settings
        self.calls = []
        self.closed = False
        self.error = None
        self.positions = [{"total": "0.25"}, {"total": "0"}]
        self.protection = [{"orderId": "test", "planType": "profit_plan"}]
        self.accounts = [{"marginCoin": "USDT", "accountEquity": "15",
                          "available": "0", "locked": "1",
                          "crossedMargin": "12", "isolatedMargin": "2",
                          "unrealizedPL": "-0.25", "crossedMaxAvailable": "0"}]

    async def close(self):
        self.closed = True

    def __getattr__(self, name):
        if name not in {method for _, method, _ in READS}:
            raise AssertionError(f"unexpected exchange method: {name}")

        async def get(params):
            self.calls.append((name, params))
            if self.error:
                raise self.error
            if "AccountAccounts" in name:
                data = self.accounts
            elif "AllPosition" in name:
                data = self.positions
            else:
                data = {"entrustedList": self.protection if params.get("planType") == "profit_loss" else None}
            return {"code": "00000", "data": data}
        return get


class ProbeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.exchange = None

    def factory(self, config):
        self.exchange = FakeExchange(config)
        return self.exchange

    async def test_classic_success_never_writes(self):
        r = await run_probe(ENV, factory=self.factory)
        self.assertEqual((r.status, r.positions, r.orders, r.plans, r.funded), ("ok", 1, 0, 1, True))
        self.assertEqual(self.exchange.calls, [(m, {"productType": "USDT-FUTURES", **p}) for _, m, p in READS])
        self.assertTrue(self.exchange.closed)
        self.assertNotIn("headers", self.exchange.settings)

    async def test_demo_uses_paptrading_header(self):
        r = await run_probe({**ENV, "BITGET_DEMO": "true"}, factory=self.factory)
        self.assertEqual(r.status, "ok")
        self.assertEqual(self.exchange.settings["headers"], {"paptrading": "1"})

    async def test_disabled_live_and_missing_credentials_never_create_client(self):
        for env in ({**ENV, "PAPER_TRADING": "false"}, {}, {**ENV, "BITGET_API_SECRET": ""}):
            self.assertEqual((await run_probe(env, factory=self.factory)).status, "skipped")
            self.assertIsNone(self.exchange)

    async def test_error_does_not_expose_credentials(self):
        def fail(config):
            client = self.factory(config)
            client.error = RuntimeError("fixture-secret printed by provider")
            return client
        r = await run_probe(ENV, factory=fail)
        self.assertEqual(r.status, "failed")
        self.assertNotIn("fixture-secret", r.log_line())
        self.assertTrue(self.exchange.closed)

    async def test_unknown_position_size_not_equivalent_to_zero(self):
        def invalid(config):
            client = self.factory(config)
            client.positions = [{"total": "NaN"}]
            return client
        r = await run_probe(ENV, factory=invalid)
        self.assertEqual(r.status, "failed")
        self.assertTrue(self.exchange.closed)

    async def test_full_order_page_does_not_claim_complete_snapshot(self):
        def full(config):
            client = self.factory(config)
            client.protection = [{}] * 100
            return client
        r = await run_probe(ENV, factory=full)
        self.assertEqual(r.status, "incomplete")
        self.assertTrue(self.exchange.closed)

    async def test_balance_single_get_zero_available_not_equity(self):
        r = await run_probe(ENV, factory=self.factory, account_only=True)
        self.assertEqual(r.status, "ok")
        self.assertEqual(r.equity, Decimal("15"))
        self.assertEqual(r.available, Decimal("0"))
        self.assertEqual(r.margin_used, Decimal("14"))
        self.assertEqual(r.unrealized, Decimal("-0.25"))
        self.assertEqual(self.exchange.calls, [(READS[0][1], {"productType": "USDT-FUTURES"})])
        message = r.balance_message(10000)
        self.assertIn("PAPER simulator: 10,000.0000", message)
        self.assertIn("BITGET REAL", message)
        self.assertIn("Available: 0.0000", message)
        self.assertNotIn("15.0000", r.log_line())
        self.assertTrue(self.exchange.closed)

    async def test_demo_balance_labeled_and_not_logged(self):
        r = await run_probe({**ENV, "BITGET_DEMO": "true"}, factory=self.factory, account_only=True)
        self.assertIn("BITGET DEMO", r.balance_message(10000))
        self.assertNotIn("BITGET REAL", r.balance_message(10000))

    async def test_missing_optional_fields_never_display_as_zero(self):
        def missing(config):
            c = self.factory(config)
            c.accounts = [{"marginCoin": "USDT", "accountEquity": "15"}]
            return c
        r = await run_probe(ENV, factory=missing, account_only=True)
        self.assertEqual(r.status, "ok")
        self.assertIn("Available: N/A", r.balance_message(10000))
        self.assertIn("Used Margin: N/A", r.balance_message(10000))

    async def test_failed_balance_is_not_zero(self):
        def invalid(config):
            c = self.factory(config)
            c.accounts = [{"marginCoin": "USDT", "accountEquity": "NaN"}]
            return c
        r = await run_probe(ENV, factory=invalid, account_only=True)
        self.assertEqual(r.status, "failed")
        self.assertIn("Actual account balance unavailable", r.balance_message(10000))
        self.assertNotIn("Account Equity: 0", r.balance_message(10000))

    async def test_protection_types_never_infer_tp_as_stop(self):
        def mixed(config):
            c = self.factory(config)
            c.protection = [{"planType": "profit_plan"}, {"planType": "pos_loss"},
                            {"triggerPrice": "1", "planType": "mystery"}]
            return c
        r = await run_probe(ENV, factory=mixed)
        self.assertEqual(dict(r.protection_types), {"profit_plan": 1, "pos_loss": 1, "unknown": 1})
        self.assertEqual(r.plans, 3)


if __name__ == "__main__":
    unittest.main()
