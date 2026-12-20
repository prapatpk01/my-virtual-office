import unittest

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
        self.protection = [{"orderId": "test"}]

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
                data = [{"marginCoin": "USDT", "accountEquity": "15"}]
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


if __name__ == "__main__":
    unittest.main()
