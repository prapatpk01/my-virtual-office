"""Mock-only account inventory tests; no real API keys or network."""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from trading.sentinel_account_readonly import account_inventory


class ReadOnlyInventoryTests(unittest.IsolatedAsyncioTestCase):
    def mock_account(self):
        class MockAccount:
            pass
        account = MockAccount()
        account.fetch_positions = AsyncMock(return_value=[{"contracts": "2"}, {"contracts": 0}])
        account.fetch_open_orders = AsyncMock(return_value=[{"id": "one"}])
        account.privateMixGetV2MixOrderOrdersPlanPending = AsyncMock(return_value={
            "code": "00000", "data": {"entrustedList": [{"planType": "loss_plan"}]}})
        account.create_order = AsyncMock(side_effect=AssertionError("must not write"))
        account.cancel_order = AsyncMock(side_effect=AssertionError("must not write"))
        account.set_leverage = AsyncMock(side_effect=AssertionError("must not write"))
        return account

    async def test_counts_read_only(self):
        account = self.mock_account()
        result = await account_inventory(account)
        self.assertEqual([x["count"] for x in result.values()], [1, 1, 1])
        account.create_order.assert_not_called()
        account.cancel_order.assert_not_called()
        account.set_leverage.assert_not_called()

    async def test_zero_vs_error(self):
        account = self.mock_account()
        account.fetch_positions.return_value = []
        account.fetch_open_orders.side_effect = RuntimeError("sensitive fixture")
        result = await account_inventory(account)
        self.assertEqual(result["positions"], {"status": "OK", "count": 0})
        self.assertEqual(result["open_orders"], {"status": "UNAVAILABLE", "count": None, "error": "RuntimeError"})
        self.assertNotIn("sensitive fixture", str(result))

    async def test_invalid_quantity_and_plan(self):
        account = self.mock_account()
        account.fetch_positions.return_value = [{"contracts": "NaN"}]
        account.privateMixGetV2MixOrderOrdersPlanPending.return_value = {"code": "50000", "data": {}}
        result = await account_inventory(account)
        self.assertIsNone(result["positions"]["count"])
        self.assertIsNone(result["protection_plans"]["count"])

    async def test_timeout_is_unavailable(self):
        account = self.mock_account()
        async def slow(*args):
            await asyncio.sleep(1)
        account.fetch_positions.side_effect = slow
        result = await account_inventory(account, timeout=0.01)
        self.assertEqual(result["positions"]["status"], "UNAVAILABLE")
        self.assertEqual(result["open_orders"]["count"], 1)

    async def test_empty_plan_response(self):
        account = self.mock_account()
        account.privateMixGetV2MixOrderOrdersPlanPending.return_value = {"code": "00000", "data": {"entrustedList": None}}
        result = await account_inventory(account)
        self.assertEqual(result["protection_plans"]["count"], 0)


if __name__ == "__main__":
    unittest.main()
