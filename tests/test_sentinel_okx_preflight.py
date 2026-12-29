import unittest
from trading.sentinel_okx_preflight import inspect, rows, run

def ok(data):
    return {"code": "0", "data": data}

class Fake:
    async def load_markets(self):
        return {"BTC/USDT:USDT": {"swap": True, "linear": True, "settle": "USDT", "active": True},
                "SOL/USDT:USDT": {"swap": True, "linear": True, "settle": "USDT", "active": False}}
    async def private_get_account_config(self):
        return ok([{"posMode":"long_short_mode", "perm":"read_only,trade"}])
    async def private_get_account_balance(self, p):
        assert p == {"ccy":"USDT"}
        return ok([{"details":[{"ccy":"USDT","availEq":"1"}]}])
    async def private_get_account_positions(self,p):
        assert p == {"instType":"SWAP"}
        return ok([{"pos":"0"},{"pos":"1"}])
    async def private_get_trade_orders_pending(self,p):
        return ok([{}])

class TestPreflight(unittest.IsolatedAsyncioTestCase):
    async def test_read_only_inventory(self):
        r=await inspect(Fake(), ["BTC/USDT:USDT","SOL/USDT:USDT","CL/USDT:USDT"])
        self.assertEqual(r["supported"],["BTC/USDT:USDT"])
        self.assertTrue(r["hedge"] and r["trade_permission"] and r["available_positive"])
        self.assertEqual((r["open_positions"],r["pending_orders"]),(1,1))
    async def test_missing_credentials(self):
        await run({})
    def test_error_response(self):
        with self.assertRaises(ValueError): rows({"code":"50111","data":[]})
