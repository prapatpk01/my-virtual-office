import unittest
from trading.sentinel_okx_preflight import inspect_execution_settings

class Fake:
    def market(self,s):
        return {"id":s}
    async def private_get_account_leverage_info(self,p):
        sym=p["instId"]
        return {"code":"0","data":[{"instId":sym,"mgnMode":"cross","posSide":s,"lever":"20" if sym=="A" else "30"} for s in ["long","short"]]}
    async def private_get_trade_orders_algo_pending(self,p):
        return {"code":"0","data":[{}] if p["ordType"]=="trigger" else []}

class TestReadiness(unittest.IsolatedAsyncioTestCase):
    async def test_settings_and_algos(self):
        r=await inspect_execution_settings(Fake(),["A","B"],20)
        self.assertEqual(r,dict(leverage_matches=["A"],pending_algo=1,algo_complete=True))
