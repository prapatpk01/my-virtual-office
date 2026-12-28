import asyncio, importlib, unittest
from decimal import Decimal
from unittest.mock import patch
try: from trading import bitget_real_history as h
except ImportError:
    try: import bitget_real_history as h
    except ImportError: from ema_hybrid_bot import bitget_real_history as h
NOW=1798429000000
ENV={"PAPER_TRADING":"true","BITGET_API_KEY":"fixture-key","BITGET_API_SECRET":"fixture-secret","BITGET_API_PASSPHRASE":"fixture-pass"}
def page(key,rows,endId=None):return {"code":"00000","data":{key:rows,"endId":endId}}
def direct(rows):return {"code":"00000","data":rows}
class Fake:
    def __init__(self,replies):self.replies=replies;self.calls=[];self.closed=False;self.cfg=None
    def factory(self,cfg):self.cfg=cfg;return self
    def __getattr__(self,k):
        assert k.startswith("privateMixGet"),"write method invoked"
        async def method(p):
            self.calls.append((k,p))
            v=self.replies[k];return v.pop(0) if isinstance(v,list) else v
        return method
    async def close(self):self.closed=True
def orig(**kw):
    row={"positionId":"p1","marginCoin":"USDT","symbol":"BTCUSDT","holdSide":"long","openAvgPrice":"50000","closeAvgPrice":"51000","closeTotalPos":"0.001","pnl":"1","netProfit":"0.9","openFee":"-0.04","closeFee":"-0.04","totalFunding":"-0.02","ctime":str(NOW-10000),"utime":str(NOW-1000)}
    row.update(kw);return row
class Tests(unittest.IsolatedAsyncioTestCase):
    async def read(self,kind,f,env=ENV,**kwargs):return await h.read(kind,env,factory=f.factory,now_ms=NOW,**kwargs)
    async def test_closed_actual_net_not_recomputed(self):
        f=Fake({h.SPEC["closed"][0]:page("list",[orig(),orig(positionId="p2",netProfit="-0.4")])})
        r=await self.read("history",f);s=h.render(r,"TEST")
        self.assertIn("Net 0.5 USDT",s);self.assertIn("2 records",s);self.assertTrue(f.closed)
        self.assertIn("GET only",h.audit_line(r))
        self.assertNotIn("fixture-secret",s);self.assertNotIn("50000",h.audit_line(r))
    async def test_repeat_page_dedup_and_bound(self):
        rows=[orig(positionId="id"+str(i)) for i in range(100)]
        f=Fake({h.SPEC["closed"][0]:[page("list",rows,"c1"),page("list",rows,"c1")]})
        r=await self.read("history",f);self.assertEqual(r["sections"]["closed"]["status"],"incomplete");self.assertEqual(len(r["sections"]["closed"]["rows"]),100);self.assertIn("Partial net only",h.render(r,"TEST"))
        self.assertEqual(f.calls[1][1]["idLessThan"],"c1")
    async def test_error_not_zero(self):
        f=Fake({h.SPEC["closed"][0]:{"code":"40012","msg":"fixture-secret"}});r=await self.read("history",f)
        self.assertIn("UNAVAILABLE · NOT ZERO",h.render(r,"TEST"));self.assertNotIn("fixture-secret",h.render(r,"TEST"))
    async def test_missing_net_fail_closed(self):
        f=Fake({h.SPEC["closed"][0]:page("list",[orig(netProfit=None)])});r=await self.read("history",f)
        self.assertEqual(r["sections"]["closed"]["status"],"unavailable")
    async def test_real_fills_side_source_and_multicurrency_fee(self):
        row={"symbol":"SOLUSDT","tradeId":"t1","orderId":"123456789","tradeSide":"open","side":"sell","price":"60.1","baseVolume":"1","profit":"0","enterPointSource":"API","feeDetail":[{"feeCoin":"BGB","totalFee":"-0.01"},{"feeCoin":"USDT","totalFee":"-0.02"}],"cTime":str(NOW-123)}
        f=Fake({h.SPEC["fills"][0]:page("fillList",[row])})
        r=await self.read("fills",f);s=h.render(r,"TEST")
        self.assertIn("OPEN SELL",s);self.assertIn("-0.01 BGB / -0.02 USDT",s);self.assertIn("API source ≠ this bot",s)
    async def test_order_history_cancelled_not_fill(self):
        row={"symbol":"BTCUSDT","marginCoin":"USDT","orderId":"123","tradeSide":"open","posSide":"long","side":"buy","status":"canceled","size":"0.1","baseVolume":"0","price":"49000","priceAvg":"","enterPointSource":"WEB","cTime":str(NOW-1000),"uTime":str(NOW-2)}
        f=Fake({h.SPEC["history_orders"][0]:page("entrustedList",[row])});r=await self.read("orders",f)
        self.assertIn("CANCELED | qty 0/0.1 | avg N/A",h.render(r,"TEST"))
    def check_fake(self,total="0",plans=None):
        return Fake({h.SPEC["account"][0]:direct([{"marginCoin":"USDT","accountEquity":"50","available":"49"}]),h.SPEC["positions"][0]:direct([{"symbol":"BTCUSDT","marginCoin":"USDT","total":total}]),h.SPEC["orders"][0]:page("entrustedList",[]),h.SPEC["trigger"][0]:[page("entrustedList",[]),page("entrustedList",[]),page("entrustedList",plans or [])]})
    async def test_flat_verification_all_endpoints(self):
        f=self.check_fake();r=await self.read("check",f)
        self.assertTrue(h.flat_verified(r));self.assertIn("Flat verified",h.render(r,"TEST"));self.assertEqual(len(f.calls),6)
        self.assertNotIn("50",h.audit_line(r));self.assertTrue(all(k.startswith("privateMixGet") for k,p in f.calls))
    async def test_open_or_plan_not_flat(self):
        for f in (self.check_fake(total="0.001"),self.check_fake(plans=[{"orderId":"pp","symbol":"BTCUSDT","planType":"loss_plan"}])):
            r=await self.read("check",f);self.assertFalse(h.flat_verified(r));self.assertIn("NOT verified flat",h.render(r,"TEST"))
    async def test_invalid_and_incomplete_check_fail_closed(self):
        f=self.check_fake(total="bad");self.assertFalse(h.flat_verified(await self.read("check",f)))
        f=self.check_fake();f.replies[h.SPEC["account"][0]]={"code":"40014"}
        self.assertFalse(h.flat_verified(await self.read("check",f)))
    async def test_unarmed_paper_required_and_demo_header(self):
        f=Fake({})
        for env in ({**ENV,"PAPER_TRADING":"false"},{**ENV,"BITGET_LIVE_ARMED":"true"},{**ENV,"BITGET_DEMO":"invalid"}):
            r=await self.read("history",f,env);self.assertIn("error",r);self.assertIsNone(f.cfg)
        f=Fake({h.SPEC["closed"][0]:page("list",[])})
        r=await self.read("history",f,{**ENV,"BITGET_DEMO":"true"},target="demo");self.assertEqual(r["mode"],"DEMO");self.assertEqual(f.cfg["headers"],{"paptrading":"1"})
        f=Fake({h.SPEC["closed"][0]:page("list",[])})
        r=await self.read("history",f,{**ENV,"BITGET_DEMO":"true"});self.assertEqual(r["mode"],"REAL");self.assertNotIn("headers",f.cfg)
    async def test_out_of_window_rejected(self):
        f=Fake({h.SPEC["closed"][0]:page("list",[orig(utime=str(NOW+1))])})
        self.assertEqual((await self.read("history",f))["sections"]["closed"]["status"],"unavailable")
if __name__=="__main__":unittest.main()
