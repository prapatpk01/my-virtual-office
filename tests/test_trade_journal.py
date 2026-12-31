import json,unittest
from trading.trade_journal import snapshot,summary,detail
from trading.aegis import Shock
from trading.aegis_v22 import Emergency
from trading.adaptive_council import Opinion,Decision
class Journal(unittest.TestCase):
    def setUp(self):
        d=snapshot(1800000000,[Opinion("V8.4","SMC84","LONG",True)],Decision("PASS","V10_TREND",independent=2),Shock(),Emergency(),{"V8.4":{"adx":25}},[[1799999700,100,101,99,100,10]])
        self.assertIn("votes",d);json.dumps(d,allow_nan=False)
        a=dict(symbol="BTC/USDT",direction="LONG",position_id="p",timestamp=1800000000,mode="LIVE")
        self.rows=[dict(a,event="OPEN",council_origin="V8.4",decision_context=d),dict(a,event="PARTIAL",reason="COUNCIL_REDUCE"),dict(a,event="CLOSE",reason="EXCHANGE_CLOSED",pnl=100)]
    def test_pending(self):
        self.assertIn("Pending 1",summary(self.rows))
        self.assertIn("รอ Bitget",detail(self.rows,"/trade",[]))
    def test_verified(self):
        self.rows[-1]["exchange_round_trip"]=dict(net_pnl=-2.5,fees_usdt=.25)
        self.assertIn("Net -2.5000",summary(self.rows+self.rows))
        for x in ["V8.4","adx=25","COUNCIL_REDUCE","EXCHANGE_CLOSED","-2.5","ยังระบุไม่ได้"]:
            self.assertIn(x,detail(self.rows,"/trade",["1"]))
    def test_legacy(self):
        self.assertIn("UNKNOWN",summary(self.rows[-1:]))
        self.assertIn("กำลังถือ",detail(self.rows[:1],"/trades",[]))
