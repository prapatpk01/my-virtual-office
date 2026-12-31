import unittest,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.grid_stats import stats,history,record

class StatsTests(unittest.TestCase):
    def setUp(self):
        self.b=dict(legs={},cash=300,closed=0,cooldown=0)
        self.v=dict(side="long",qty="0.002",entry=48000,tp=48300,sl=47600)

    def test_empty(self):
        self.assertIn("WR —",stats(self.b,None,True,0))

    def test_restart(self):
        b=self.b
        for i in range(12):
            record(b,"long1",self.v,100+i,"TP" if i else "SL",48000+i,1 if i else -2,.05)
            b["closed"]+=1
        b=json.loads(json.dumps(b))
        self.assertEqual([r["exit"] for r in b["history"]],list(range(48011,48001,-1)))
        b.update(legs={f"long{i}":self.v for i in range(1,6)},last=48100,anchor=48200,step=192)
        msg=stats(b,None,True,120)
        for x in ("WR 91.7%","PF 5.50","+9.000","0.600","301.00","10/10","5/5"):
            self.assertIn(x,msg)
        self.assertLess(len(msg.encode("utf-16-le"))//2,3900)

    def test_live(self):
        record(self.b,"long1",self.v,100,"CLOSED")
        self.assertIn("รอยืนยัน",history(self.b))
        self.assertNotIn("300.00",stats(self.b,None,False,120))

    def test_basket_dashboard(self):
        from trading.basket_grid_v33 import advance
        b=self.b
        b["v2"]=True
        s=dict(hour="SHORT",delta=-10,bar=1,atr=100,rsi=71,trigger="RANGE_RSI_SHORT",quarter="RANGE",micro="SHORT")
        s["trigger"]="RSI4"
        for p in (50000,50200,49550,50200,50400,49850):
            s["bar"]+=1
            advance(b,s,p,100)
        self.assertEqual(b["closed"],1)
        self.assertIn("ทยอยปิด 1",history(b))
        b["history"]=[dict(b["history"][0],setup="DISCOUNT_REJECT_LONG") for _ in range(10)]
        s["bar"]=2
        for p in range(50000,51000,200):
            s["bar"]+=1
            advance(b,s,p,200)
        b=json.loads(json.dumps(b))
        msg=stats(b,s,True,201)
        self.assertEqual(msg.count("POSITION #"),5)
        self.assertEqual(msg.count("Entry "),6) # 5 legs + Avg Entry
        self.assertIn("10/10",msg)
        self.assertIn(f"Equity ≈ {b['cash']+b['floating']:.4f}",msg)
        self.assertLess(len(msg.encode("utf-16-le"))//2,3800)
        b["basket"].pop("times")
        self.assertIn("5/5",stats(b,s,True,201))

    def test_individual_then_basket_summary(self):
        from trading.grid_stats import basket_positions
        from trading.basket_grid_v33 import advance,leg_values
        b=self.b
        b["v2"]=True
        s=dict(hour="SHORT",delta=-10,bar=1,atr=100,rsi=71,trigger="RSI4")
        for p,t in [(50000,100),(50200,160),(50090,220)]:
            s["bar"]+=1
            advance(b,s,p,t)
        a=b["basket"]
        self.assertEqual(len(a["fills"]),2)
        msg=basket_positions(b)
        self.assertIn("POSITION #1 · SHORT · LOSS",msg)
        self.assertIn("POSITION #2 · SHORT · PROFIT",msg)
        self.assertIn("Entry 50,000.0",msg)
        self.assertIn("Entry 50,200.0",msg)
        self.assertEqual(msg.count("TP ≈"),2)
        self.assertIn("Avg Entry 50,100.0",msg)
        self.assertIn(f"Total Qty {2*a['unit']:.4f} BTC",msg)
        self.assertIn(f"Open Net PnL {b['floating']:+.4f} USDT",msg)
        self.assertGreater(msg.index("BASKET SUMMARY"),msg.index("POSITION #2"))
        self.assertIn("SL 51,000.0",msg)
        a.pop("times")
        self.assertEqual(basket_positions(b).count("Opened —"),2)
        s["bar"]+=1
        advance(b,s,50400,280)
        msg=basket_positions(b)
        self.assertEqual(msg.count("Basket exit ≈"),3)
        self.assertNotIn("\nTP ≈",msg)
        self.assertIn("Avg Entry 50,200.0",msg)
        self.assertIn("Basket TP",msg)
