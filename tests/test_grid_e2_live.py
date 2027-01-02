import sys,unittest,tempfile
from pathlib import Path
from unittest.mock import AsyncMock,patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_e2 as e2,basket_grid_e2_live as live,grid_live_gate as gate
from decimal import Decimal as D

def signal(now,side="LONG"):
    return dict(bar=(int(now*1000)//e2.ENTRY_BAR_MS-1)*e2.ENTRY_BAR_MS,bar_ms=e2.ENTRY_BAR_MS,atr=100,trigger="E2_PULLBACK_"+side)
def contract():
    return live.Contract(D(".1"),D(".0001"),D(".0001"),D("5"),D(str(e2.COST)))
def eligible(now):
    return dict(auto_reset_epoch=gate.EXPECTED_EPOCH,starting_cash=300.,stats_since=now-3600,
                cash=305.,floating=0.,closed=20,results=dict(w=12,l=8,flat=0,gains=15.,losses=10.),
                forward_validation=dict(tracking_since=now-3600,last_sample=now,max_dd=.04,samples=100,max_gap=60))

class Gate(unittest.TestCase):
    def test_manual_date_and_thresholds(self):
        now=gate.REVIEW_AT+10;b=eligible(now)
        self.assertTrue(gate.review(b,now)["eligible"])
        self.assertFalse(gate.arm_allowed(b,now,""))
        self.assertTrue(gate.arm_allowed(b,now,gate.MANUAL_CONFIRMATION))
        self.assertFalse(gate.review(eligible(gate.REVIEW_AT-1),gate.REVIEW_AT-1)["eligible"])
        for key,value in [("basket",{"fills":[1]}),("closed",19),("auto_reset_epoch","OLD")]:
            c=dict(b);c[key]=value
            self.assertFalse(gate.review(c,now)["eligible"])
        for metrics in [dict(max_dd=.06),dict(max_gap=901),dict(last_sample=now-181)]:
            c=dict(b,forward_validation=dict(b["forward_validation"],**metrics))
            self.assertFalse(gate.review(c,now)["eligible"])
        c=dict(b,results=dict(w=12,l=8,gains=11.,losses=10.))
        self.assertFalse(gate.review(c,now)["eligible"])
    def test_equity_tracking(self):
        b=dict(cash=300.,starting_cash=300.,auto_reset_epoch=gate.EXPECTED_EPOCH)
        gate.track(b,100);b["cash"]=310.;gate.track(b,110)
        b["floating"]=-15.;gate.track(b,1200)
        m=b["forward_validation"]
        self.assertEqual(m["peak"],310.)
        self.assertAlmostEqual(m["max_dd"],15/310)
        self.assertEqual(m["max_gap"],1090)

class Primitives(unittest.TestCase):
    def setUp(self):
        self.now=gate.REVIEW_AT+5;self.b={"basket":None}
    def open_intent(self,side="LONG"):
        i,event=live.propose(self.b,signal(self.now,side),dict(price=60000,time=self.now),self.now,contract(),300)
        self.assertEqual(event,"OPEN")
        return i
    def test_long_short_order_payload_and_actual_fill(self):
        for side,order_side in [("LONG","buy"),("SHORT","sell")]:
            self.b={"basket":None}
            i=self.open_intent(side)
            p=live.payload(i)
            self.assertEqual((p["side"],p["tradeSide"],p["force"]),(order_side,"open","ioc"))
            self.assertEqual(p["presetStopLossPrice"],i["stop"])
            q=D(i["qty"]);px=D(i["price"])
            f=dict(qty=str(q),price=str(px),fee="0.01",orderId="1",tradeIds=["2"])
            live.apply_fill(self.b,i,f,self.now)
            a=self.b["basket"];self.assertEqual(a["fills"],[float(px)])
            self.assertEqual(a["entry_fees"],[.01]);self.assertEqual(a["target_schedule"],[1.2,.8,.65,.5,.3])
            v=live.live_values(a,px,contract().fee)
            self.assertEqual(v["net"],-D(".01")-q*px*contract().fee)
            close=dict(action="CLOSE",side=side.lower(),qty=str(q),clientOid="abc")
            self.assertEqual(live.payload(close)["side"],order_side)
            self.assertEqual(live.payload(close)["tradeSide"],"close")
    def test_pending_stale_and_qty(self):
        i,event=live.propose(self.b,signal(self.now),dict(price=60000,time=self.now-16),self.now,contract(),300)
        self.assertIsNone(i);self.assertEqual(event,"STALE_QUOTE")
        self.b["pending"]={"orderId":"x"}
        self.assertEqual(live.propose(self.b,signal(self.now),dict(price=60000,time=self.now),self.now,contract(),300)[1],"RECONCILE_FIRST")
        with self.assertRaises(ValueError):contract().quantity(D(".00009"),D(60000),D(59000))
        self.assertEqual(contract().quantity(D(".00039"),D(60000),D(59000)),D(".0003"))
    def test_fills_identity_and_usdt_fees(self):
        i=self.open_intent()
        qty=i["qty"]
        detail=dict(clientOid=i["clientOid"],symbol=live.SYMBOL,state="filled",baseVolume=qty,orderId="5",side="buy",tradeSide="open",posSide="long")
        r=dict(tradeId="4",orderId="5",symbol=live.SYMBOL,tradeSide="open",baseVolume=qty,price="60000",feeDetail=[dict(feeCoin="USDT",totalFee="-.01")])
        f=live.confirmed_fill(detail,[r],i)
        self.assertEqual(D(f["fee"]),D(".01"))
        for rows in ([],[dict(r,orderId="bad")],[dict(r,feeDetail=[])],[dict(r,baseVolume=".0001")]):
            with self.assertRaises(ValueError):live.confirmed_fill(detail,rows,i)
        with self.assertRaises(ValueError):live.confirmed_fill(dict(detail,state="live"),[r],i)
    def test_actual_owned_qty_and_native_stop(self):
        i=self.open_intent()
        live.apply_fill(self.b,i,dict(qty=i["qty"],price=i["price"],fee=".01",orderId="5",tradeIds=["4"]),self.now)
        a=self.b["basket"];q=live.active_qty(a)
        pos=dict(symbol=live.SYMBOL,holdSide="long",posMode="hedge_mode",total=str(q),openPriceAvg=i["price"])
        stop=dict(symbol=live.SYMBOL,holdSide="long",planType="loss_plan",triggerPrice=i["stop"],size=str(q))
        self.assertTrue(live.reconcile_position(self.b,[pos],[stop]))
        self.assertFalse(live.reconcile_position(self.b,[pos],[]))
        self.assertFalse(live.reconcile_position(self.b,[dict(pos,total="1")],[stop]))
    def test_add_delay_and_stop_priority(self):
        i=self.open_intent()
        live.apply_fill(self.b,i,dict(qty=i["qty"],price=i["price"],fee=".01",orderId="5",tradeIds=["4"]),self.now)
        a=self.b["basket"];p=a["stop"]+.1
        self.assertEqual(live.propose(self.b,signal(self.now),dict(price=p,time=self.now),self.now,contract(),300)[1],"WAIT_ADD_TIME")
        now=self.now+300
        add,event=live.propose(self.b,signal(now),dict(price=p,time=now),now,contract(),300)
        self.assertEqual(event,"ADD");self.assertEqual(add["slot"],1)
        self.assertEqual(live.propose(self.b,signal(now),dict(price=a["stop"],time=now),now,contract(),300)[0]["action"],"CLOSE")
    def test_live_journal_separate_and_durable(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):live.Journal(Path(d)/"PAPER.json")
            path=Path(d)/"LIVE.json"
            j=live.Journal(path);j.book["pending"]={"clientOid":"unique"};j.save();j.close()
            j=live.Journal(path);self.assertEqual(j.book["pending"]["clientOid"],"unique");j.close()

class Safety(unittest.IsolatedAsyncioTestCase):
    async def test_build_locked_even_after_date(self):
        now=gate.REVIEW_AT+10;conn=SimpleNamespace(paper=False,_private=AsyncMock())
        bot=live.StagedBitget({},conn,None,eligible(now),gate.MANUAL_CONFIRMATION)
        with patch.object(live,"enabled",return_value=True),patch.object(live.time,"time",return_value=now):
            self.assertFalse(bot.armed(now))
            with self.assertRaisesRegex(RuntimeError,"not armed"):await bot.api("order/place-order",write=True)
        conn._private.assert_not_awaited()
