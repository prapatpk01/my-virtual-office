"""Safety regression with synthetic transport only; no HTTP requests."""
import tempfile, unittest, json
from pathlib import Path
from unittest.mock import patch
from demo_execution import *
def ok(x):return {"code":"00000","data":x}
def pg(key,x):return ok({key:x,"endId":""})
class Fake:
    mode="DEMO"
    def __init__(self,key="a"):
        self.account_hash=key;self.calls=[];self.pos=[];self.pending=[];self.plans=[];self.hist=[];self.detail={};self.error=False
        self.cfg={"marginCoin":"USDT","posMode":"hedge_mode","marginMode":"isolated","isolatedLongLever":"2","isolatedShortLever":"2","isolatedMaxAvailable":"1000"}
    def call(self,m,p,args):
        self.calls.append((m,p,dict(args)))
        if m=="POST":
            assert p==PLACE and args["tradeSide"] in ("open","close")
            if self.error:raise UnknownResult("timeout")
            self.detail[args["clientOid"]]={"clientOid":args["clientOid"],"symbol":args["symbol"],"orderId":"id-"+args["clientOid"],"state":"live","baseVolume":"0"}
            return ok({"orderId":"id-"+args["clientOid"]})
        if p==ACCOUNTS:return ok([{"marginCoin":"USDT","available":"1000","accountEquity":"1000"}])
        if p==SINGLE_ACCOUNT:return ok(self.cfg)
        if p==POSITIONS:return ok(self.pos)
        if p==ORDERS:return pg("entrustedList",self.pending)
        if p==PLANS:return pg("entrustedList",self.plans if args["planType"]=="profit_loss" else [])
        if p==CONTRACTS:return ok([{"symbol":args["symbol"],"quoteCoin":"USDT","symbolStatus":"normal","sizeMultiplier":"0.01","priceEndStep":"1","pricePlace":"1","minTradeNum":"0.01","maxMarketOrderQty":"100","minTradeUSDT":"5"}])
        if p==MARK:return ok([{"symbol":args["symbol"],"markPrice":"100"}])
        if p==DETAIL:return ok(self.detail[args["clientOid"]])
        if p==HISTORY:return pg("list",self.hist)
        raise AssertionError("Unexpected path "+p)
    def filled(self,cid,side="LONG",qty="0.1",protected=True):
        self.detail[cid].update(state="filled",baseVolume=qty)
        self.pos=[{"symbol":"BTCUSDT","holdSide":side.lower(),"total":qty,"stopLoss":"95" if side=="LONG" else "105","takeProfit":"105" if side=="LONG" else "95","stopLossId":"sl" if protected else None,"takeProfitId":"tp" if protected else None}]
    def closed(self,rec,qty="0.1",side="LONG"):
        self.pos=[];self.pending=[];self.plans=[]
        self.hist=[{"positionId":"p-"+rec["client_id"],"symbol":"BTCUSDT","holdSide":side.lower(),"openTotalPos":qty,"closeTotalPos":qty,"netProfit":"0.1","ctime":str(rec["created_ms"]),"utime":str(ms())}]

class TrialTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.path=str(Path(self.tmp.name)/"ledger.sqlite");self.l=Ledger(self.path);self.e=Fake();self.t=ExecutionTrial(self.l,self.e,"adaptive")
    def tearDown(self):self.l.close();self.tmp.cleanup()
    def plan(self,side="LONG",qty="0.1"):
        return Plan("BTCUSDT",side,qty,"95" if side=="LONG" else "105","105" if side=="LONG" else "95","15")
    def cycle(self,side="LONG"):
        cid=self.t.submit(self.plan(side),"DEMO-ONLY");self.e.filled(cid,side);self.assertEqual(self.t.reconcile(cid),"MANAGE_ONLY")
        self.e.closed(self.l.get(cid),side=side);self.assertEqual(self.t.reconcile(cid),"CLOSED_VERIFIED");return cid
    def test_two_per_bot_and_four_total(self):
        self.cycle();self.cycle("SHORT")
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"DEMO-ONLY")
        self.e=Fake("b");self.t=ExecutionTrial(self.l,self.e,"ema")
        self.cycle();self.cycle("SHORT")
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"DEMO-ONLY")
        self.assertEqual(self.l.summary(),[("adaptive","CLOSED_VERIFIED",2),("ema","CLOSED_VERIFIED",2)])
    def test_one_unresolved_globally(self):
        cid=self.t.submit(self.plan(),"DEMO-ONLY")
        with self.assertRaises(Blocked):ExecutionTrial(self.l,Fake("b"),"ema").submit(self.plan(),"DEMO-ONLY")
        self.assertEqual(self.l.get(cid)["state"],"ENTRY_ACK")
    def test_timeout_durable_and_no_resend(self):
        self.e.error=True;cid=self.t.submit(self.plan(),"DEMO-ONLY")
        self.assertEqual(self.l.get(cid)["state"],"ENTRY_UNKNOWN")
        self.l.close();self.l=Ledger(self.path);self.t=ExecutionTrial(self.l,self.e,"adaptive")
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"DEMO-ONLY")
        self.assertEqual(sum(x[0]=="POST" for x in self.e.calls),1)
    def test_entry_ack_not_fill_and_partial_not_roundtrip(self):
        cid=self.t.submit(self.plan(),"DEMO-ONLY");self.assertEqual(self.t.reconcile(cid),"ENTRY_PENDING")
        self.e.detail[cid].update(state="partially_filled",baseVolume="0.05");self.assertEqual(self.t.reconcile(cid),"ENTRY_PARTIAL")
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"DEMO-ONLY")
    def test_protection_absence_blocks(self):
        cid=self.t.submit(self.plan(),"DEMO-ONLY");self.e.filled(cid,protected=False);self.assertEqual(self.t.reconcile(cid),"PROTECTION_UNVERIFIED")
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"DEMO-ONLY")
    def test_partial_close_still_open(self):
        cid=self.t.submit(self.plan(),"DEMO-ONLY");self.e.filled(cid);self.t.reconcile(cid)
        self.e.pos[0]["total"]="0.05"
        self.assertEqual(self.t.reconcile(cid),"PROTECTION_UNVERIFIED")
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"DEMO-ONLY")
    def test_flat_without_history_not_complete(self):
        cid=self.t.submit(self.plan(),"DEMO-ONLY");self.e.filled(cid);self.t.reconcile(cid);self.e.pos=[]
        with self.assertRaises(Blocked):self.t.reconcile(cid)
        self.assertEqual(self.l.get(cid)["state"],"MANAGE_ONLY")
    def test_close_api_then_full_exchange_history(self):
        cid=self.t.submit(self.plan("SHORT"),"DEMO-ONLY");self.e.filled(cid,"SHORT");self.t.reconcile(cid)
        self.assertEqual(self.t.request_demo_close(cid,"DEMO-ONLY"),"CLOSE_ACK")
        r=self.l.get(cid);closecid=r["close_client_id"]
        self.assertEqual(self.e.calls[-1][2]["side"],"sell");self.assertEqual(self.e.calls[-1][2]["tradeSide"],"close")
        self.e.detail[closecid].update(state="filled",baseVolume="0.1");self.e.closed(r,side="SHORT")
        self.assertEqual(self.t.reconcile(cid),"CLOSED_VERIFIED")
    def test_close_timeout_no_resend(self):
        cid=self.t.submit(self.plan(),"DEMO-ONLY");self.e.filled(cid);self.t.reconcile(cid);self.e.error=True
        self.assertEqual(self.t.request_demo_close(cid,"DEMO-ONLY"),"CLOSE_UNKNOWN")
        with self.assertRaises(Blocked):self.t.request_demo_close(cid,"DEMO-ONLY")
        self.assertEqual(sum(x[0]=="POST" for x in self.e.calls),2)
    def test_pending_trigger_blocks_flat(self):
        self.e.plans=[{"orderId":"plan1"}]
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"DEMO-ONLY")
        self.assertEqual(self.l.summary(),[])
    def test_wrong_confirmation_mode_precision_cap(self):
        for p in (self.plan(qty="0.105"),self.plan(qty="0.3")):
            with self.assertRaises(Blocked):self.t.submit(p,"DEMO-ONLY")
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"LIVE")
        self.e.cfg["marginMode"]="crossed"
        with self.assertRaises(Blocked):self.t.submit(self.plan(),"DEMO-ONLY")
        self.assertFalse(any(x[0]=="POST" for x in self.e.calls))
    def test_duplicate_account_not_used_for_other_bot(self):
        self.cycle()
        with self.assertRaises(Blocked):ExecutionTrial(self.l,Fake("a"),"ema").submit(self.plan(),"DEMO-ONLY")
    def test_real_transport_and_production_key_refused(self):
        f=Fake();f.mode="REAL"
        with self.assertRaises(Blocked):ExecutionTrial(self.l,f,"adaptive")
        env={"BITGET_TRIAL_MODE":"DEMO","BITGET_TRIAL_ADAPTIVE_DEMO_API_KEY":"same","BITGET_TRIAL_ADAPTIVE_DEMO_API_SECRET":"s","BITGET_TRIAL_ADAPTIVE_DEMO_API_PASSPHRASE":"p","BITGET_API_KEY":"same"}
        with self.assertRaises(Blocked):DemoHTTP("adaptive",env)
        with self.assertRaises(Blocked):DemoHTTP("adaptive",{**env,"BITGET_TRIAL_MODE":"REAL"})
    def test_demo_header_sign_and_fixed_host(self):
        class Response:
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def read(self,n):return b'{"code":"00000","data":[]}'
        class Opener:
            def open(self,req,timeout):
                self.req=req;return Response()
        o=Opener();env={"BITGET_TRIAL_MODE":"DEMO","BITGET_TRIAL_EMA_DEMO_API_KEY":"demo","BITGET_TRIAL_EMA_DEMO_API_SECRET":"secret","BITGET_TRIAL_EMA_DEMO_API_PASSPHRASE":"p"}
        ex=DemoHTTP("ema",env,opener=o)
        ex.call("GET",ACCOUNTS,{"productType":PRODUCT})
        self.assertTrue(o.req.full_url.startswith("https://api.bitget.com/"));self.assertEqual(dict(o.req.header_items()).get("Paptrading"),"1")
        with self.assertRaises(Blocked):ex.call("POST","/api/v2/mix/account/set-leverage",{})
        with self.assertRaises(Blocked):ex.call("GET","https://evil.example",{})
if __name__=="__main__":unittest.main()
