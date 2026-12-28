"""Bitget Classic DEMO execution certification for Adaptive and EMA Hybrid.
No REAL transport, no production credentials, no autonomous signal selection.
The operator supplies a DEMO-only trial plan. Maximum two attempts per bot.
"""
from __future__ import annotations
import base64, hashlib, hmac, json, os, sqlite3, time, uuid
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler
from datetime import datetime, timezone

PRODUCT="USDT-FUTURES"
BOTS={"adaptive","ema"}
SYMBOLS={"BTCUSDT","SOLUSDT","XAUUSDT","CLUSDT"}
ACCOUNTS="/api/v2/mix/account/accounts"
SINGLE_ACCOUNT="/api/v2/mix/account/account"
POSITIONS="/api/v2/mix/position/all-position"
ORDERS="/api/v2/mix/order/orders-pending"
PLANS="/api/v2/mix/order/orders-plan-pending"
DETAIL="/api/v2/mix/order/detail"
HISTORY="/api/v2/mix/position/history-position"
CONTRACTS="/api/v2/mix/market/contracts"
MARK="/api/v2/mix/market/symbol-price"
PLACE="/api/v2/mix/order/place-order"
GET_PATHS={ACCOUNTS,SINGLE_ACCOUNT,POSITIONS,ORDERS,PLANS,DETAIL,HISTORY,CONTRACTS,MARK}

class Blocked(RuntimeError):pass
class UnknownResult(RuntimeError):pass
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None

def dec(v):
    try:n=Decimal(str(v))
    except (InvalidOperation,TypeError,ValueError):raise Blocked("invalid numeric value")
    if not n.is_finite() or abs(n)>Decimal("1e15"):raise Blocked("invalid numeric value")
    return n
def positive(v):
    n=dec(v)
    if n<=0:raise Blocked("nonpositive amount")
    return n
def txt(n):return format(dec(n),"f")
def ms():return int(time.time()*1000)
def data(r):
    if not isinstance(r,dict) or r.get("code")!="00000" or "data" not in r:raise Blocked("exchange did not confirm success")
    return r["data"]
def rows(r,key=None,limit=None):
    d=data(r)
    if key:
        if not isinstance(d,dict) or key not in d:raise Blocked("missing response list")
        d=d[key]
        if d is None:d=[]
    if not isinstance(d,list) or any(not isinstance(x,dict) for x in d):raise Blocked("invalid exchange list")
    if limit is not None and len(d)>=limit:raise Blocked("snapshot page full; cannot prove completeness")
    return d

class DemoHTTP:
    """Only Bitget DEMO credentials and paptrading=1; no REAL path or fallback."""
    mode="DEMO"
    def __init__(self,bot,env=None,opener=None):
        if bot not in BOTS:raise Blocked("unknown bot")
        env=os.environ if env is None else env
        if env.get("BITGET_TRIAL_MODE")!="DEMO":raise Blocked("explicit DEMO mode required")
        prefix="BITGET_TRIAL_"+bot.upper()+"_DEMO_"
        self.key,self.secret,self.passphrase=[str(env.get(prefix+k,"")).strip() for k in ("API_KEY","API_SECRET","API_PASSPHRASE")]
        if not all((self.key,self.secret,self.passphrase)):raise Blocked("dedicated DEMO key unavailable")
        if self.key in {env.get("BITGET_API_KEY"),env.get("EXCHANGE_API_KEY")}:raise Blocked("production key reuse prohibited")
        self.account_hash=hashlib.sha256(self.key.encode()).hexdigest()
        self._opener=opener or build_opener(NoRedirect())
    def call(self,method,path,params):
        if (method=="GET" and path not in GET_PATHS) or (method=="POST" and path!=PLACE) or method not in {"GET","POST"}:
            raise Blocked("endpoint is not allowlisted")
        query=urlencode(sorted(params.items())) if method=="GET" else ""
        body=json.dumps(params,separators=(",",":"),ensure_ascii=True) if method=="POST" else ""
        urlpath=path+("?" + query if query else "")
        timestamp=str(ms());payload=timestamp+method+urlpath+body
        sig=base64.b64encode(hmac.new(self.secret.encode(),payload.encode(),hashlib.sha256).digest()).decode()
        req=Request("https://api.bitget.com"+urlpath,method=method,data=body.encode() if method=="POST" else None,
                    headers={"ACCESS-KEY":self.key,"ACCESS-SIGN":sig,"ACCESS-TIMESTAMP":timestamp,
                             "ACCESS-PASSPHRASE":self.passphrase,"Content-Type":"application/json","locale":"en-US","paptrading":"1"})
        try:
            with self._opener.open(req,timeout=8) as r:return json.loads(r.read(2_000_000))
        except Exception as exc:
            # No exception content (may expose signed payload). NEVER retry a POST.
            if method=="POST":raise UnknownResult(type(exc).__name__) from None
            raise Blocked("DEMO read unavailable: "+type(exc).__name__) from None

def get(ex,path,**kw):return ex.call("GET",path,{"productType":PRODUCT,**kw})
def post(ex,params):
    if ex.mode!="DEMO":raise Blocked("non-DEMO transport")
    return ex.call("POST",PLACE,params)

def snapshot(ex):
    if ex.mode!="DEMO":raise Blocked("DEMO only")
    a=[x for x in rows(get(ex,ACCOUNTS)) if str(x.get("marginCoin")).upper()=="USDT"]
    if len(a)!=1:raise Blocked("unique USDT account not confirmed")
    p=[x for x in rows(get(ex,POSITIONS,marginCoin="USDT")) if positive_or_zero(x.get("total"))>0]
    o=rows(get(ex,ORDERS,limit="100"),"entrustedList",100)
    pl=[]
    for k in ("normal_plan","track_plan","profit_loss"):pl+=rows(get(ex,PLANS,planType=k,limit="100"),"entrustedList",100)
    return {"account":a[0],"positions":p,"orders":o,"plans":pl}
def positive_or_zero(v):
    x=dec(v)
    if x<0:raise Blocked("negative quantity")
    return x
def flat(s):return not (s["positions"] or s["orders"] or s["plans"])

@dataclass(frozen=True)
class Plan:
    symbol:str; side:str; qty:str; sl:str; tp:str; max_notional:str
    def validated(self,ex,s):
        if self.symbol not in SYMBOLS or self.side not in {"LONG","SHORT"}:raise Blocked("unsupported symbol/side")
        q,sl,tp,cap=map(positive,(self.qty,self.sl,self.tp,self.max_notional))
        if not flat(s):raise Blocked("account is not verified flat")
        acct=data(get(ex,SINGLE_ACCOUNT,symbol=self.symbol,marginCoin="USDT"))
        if not isinstance(acct,dict) or acct.get("posMode")!="hedge_mode" or acct.get("marginMode")!="isolated" or str(acct.get("marginCoin")).upper()!="USDT":
            raise Blocked("symbol isolated/Hedge mode not confirmed; configure DEMO manually")
        leverage=positive(acct.get("isolatedLongLever" if self.side=="LONG" else "isolatedShortLever"))
        available=positive(acct.get("isolatedMaxAvailable"))
        contracts=rows(get(ex,CONTRACTS,symbol=self.symbol)); c=[x for x in contracts if str(x.get("symbol")).upper()==self.symbol]
        if len(c)!=1 or c[0].get("symbolStatus")!="normal" or c[0].get("quoteCoin")!="USDT":raise Blocked("contract not verified")
        c=c[0]; step=positive(c.get("sizeMultiplier"));tick=positive(c.get("priceEndStep"))*(Decimal(10)**(-int(c["pricePlace"])))
        if q%step or sl%tick or tp%tick or q<positive(c.get("minTradeNum")):raise Blocked("contract quantity or precision invalid")
        if q>positive(c.get("maxMarketOrderQty")):raise Blocked("contract maximum market quantity exceeded")
        quotes=rows(get(ex,MARK,symbol=self.symbol))
        if len(quotes)!=1 or str(quotes[0].get("symbol")).upper()!=self.symbol:raise Blocked("unique quote unavailable")
        mark=positive(quotes[0].get("markPrice"))
        if not (sl<mark<tp if self.side=="LONG" else tp<mark<sl):raise Blocked("bracket is on wrong side of mark")
        notion=q*mark
        if notion>cap or notion<positive(c.get("minTradeUSDT")) or notion/leverage>=available:raise Blocked("outside DEMO trial notional/margin limits")
        # No account margin or leverage change. Existing isolated mode must be
        # confirmed by operator via the symbol-specific account endpoint.
        return {"symbol":self.symbol,"side":self.side,"qty":txt(q),"sl":txt(sl),"tp":txt(tp),"mark":txt(mark),"notional":txt(notion)}

class Ledger:
    """Durable attempt reservation before a POST; one unresolved lifecycle at a time.
    Two attempts per bot maximum, even if rejected. No reset/rearm command.
    """
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=5,isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS attempts (
          client_id TEXT PRIMARY KEY, bot TEXT NOT NULL, account_hash TEXT NOT NULL,
          state TEXT NOT NULL, created_ms INTEGER NOT NULL, plan TEXT NOT NULL,
          order_id TEXT, filled TEXT, close_client_id TEXT, close_order_id TEXT,
          updated_ms INTEGER NOT NULL)""")
    def reserve(self,bot,key_hash,plan):
        if bot not in BOTS:raise Blocked("unknown bot")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.db.execute("SELECT COUNT(*) FROM attempts WHERE bot=?",(bot,)).fetchone()[0]>=2:raise Blocked("two-attempt cap reached")
            if self.db.execute("SELECT COUNT(*) FROM attempts WHERE state NOT IN ('CLOSED_VERIFIED','REJECTED_VERIFIED')").fetchone()[0]:raise Blocked("another attempt unresolved")
            if self.db.execute("SELECT COUNT(*) FROM attempts WHERE bot<>? AND account_hash=?",(bot,key_hash)).fetchone()[0]:raise Blocked("DEMO key already assigned to other bot")
            cid="trial-"+uuid.uuid4().hex[:24];t=ms()
            self.db.execute("INSERT INTO attempts(client_id,bot,account_hash,state,created_ms,plan,updated_ms) VALUES(?,?,?,?,?,?,?)",(cid,bot,key_hash,"ENTRY_RESERVED",t,json.dumps(plan),t));self.db.execute("COMMIT");return cid
        except Exception:
            self.db.execute("ROLLBACK");raise
    def get(self,cid):
        self.db.row_factory=sqlite3.Row
        row=self.db.execute("SELECT * FROM attempts WHERE client_id=?",(cid,)).fetchone()
        if row is None:raise Blocked("unknown trial")
        return dict(row)
    def update(self,cid,expected,state,**fields):
        if set(fields)-{"order_id","filled","close_client_id","close_order_id"}:raise Blocked("invalid ledger field")
        keys={"state":state,"updated_ms":ms(),**fields}
        cur=self.db.execute("UPDATE attempts SET "+",".join(k+"=?" for k in keys)+" WHERE client_id=? AND state=?",(*keys.values(),cid,expected))
        if cur.rowcount!=1:raise Blocked("ledger state changed")
    def summary(self):
        return [(str(r[0]),str(r[1]),int(r[2])) for r in self.db.execute("SELECT bot,state,COUNT(*) FROM attempts GROUP BY bot,state")]
    def close(self):self.db.close()

def protection_verified(s,plan,qty):
    match=[p for p in s["positions"] if str(p.get("symbol")).upper()==plan["symbol"] and str(p.get("holdSide")).upper()==plan["side"]]
    if len(s["positions"])!=1 or len(match)!=1 or dec(match[0].get("total"))!=dec(qty):return False
    # Prefer explicit native position protection IDs and trigger prices.
    pos=match[0]
    try:
        return bool(pos.get("stopLossId") and pos.get("takeProfitId") and dec(pos.get("stopLoss"))==dec(plan["sl"]) and dec(pos.get("takeProfit"))==dec(plan["tp"]))
    except Blocked:return False

class ExecutionTrial:
    def __init__(self,ledger,exchange,bot):
        if exchange.mode!="DEMO" or bot not in BOTS:raise Blocked("only isolated DEMO transport")
        self.ledger,self.ex,self.bot=ledger,exchange,bot
    def submit(self,plan,confirm):
        if confirm!="DEMO-ONLY":raise Blocked("explicit DEMO submission confirmation required")
        s=snapshot(self.ex);p=plan.validated(self.ex,s)
        cid=self.ledger.reserve(self.bot,self.ex.account_hash,p)
        # Use isolated DEMO only. No changes to leverage/margin/position mode.
        req={"symbol":p["symbol"],"productType":PRODUCT,"marginMode":"isolated","marginCoin":"USDT","size":p["qty"],
             "side":"buy" if p["side"]=="LONG" else "sell","tradeSide":"open","orderType":"market","clientOid":cid,
             "presetStopLossPrice":p["sl"],"presetStopSurplusPrice":p["tp"],"presetStopLossExecutePrice":"0","presetStopSurplusExecutePrice":"0"}
        try:
            ans=data(post(self.ex,req))
            oid=str(ans.get("orderId") or "") if isinstance(ans,dict) else ""
            if not oid:raise UnknownResult("no order id")
            self.ledger.update(cid,"ENTRY_RESERVED","ENTRY_ACK",order_id=oid)
        except Exception:
            self.ledger.update(cid,"ENTRY_RESERVED","ENTRY_UNKNOWN")
        return cid
    def reconcile(self,cid):
        rec=self.ledger.get(cid);self._scope(rec);p=json.loads(rec["plan"]);state=rec["state"]
        if state in {"CLOSED_VERIFIED","REJECTED_VERIFIED"}:return state
        if state in {"ENTRY_RESERVED","ENTRY_UNKNOWN","ENTRY_ACK","ENTRY_PENDING","ENTRY_PARTIAL","PROTECTION_UNVERIFIED","MANAGE_ONLY"}:
            order=data(get(self.ex,DETAIL,symbol=p["symbol"],clientOid=cid))
            if not isinstance(order,dict) or order.get("clientOid")!=cid or str(order.get("symbol")).upper()!=p["symbol"]:raise Blocked("entry identity not confirmed")
            oid=str(order.get("orderId") or "")
            if not oid or (rec["order_id"] and oid!=rec["order_id"]):raise Blocked("entry orderId mismatch")
            filled=positive_or_zero(order.get("baseVolume"));status=str(order.get("state") or order.get("status") or "").lower()
            if filled>dec(p["qty"]):raise Blocked("fill exceeds request")
            if status in {"live","new","partially_filled","partial-fill"}:
                nxt="ENTRY_PARTIAL" if filled>0 else "ENTRY_PENDING"
            elif status in {"canceled","cancelled","filled"}:
                if filled==0:
                    if status=="filled" or not flat(snapshot(self.ex)):raise Blocked("unverified canceled/flat state")
                    nxt="REJECTED_VERIFIED"
                else:
                    s=snapshot(self.ex)
                    if flat(s):
                        return self._verify_roundtrip(rec,p,filled,oid)
                    nxt="MANAGE_ONLY" if protection_verified(s,p,filled) else "PROTECTION_UNVERIFIED"
            else:raise Blocked("unrecognized order state")
            self.ledger.update(cid,state,nxt,order_id=oid,filled=txt(filled));return nxt
        if state in {"CLOSE_RESERVED","CLOSE_UNKNOWN","CLOSE_ACK","CLOSE_PENDING","CLOSE_UNRESOLVED"}:
            close=data(get(self.ex,DETAIL,symbol=p["symbol"],clientOid=rec["close_client_id"]))
            if not isinstance(close,dict) or close.get("clientOid")!=rec["close_client_id"] or str(close.get("symbol")).upper()!=p["symbol"]:raise Blocked("close identity not confirmed")
            oid=str(close.get("orderId") or "")
            if not oid or (rec["close_order_id"] and oid!=rec["close_order_id"]):raise Blocked("close orderId mismatch")
            status=str(close.get("state") or close.get("status") or "").lower()
            if status in {"live","new","partially_filled","partial-fill"}:
                self.ledger.update(cid,state,"CLOSE_PENDING",close_order_id=oid);return "CLOSE_PENDING"
            if status in {"filled","canceled","cancelled"}:
                if flat(snapshot(self.ex)):
                    return self._verify_roundtrip(rec,p,positive(rec["filled"]),rec["order_id"])
                self.ledger.update(cid,state,"CLOSE_UNRESOLVED",close_order_id=oid);return "CLOSE_UNRESOLVED"
            raise Blocked("unknown close order status")
        raise Blocked("unknown audit state")
    def request_demo_close(self,cid,confirm):
        if confirm!="DEMO-ONLY":raise Blocked("explicit DEMO submission confirmation required")
        rec=self.ledger.get(cid);self._scope(rec);p=json.loads(rec["plan"])
        if rec["state"] not in {"MANAGE_ONLY","PROTECTION_UNVERIFIED"}:raise Blocked("no independently verified entry")
        s=snapshot(self.ex)
        match=[x for x in s["positions"] if str(x.get("symbol")).upper()==p["symbol"] and str(x.get("holdSide")).upper()==p["side"]]
        if len(s["positions"])!=1 or len(match)!=1 or s["orders"]:raise Blocked("ambiguous exposure or pending order")
        q=positive(match[0].get("total"))
        if q>positive(rec["filled"]):raise Blocked("external added exposure")
        close_cid="trial-close-"+uuid.uuid4().hex[:20]
        self.ledger.update(cid,rec["state"],"CLOSE_RESERVED",close_client_id=close_cid)
        req={"symbol":p["symbol"],"productType":PRODUCT,"marginMode":"isolated","marginCoin":"USDT","size":txt(q),
             "side":"buy" if p["side"]=="LONG" else "sell","tradeSide":"close","orderType":"market","clientOid":close_cid}
        try:
            ans=data(post(self.ex,req));oid=str(ans.get("orderId") or "") if isinstance(ans,dict) else ""
            if not oid:raise UnknownResult("no close order id")
            self.ledger.update(cid,"CLOSE_RESERVED","CLOSE_ACK",close_order_id=oid)
        except Exception:
            self.ledger.update(cid,"CLOSE_RESERVED","CLOSE_UNKNOWN")
        return self.ledger.get(cid)["state"]

    def _verify_roundtrip(self,rec,p,filled,oid):
        # GET position history confirms a unique complete full-size round trip
        # since reservation. Ambiguity remains blocked; partial TP isn't a round trip.
        r=rows(get(self.ex,HISTORY,symbol=p["symbol"],startTime=str(rec["created_ms"]-2000),endTime=str(ms()),limit="100"),"list",100)
        def matches(x):
            try:return str(x.get("symbol")).upper()==p["symbol"] and str(x.get("holdSide")).upper()==p["side"] and int(x.get("ctime",0))>=rec["created_ms"]-2000 and dec(x.get("openTotalPos"))==filled and dec(x.get("closeTotalPos"))==filled and numvalid(x.get("netProfit"))
            except (Blocked,TypeError,ValueError):return False
        found=[x for x in r if matches(x)]
        if len(found)!=1:raise Blocked("unique complete exchange position history not confirmed")
        if not flat(snapshot(self.ex)):raise Blocked("exposure or pending plan still exists")
        self.ledger.update(rec["client_id"],rec["state"],"CLOSED_VERIFIED",order_id=oid,filled=txt(filled));return "CLOSED_VERIFIED"
    def _scope(self,r):
        if r["bot"]!=self.bot or r["account_hash"]!=self.ex.account_hash:raise Blocked("account/engine mismatch")
def numvalid(x):
    try:dec(x);return True
    except Blocked:return False
