"""STAGED E2 V3.2 Classic Bitget execution primitives.
No scheduler/automatic start; PAPER runtime never imports this module. Before routing
real orders, validate demo behavior (preset SL, native SL fill recovery, funding,
partial close, restart) and obtain explicit operator approval. Never reuse PAPER state.
"""
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING
from pathlib import Path
from copy import deepcopy
import fcntl,json,math,os,time,uuid
from . import basket_grid_e2 as e2
from . import grid_live_gate as gate
from .sentinel_live import enabled

D=Decimal
SYMBOL="BTCUSDT"
PRODUCT="USDT-FUTURES"
LIVE_PATH="/data/btc_e2_v32_LIVE.json"
# Build-time safety lock: intentionally not an environment toggle.
# Unlock only in a reviewed release with integration/recovery tests.
LIVE_EXECUTION_ENABLED=False

def dec(x,*,positive=False):
    z=D(str(x))
    if not z.is_finite() or (positive and z<=0):raise ValueError("invalid numeric evidence")
    return z

def fmt(x):return format(x,"f")

def quant(v,tick,up=False):
    return (dec(v)/tick).to_integral_value(rounding=ROUND_CEILING if up else ROUND_FLOOR)*tick

@dataclass(frozen=True)
class Contract:
    tick:D
    step:D
    min_qty:D
    min_notional:D
    fee:D
    @classmethod
    def from_bitget(cls,info):
        if info.get("symbol")!=SYMBOL or info.get("baseCoin")!="BTC" or info.get("quoteCoin")!="USDT":
            raise ValueError("wrong contract")
        places=int(info["pricePlace"])
        if not 0<=places<=10:raise ValueError("invalid price precision")
        return cls(dec(info["priceEndStep"],positive=True)*D(10)**(-places),dec(info["sizeMultiplier"],positive=True),
                   dec(info["minTradeNum"],positive=True),dec(info["minTradeUSDT"],positive=True),
                   max(dec(info["takerFeeRate"]),dec(e2.COST)))
    def quantity(self,cap,price,stop):
        q=quant(cap,self.step)
        if q<self.min_qty or q*min(price,stop)<self.min_notional:raise ValueError("below exchange minimum")
        return q

def active_qty(a):
    return sum((dec(q) for q in a["qty_levels"][:len(a["fills"])]),D(0))-sum((dec(x["qty"]) for x in a.get("close_fills",[])),D(0))

def live_values(a,p,exit_fee):
    """Use actual entries and fees; funding is accepted only from verified ledger."""
    if a.get("close_fills"):raise RuntimeError("exit already in progress")
    qs=[dec(q,positive=True) for q in a["qty_levels"][:len(a["fills"])]]
    es=[dec(x,positive=True) for x in a["fills"]];fees=[dec(x) for x in a["entry_fees"]]
    if len(qs)!=len(es) or len(fees)!=len(es):raise ValueError("incomplete entry evidence")
    p,stop,rate=dec(p,positive=True),dec(a["stop"],positive=True),dec(exit_fee)
    q=sum(qs);gross=sum(z*a["d"]*(p-x) for z,x in zip(qs,es))
    risk=sum(z*abs(x-stop) for z,x in zip(qs,es))+sum(fees)+q*stop*rate
    net=gross-sum(fees)-q*p*rate+dec(a.get("funding_net",0))
    return dict(qty=q,avg=sum(x*z for x,z in zip(es,qs))/q,net=net,risk=risk,r=net/risk)

def payload(intent):
    action=intent["action"];side=intent["side"]
    if action not in ("OPEN","ADD","CLOSE") or side not in ("long","short"):raise ValueError("invalid action")
    out=dict(symbol=SYMBOL,productType=PRODUCT,marginMode="crossed",marginCoin="USDT",
             size=intent["qty"],clientOid=intent["clientOid"],side="buy" if side=="long" else "sell",
             tradeSide="close" if action=="CLOSE" else "open")
    if action=="CLOSE":out["orderType"]="market"
    else:out.update(orderType="limit",force="ioc",price=intent["price"],presetStopLossPrice=intent["stop"])
    return out

def propose(book,s,quote,now,contract,available):
    """Read-only decision; produces one intent, never mutates the real-fill ledger."""
    if book.get("pending") or book.get("quarantine"):return None,"RECONCILE_FIRST"
    p=dec(quote["price"],positive=True)
    if not 0<=now-float(quote["time"])<=15:return None,"STALE_QUOTE"
    a=book.get("basket")
    intent=None
    if a:
        n=len(a["fills"]);d=a["d"];side="long" if d==1 else "short"
        if a.get("close_fills"):
            action="CLOSE";reason="EXIT_REMAINDER"
        else:
            v=live_values(a,p,contract.fee)
            action="CLOSE" if d*(p-dec(a["stop"]))<=0 or v["net"]<=-dec(a["risk"]) or v["r"]>dec(e2.target(a)) else None
            reason="STOP_OR_TP" if action else "WAIT_GRID"
        if action=="CLOSE":
            q=active_qty(a)
            if q<=0 or quant(q,contract.step)!=q:return None,"POSITION_RECONCILE"
            return dict(action="CLOSE",side=side,qty=fmt(q),reason=reason,clientOid="E232"+uuid.uuid4().hex[:26]),reason
        if n>=e2.CAP:return None,"FULL"
        if d*(p-dec(a["levels"][n]))>0:return None,"WAIT_GRID"
        if v["r"]>-dec(a["add_gates"][n-1]):return None,"WAIT_LOSS_GATE"
        if now-a["times"][-1]<a["add_delays"][n-1]:return None,"WAIT_ADD_TIME"
        plan=deepcopy(a);action="ADD";slot=n
    else:
        # Same new-entry signal and plan as PAPER; no stale candle or repeated bar.
        if s.get("bar_ms")!=e2.ENTRY_BAR_MS or s.get("bar")!=(int(now*1000)//e2.ENTRY_BAR_MS-1)*e2.ENTRY_BAR_MS:
            return None,"STALE_SIGNAL"
        if book.get("used")==s["bar"] or now<book.get("cooldown",0):return None,"WAIT_NEW_BAR"
        temp=dict(cash=float(available),legs={},closed=0,cooldown=0)
        event=e2.advance(temp,s,float(p),now,leverage=20.)
        if not event.startswith("OPEN"):return None,event
        plan=temp["basket"];d=plan["d"];side="long" if d==1 else "short";slot=0;action="OPEN"
    # Do not chase above the decision price (LONG) or below it (SHORT).
    limit=quant(p,contract.tick,up=d==-1)
    if action=="OPEN":
        stop=quant(plan["stop"],contract.tick,up=d==1)  # never wider than original stop
        plan["stop"]=float(stop)
    else:stop=dec(plan["stop"],positive=True)
    if d*(limit-stop)<=0:return None,"STOP_ALREADY_CROSSED"
    amount,lever=dec(plan["amounts"][slot]),dec(plan["leverage"])
    risk_cap=dec(plan["risk_levels"][slot])
    unit=abs(limit-stop)+contract.fee*(limit+stop)
    raw=min(dec(plan["qty_levels"][slot]),amount*lever/limit,risk_cap/unit)
    # Reserve conservative costs; no upward quantity rounding.
    try:q=contract.quantity(raw,limit,stop)
    except ValueError:return None,"BELOW_EXCHANGE_MIN"
    if q*limit/lever+q*unit>dec(available):return None,"INSUFFICIENT_FREE_MARGIN"
    if action=="OPEN" and dec(plan["planned_margin"])+dec(plan["risk"])>dec(available):return None,"INSUFFICIENT_FULL_PLAN"
    intent=dict(action=action,side=side,qty=fmt(q),price=fmt(limit),stop=fmt(stop),slot=slot,
                risk_cap=float(risk_cap),bar=s["bar"],clientOid="E232"+uuid.uuid4().hex[:26],plan=plan,
                fee_rate=float(contract.fee))
    return intent,action

def confirmed_fill(detail,rows,intent):
    """Return verified base-quantity, weighted entry, real USDT fee, exchange trade IDs.
    Acknowledgment or priceAvg alone is never sufficient.
    """
    if detail.get("clientOid")!=intent["clientOid"] or detail.get("symbol")!=SYMBOL or detail.get("state") not in ("filled","canceled","cancelled"):
        raise ValueError("order not terminal or identity mismatch")
    qty=dec(detail["baseVolume"])
    if qty<0 or qty>dec(intent["qty"]):raise ValueError("unexpected filled quantity")
    if qty==0:
        if detail.get("state")=="filled" or rows:raise ValueError("inconsistent zero fill")
        return None
    if not rows or len(rows)>=100:raise ValueError("incomplete fill page")
    oid=str(detail["orderId"]);ids=set();total=cost=fees=D(0)
    expect_trade="close" if intent["action"]=="CLOSE" else "open"
    expect_side="buy" if intent["side"]=="long" else "sell"
    for row in rows:
        tid=str(row.get("tradeId") or "")
        if not tid or tid in ids or str(row.get("orderId"))!=oid or row.get("symbol")!=SYMBOL or row.get("tradeSide")!=expect_trade:
            raise ValueError("fill identity mismatch")
        # Bitget hedge-mode order direction is verified on order detail; fill-side may describe execution side.
        ids.add(tid);z=dec(row["baseVolume"],positive=True);px=dec(row["price"],positive=True)
        total+=z;cost+=z*px
        details=row.get("feeDetail")
        if not isinstance(details,list) or not details:raise ValueError("fee evidence missing")
        for f in details:
            if f.get("feeCoin")!="USDT":raise ValueError("non-USDT fee requires conversion evidence")
            fees+=abs(dec(f["totalFee"]))  # conservative (no rebate credit)
    if total!=qty:raise ValueError("partial fill evidence")
    if detail.get("side")!=expect_side or detail.get("tradeSide")!=expect_trade or detail.get("posSide")!=intent["side"]:
        raise ValueError("order side mismatch")
    return dict(qty=fmt(total),price=fmt(cost/total),fee=fmt(fees),orderId=oid,tradeIds=sorted(ids))

def stop_covered(a,plans,actual):
    """Accept only matching native loss protection for the confirmed owned side and size."""
    q=dec(actual,positive=True);side="long" if a["d"]==1 else "short"
    stop=dec(a["stop"],positive=True)
    if not isinstance(plans,list) or len(plans)>=100:return False
    matching=[r for r in plans if r.get("symbol")==SYMBOL and
              (r.get("holdSide") or r.get("posSide"))==side and
              r.get("planType") in ("loss_plan","pos_loss") and dec(r["triggerPrice"])==stop]
    if len(matching)!=len(plans):return False
    full=[r for r in matching if r["planType"]=="pos_loss"]
    if full:return len(matching)==len(full)==1
    return sum((dec(r["size"]) for r in matching),D(0))==q

def reconcile_position(book,rows,plans):
    active=[r for r in rows if dec(r["total"])!=0]
    a=book.get("basket")
    if not a:return not active and not plans
    if len(active)!=1:return False
    row=active[0];q=active_qty(a)
    if row.get("symbol")!=SYMBOL or row.get("holdSide")!=("long" if a["d"]==1 else "short") or row.get("posMode")!="hedge_mode" or dec(row["total"])!=q:return False
    if not a.get("close_fills"):
        average=sum(dec(e)*dec(z) for e,z in zip(a["fills"],a["qty_levels"]))/q
        if not math.isclose(float(average),float(row["openPriceAvg"]),rel_tol=1e-5):return False
    return stop_covered(a,plans,q)

def apply_fill(book,intent,fill,now):
    """Commit exchange evidence even when anomalous; quarantine rather than hiding exposure."""
    if fill is None:
        if intent["action"]=="OPEN":book["used"]=intent["bar"]
        book.pop("pending",None);return
    qty=dec(fill["qty"],positive=True);price=dec(fill["price"],positive=True);fee=dec(fill["fee"])
    action=intent["action"];a=book.get("basket")
    if action in ("OPEN","ADD"):
        if action=="OPEN":
            a=deepcopy(intent["plan"]);a.update(fills=[],times=[],entry_fees=[],fill_ids=[],close_fills=[],funding_net=0.)
            book["basket"]=a;book["used"]=intent["bar"]
        slot=len(a["fills"])
        if slot!=intent["slot"]:raise RuntimeError("unexpected fill slot")
        a["qty_levels"][slot]=float(qty);a["fills"].append(float(price));a["times"].append(now)
        a["entry_fees"].append(float(fee));a["fill_ids"].append(fill)
        risk=qty*abs(price-dec(a["stop"]))+fee+qty*dec(a["stop"])*dec(intent["fee_rate"])
        if (a["d"]*(price-dec(intent["price"]))>0 or a["d"]*(price-dec(a["stop"]))<=0
            or risk>dec(intent["risk_cap"])+D("0.00000001") or qty*price/dec(a["leverage"])>dec(a["amounts"][slot])+D("0.00000001")):
            book["quarantine"]="FILLED_OUTSIDE_PLAN"
    else:
        if not a or qty>active_qty(a):raise RuntimeError("unexpected closing evidence")
        a.setdefault("close_fills",[]).append(fill)
        if active_qty(a)==0:
            q=sum(dec(x) for x in a["qty_levels"][:len(a["fills"])])
            gross=a["d"]*(sum(dec(f["qty"])*dec(f["price"]) for f in a["close_fills"])-sum(dec(x)*dec(z) for x,z in zip(a["fills"],a["qty_levels"])))
            cost=sum(dec(x) for x in a["entry_fees"])+sum(dec(f["fee"]) for f in a["close_fills"])
            book.setdefault("history",[]).append(dict(entry_fills=a["fill_ids"],exit_fills=a["close_fills"],
                 count=len(a["fills"]),qty=fmt(q),gross=fmt(gross),fees=fmt(cost),
                 net_before_funding=fmt(gross-cost),funding_status="RECONCILE_REQUIRED",closed=now))
            book["basket"]=None
            # Funding and native-stop reconciliation must be completed before a subsequent round.
            book["quarantine"]="CLOSED_PENDING_FUNDING_RECONCILIATION"
    book.pop("pending",None)

class Journal:
    """Separate exclusive LIVE journal; never reads or writes the PAPER ledger."""
    def __init__(self,path=LIVE_PATH):
        self.path=Path(path)
        if "PAPER" in self.path.name.upper():raise ValueError("refusing PAPER path")
        self.lock=open(str(self.path)+".lock","a")
        fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.book=json.loads(self.path.read_text()) if self.path.exists() else {"basket":None,"history":[]}
    def save(self):
        tmp=self.path.with_suffix(".tmp")
        with tmp.open("w") as f:
            json.dump(self.book,f,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,self.path)
        fd=os.open(self.path.parent,os.O_DIRECTORY)
        try:os.fsync(fd)
        finally:os.close(fd)
    def close(self):self.lock.close()

class StagedBitget:
    """Explicit future transport. Not wired to run(); no automatic activation.
    Only manually reviewed candidates can call write; pending persists before submission.
    """
    def __init__(self,config,conn,journal,paper_book,confirmation):
        self.c=config;self.conn=conn;self.journal=journal;self.paper_book=paper_book;self.confirmation=confirmation
    def armed(self,now):
        return LIVE_EXECUTION_ENABLED and self.conn.paper is False and enabled(self.c) and gate.arm_allowed(self.paper_book,now,self.confirmation)
    async def api(self,endpoint,write=False,**params):
        if write and not self.armed(time.time()):raise RuntimeError("E2 LIVE not armed")
        params.setdefault("productType",PRODUCT)
        result=await self.conn._private("v2/mix/"+endpoint,"POST" if write else "GET",params)
        if result.get("code")!="00000" or result.get("data") is None:raise RuntimeError("unconfirmed Bitget response")
        return result["data"]
    async def inventory(self):
        positions=await self.api("position/all-position",marginCoin="USDT")
        orders=await self.api("order/orders-pending")
        plans=await self.api("order/orders-plan-pending",symbol=SYMBOL,planType="profit_loss",limit="100")
        normal=await self.api("order/orders-plan-pending",symbol=SYMBOL,planType="normal_plan",limit="100")
        account=await self.api("account/account",symbol=SYMBOL,marginCoin="USDT")
        if not isinstance(positions,list) or not isinstance(orders,dict) or "entrustedList" not in orders or orders["entrustedList"] not in (None,[]):
            raise RuntimeError("position/order inventory incomplete or nonempty")
        if "entrustedList" not in plans or "entrustedList" not in normal or normal["entrustedList"]:raise RuntimeError("unconfirmed or existing entry plans")
        if account.get("posMode")!="hedge_mode" or account.get("marginMode")!="crossed" or dec(account["crossedMarginLeverage"])!=D(20):
            raise RuntimeError("Bitget mode/leverage mismatch")
        return positions,plans["entrustedList"] or [],account
    async def submit(self,intent):
        if not self.armed(time.time()):raise RuntimeError("E2 LIVE not armed")
        b=self.journal.book
        if b.get("pending") or b.get("quarantine"):raise RuntimeError("reconciliation required")
        positions,plans,account=await self.inventory()
        if not reconcile_position(b,positions,plans):raise RuntimeError("ownership/protection mismatch")
        if intent["action"]!="CLOSE" and dec(account["available"])<=0:raise RuntimeError("no available margin")
        b["pending"]=deepcopy(intent);self.journal.save()
        # Never retry an uncertain POST. Query by persisted clientOid instead.
        response=await self.api("order/place-order",True,**payload(intent))
        b["pending"]["orderId"]=str(response["orderId"]);self.journal.save()
        return response
    async def reconcile_pending(self,now):
        b=self.journal.book;intent=b.get("pending")
        if not intent:return "NO_PENDING"
        detail=await self.api("order/detail",symbol=SYMBOL,clientOid=intent["clientOid"])
        if detail.get("state") not in ("filled","canceled","cancelled"):return "WAIT_TERMINAL"
        rows=[]
        if dec(detail["baseVolume"])>0:
            data=await self.api("order/fills",symbol=SYMBOL,orderId=str(detail["orderId"]),limit="100")
            rows=data["fillList"]
        fill=confirmed_fill(detail,rows,intent)
        apply_fill(b,intent,fill,now);self.journal.save()
        if b.get("basket"):
            positions,plans,_=await self.inventory()
            if not reconcile_position(b,positions,plans):
                b["quarantine"]="OWNERSHIP_OR_NATIVE_STOP_UNVERIFIED";self.journal.save()
        return "FILL_RECONCILED" if fill else "NO_FILL"
