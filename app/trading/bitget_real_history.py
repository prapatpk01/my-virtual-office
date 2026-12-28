"""Private Bitget Classic USDT-futures reports, authenticated GET only.
No order/exchange configuration functions, no persistence or PAPER journal edits.
"""
from __future__ import annotations
import asyncio, os, re, time
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation

PRODUCT="USDT-FUTURES"
KEYS=("BITGET_API_KEY","BITGET_API_SECRET","BITGET_API_PASSPHRASE")
TRUE={"1","true","yes","on"}; FALSE={"0","false","no","off"}
LIMIT=100; MAX_PAGES=3; DAYS=7
# Explicit allowlist, independent private client. Never call a write method.
SPEC={
 "closed":("privateMixGetV2MixPositionHistoryPosition","list","positionId",{}),
 "fills":("privateMixGetV2MixOrderFills","fillList","tradeId",{}),
 "history_orders":("privateMixGetV2MixOrderOrdersHistory","entrustedList","orderId",{}),
 "orders":("privateMixGetV2MixOrderOrdersPending","entrustedList","orderId",{}),
 "trigger":("privateMixGetV2MixOrderOrdersPlanPending","entrustedList","orderId",{"planType":"normal_plan"}),
 "trailing":("privateMixGetV2MixOrderOrdersPlanPending","entrustedList","orderId",{"planType":"track_plan"}),
 "protection":("privateMixGetV2MixOrderOrdersPlanPending","entrustedList","orderId",{"planType":"profit_loss"}),
 "positions":("privateMixGetV2MixPositionAllPosition",None,None,{"marginCoin":"USDT"}),
 "account":("privateMixGetV2MixAccountAccounts",None,None,{})
}
GROUPS={"history":("closed",),"fills":("fills",),"orders":("history_orders",),"check":("account","positions","orders","trigger","trailing","protection")}
def num(x):
    if x is None or x=="":return None
    try:
        s=str(x)
        if len(s)>45:return None
        n=Decimal(s)
        if not n.is_finite() or abs(n)>Decimal("1e20") or (n!=0 and abs(n)<Decimal("1e-20")):return None
        return n
    except (InvalidOperation,ValueError,TypeError):return None

def nfmt(x):
    n=num(x)
    if n is None:return "N/A"
    return format(n,"f").rstrip("0").rstrip(".") if n and abs(n)<Decimal("1e-8") else (f"{n:,.8f}".rstrip("0").rstrip(".") if n else "0")
def safe(x, maxlen=40):
    s=str(x or "")
    return s[:maxlen] if re.fullmatch(r"[A-Za-z0-9_.:/-]{1,100}",s) else "N/A"
def stamp(x):
    try:
        t=int(x)
        if t<1_500_000_000_000 or t>4_000_000_000_000:return "N/A"
        return datetime.fromtimestamp(t/1000,timezone.utc).strftime("%m-%d %H:%M:%S")
    except (TypeError,ValueError,OverflowError,OSError):return "N/A"
def row_time(r,section):
    if section=="closed":return r.get("utime",r.get("uTime"))
    if section=="history_orders":return r.get("uTime") or r.get("cTime")
    return r.get("cTime")
def time_number(r,section):
    try:return int(row_time(r,section))
    except (TypeError,ValueError):return 0
def _factory(cfg):
    from ccxt.async_support import bitget
    return bitget(cfg)

def parse_response(response,key):
    if not isinstance(response,dict) or response.get("code")!="00000":raise ValueError("API response")
    data=response.get("data")
    if key is not None:
        if not isinstance(data,dict) or key not in data:raise ValueError("missing list")
        rows=data[key]
        if rows is None:rows=[]
        cursor=data.get("endId")
    else:rows=data;cursor=None
    if not isinstance(rows,list) or any(not isinstance(x,dict) for x in rows):raise ValueError("bad rows")
    return rows,cursor

async def _section(exchange,name,start,end):
    method,key,identity,extra=SPEC[name]
    bound={"startTime":str(start),"endTime":str(end)} if name in {"closed","fills","history_orders"} else {}
    params={"productType":PRODUCT,**extra,**bound,**({"limit":str(LIMIT)} if key else {})}
    rows=[]; ids={}; cursors=set(); cursor=None
    for page in range(MAX_PAGES):
        reply=await getattr(exchange,method)({**params,**({"idLessThan":cursor} if cursor else {})})
        data,next_id=parse_response(reply,key)
        if key and len(data)>LIMIT:raise ValueError("oversize page")
        for r in data:
            if name in {"closed","positions","account","history_orders","orders"} and str(r.get("marginCoin","")).upper()!="USDT":
                # Accounts can contain multiple collateral rows; no foreign currency is added.
                if name=="account":continue
                raise ValueError("unexpected collateral")
            if name in {"closed","fills","history_orders"}:
                t=time_number(r,name)
                if not start<=t<=end:raise ValueError("out-of-window timestamp")
            if identity:
                ident=safe(r.get(identity),100)
                if ident=="N/A":raise ValueError("missing id")
                if ident in ids:
                    if ids[ident]!=r:raise ValueError("conflicting duplicate")
                    continue
                ids[ident]=r
            rows.append(r)
        if not key or len(data)<LIMIT:
            return {"status":"ok","rows":rows}
        # Fills cursor is tradeId; other history endpoints return endId.
        nxt=next_id if next_id else (data[-1].get(identity) if name=="fills" and data else None)
        nxt=safe(nxt,100)
        if nxt=="N/A" or nxt==cursor or nxt in cursors:break
        cursors.add(nxt);cursor=nxt
    return {"status":"incomplete","rows":rows}

async def read(kind,env=None,*,factory=None,now_ms=None,deadline=18,target="real",allow_live_read=False):
    """REAL reports explicitly target REAL GETs, independent of the bot demo execution flag.
    Demo reads require an explicit target="demo" and a configured demo flag. No fallback."""
    env=os.environ if env is None else env
    if kind not in GROUPS:raise ValueError("unknown report")
    end=int(now_ms if now_ms is not None else time.time()*1000);start=end-DAYS*86400000
    result={"kind":kind,"mode":"UNKNOWN","start":start,"end":end,"sections":{}}
    paper=env.get("PAPER_TRADING","").strip().lower()
    demo=env.get("BITGET_DEMO","false").strip().lower()
    armed=env.get("BITGET_LIVE_ARMED","false").strip().lower()
    def blocked(reason):
        result["error"]=reason;return result
    live_read=allow_live_read and paper in FALSE and env.get("TRADING_MODE","").strip().lower()=="live" and target=="real" and demo in FALSE
    if not live_read:
        if paper not in TRUE or armed not in FALSE:return blocked("PAPER/unarmed required")
        if env.get("TRADING_MODE","").strip().lower()=="live":return blocked("PAPER mode required")
    if env.get("BITGET_PRODUCT_TYPE",PRODUCT).strip().upper()!=PRODUCT:return blocked("Classic USDT-FUTURES only")
    if demo not in TRUE|FALSE:return blocked("invalid demo flag")
    if target not in {"real","demo"} or (target=="demo" and demo not in TRUE):return blocked("invalid explicit report target")
    result["mode"]="DEMO" if target=="demo" else "REAL"
    creds=[env.get(k,"").strip() for k in KEYS]
    if not all(creds):return blocked("credentials not configured")
    exchange=None
    try:
        exchange=(factory or _factory)({"apiKey":creds[0],"secret":creds[1],"password":creds[2],"verbose":False,"enableRateLimit":True,"timeout":4000,"options":{"defaultType":"swap","defaultSubType":"linear"},**({"headers":{"paptrading":"1"}} if target=="demo" else {})})
        async with asyncio.timeout(deadline):
            for section in GROUPS[kind]:
                try:
                    part=await _section(exchange,section,start,end)
                    if section=="positions" and any(num(r.get("total")) is None or num(r.get("total"))<0 for r in part["rows"]):raise ValueError("invalid position total")
                    if section=="account" and (len(part["rows"])!=1 or num(part["rows"][0].get("accountEquity")) is None or num(part["rows"][0].get("available")) is None):raise ValueError("invalid account snapshot")
                    if section=="closed" and any(num(r.get("netProfit")) is None for r in part["rows"]):raise ValueError("missing net")
                    result["sections"][section]=part
                except Exception as exc:
                    result["sections"][section]={"status":"unavailable","detail":type(exc).__name__,"rows":[]}
    except Exception as exc:
        result["error"]=type(exc).__name__
    finally:
        if exchange is not None:
            try:await asyncio.wait_for(exchange.close(),3)
            except Exception:pass
    for section in GROUPS[kind]:
        result["sections"].setdefault(section,{"status":"unavailable","detail":"not completed","rows":[]})
    return result

def rows_summary(r,section):
    part=r["sections"].get(section,{"status":"unavailable","rows":[]})
    rows=part["rows"]; state=part["status"]
    return rows, state

def flat_verified(r):
    if r.get("kind")!="check" or r.get("error") or r.get("mode") not in {"REAL","DEMO"}:return False
    if any(rows_summary(r,k)[1]!="ok" for k in GROUPS["check"]):return False
    return all(num(x.get("total"))==0 for x in rows_summary(r,"positions")[0]) and not any(rows_summary(r,k)[0] for k in ("orders","trigger","trailing","protection"))

def audit_line(r):
    info=[]
    for k in GROUPS[r["kind"]]:
        rows,status=rows_summary(r,k)
        count=sum(num(x.get("total"))>0 for x in rows if num(x.get("total")) is not None) if k=="positions" else len(rows)
        info.append(f"{k}={status}:{count}" if status in {"ok","incomplete"} else f"{k}=unavailable")
    context=""
    if r["kind"]=="check":
        accounts,state=rows_summary(r,"account")
        available=num(accounts[0].get("available")) if state=="ok" and len(accounts)==1 else None
        context=" | funded="+(str(available>0) if available is not None else "UNKNOWN")+" flat_verified="+str(flat_verified(r))
    return f"[BITGET REAL REPORT] {r['mode']} {r['kind']} | "+" ".join(info)+context+" | GET only; no execution state changed"

def render(r,bot):
    titles={"check":"ACCOUNT / OPEN ORDERS","history":"CLOSED POSITION HISTORY","fills":"EXECUTION FILLS","orders":"ORDER HISTORY"}
    lines=[f"📒 {bot} · BITGET {r['mode']}",""+titles[r["kind"]]+" · READ ONLY",f"UTC {stamp(r['end'])}"]
    if r.get("error"):lines.append("Read incomplete/unavailable: "+safe(r["error"].replace(" ","_")))
    if r["kind"]!="check":lines.append(f"Window: {DAYS}d | {stamp(r['start'])} → {stamp(r['end'])} UTC")
    for k in GROUPS[r["kind"]]:
        rows,status=rows_summary(r,k); count=len(rows)
        if k=="positions":rows=[x for x in rows if num(x.get("total")) is not None and num(x.get("total"))>0];count=len(rows)
        lines.append(f"\n{k.upper()} · {status.upper()}"+(f" · {count}{'+' if status=='incomplete' else ''} records" if status!="unavailable" else " · NOT ZERO"))
        if status=="unavailable":continue
        if k=="account" and rows:
            x=rows[0];lines.append(f"Equity {nfmt(x.get('accountEquity'))} USDT | Available {nfmt(x.get('available'))} USDT")
        if k=="closed":
            net=sum((num(x.get("netProfit")) for x in rows),Decimal(0))
            lines.append(f"{'Net' if status=='ok' else 'Partial net only'} {nfmt(net)} USDT | exchange netProfit (fees/funding incl.)")
        for x in sorted(rows,key=lambda x:time_number(x,k),reverse=True)[:8]:
            sym=safe(x.get("symbol")); source=safe(x.get("enterPointSource")).upper()
            if k=="closed":
                lines.append(f"{stamp(row_time(x,k))} {sym} {safe(x.get('holdSide')).upper()}\nE {nfmt(x.get('openAvgPrice'))} → X {nfmt(x.get('closeAvgPrice'))} | qty {nfmt(x.get('closeTotalPos'))}\nNet {nfmt(x.get('netProfit'))} USDT | PnL {nfmt(x.get('pnl'))} | funding {nfmt(x.get('totalFunding'))} | fee O/C {nfmt(x.get('openFee'))}/{nfmt(x.get('closeFee'))}")
            elif k=="fills":
                fees=x.get("feeDetail");fee=" / ".join(f"{nfmt(f.get('totalFee'))} {safe(f.get('feeCoin'))}" for f in fees if isinstance(f,dict)) if isinstance(fees,list) and fees else "N/A"
                lines.append(f"{stamp(row_time(x,k))} {sym} {safe(x.get('tradeSide')).upper()} {safe(x.get('side')).upper()} · {source}\n{nfmt(x.get('baseVolume'))} @ {nfmt(x.get('price'))} | profit {nfmt(x.get('profit'))} | fee {fee} | order …{safe(x.get('orderId'))[-8:]}")
            elif k in {"history_orders","orders"}:
                lines.append(f"{stamp(row_time(x,k))} {sym} {safe(x.get('tradeSide')).upper()} {safe(x.get('posSide')).upper()} {safe(x.get('side')).upper()}\n{safe(x.get('status')).upper()} | qty {nfmt(x.get('baseVolume'))}/{nfmt(x.get('size'))} | avg {nfmt(x.get('priceAvg'))} | limit {nfmt(x.get('price'))} | {source} | …{safe(x.get('orderId'))[-8:]}")
            elif k=="positions":
                lines.append(f"{sym} {safe(x.get('holdSide')).upper()} | qty {nfmt(x.get('total'))}\nEntry {nfmt(x.get('openPriceAvg'))} | SL {nfmt(x.get('stopLoss'))} | TP {nfmt(x.get('takeProfit'))} | uPnL {nfmt(x.get('unrealizedPL'))} USDT")
            elif k in {"trigger","trailing","protection"}:
                lines.append(f"{sym} {safe(x.get('planType'))} | {safe(x.get('planStatus'))} | Trigger {nfmt(x.get('triggerPrice'))} | qty {nfmt(x.get('size'))}")
        if count>8:lines.append("Showing latest 8 rows only.")
    if r["kind"]=="check":lines.append("Flat verified for queried account; this does not prove order permission or LIVE readiness." if flat_verified(r) else "NOT verified flat · open/unknown exposure.")
    lines.append("Account of configured key; explicit report target independent of execution flag. Includes manual/other API trades. API source ≠ this bot. Not merged with PAPER. No order sent.")
    return "\n".join(lines)

def chunks(text,limit=3400):
    current=""
    for line in text.splitlines():
        if len(current)+len(line)+1>limit:
            if current:yield current
            current=""
        current+=("\n" if current else "")+line
    if current:yield current
