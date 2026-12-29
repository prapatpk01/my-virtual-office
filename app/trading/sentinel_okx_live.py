"""OKX v5 USDT swap execution for Sentinel, independent from Bitget/PAPER.

Uses the existing V5.3 signal scanner and durable journal protocol. No account
mode or leverage mutation. Real trading requires explicit PAPER_TRADING=false.
"""
import asyncio
import hashlib
import logging
import math
import os
import time
import uuid
from decimal import Decimal

from .sentinel_live import Live, positive, fills_summary
from .sentinel_okx_preflight import rows, inspect

log = logging.getLogger("sentinel_okx_live")

def flag(name, expected):
    return os.getenv(name, "").strip().lower() == expected

def enabled(c):
    return (c.get("exchange") == "okx" and c.get("paper") is False
            and c.get("futures") is True and c.get("hedge_mode") is True
            and c.get("margin_mode") == "cross"
            and 0 < c.get("max_positions", 0) <= 2 and 0 < c.get("leverage", 0) <= 20
            and flag("PAPER_TRADING", "false")
            and all(str(c.get(k) or "").strip() for k in ("api_key", "api_secret", "api_passphrase")))

def one(response):
    out = rows(response)
    if len(out) != 1:
        raise ValueError("expected one OKX record")
    return out[0]

def ack(response):
    out = one(response)
    if str(out.get("sCode")) != "0":
        raise RuntimeError("OKX write not confirmed")
    return out

def dec(x):
    v = Decimal(str(x))
    if not v.is_finite():
        raise ValueError("nonfinite decimal")
    return v

class OKXConnector:
    """Small compatibility façade for the shared signal scanner."""
    paper = False

    def __init__(self, exchange):
        self._exchange = exchange

    def _raw_symbol(self, symbol):
        return self._exchange.market(symbol)["id"]

    async def setup_futures(self, symbol):
        # Account settings are checked by account_snapshot, never changed.
        return None

    async def close(self):
        await self._exchange.close()

class OKXLive(Live):
    def check_write(self):
        if not enabled(self.c):
            raise RuntimeError("OKX live write disabled")

    def inst(self, sym):
        return self.conn._raw_symbol(sym)

    def cs(self, sym):
        return dec(positive(self.ex.market(sym)["contractSize"]))

    def contracts(self, sym, base):
        exact = dec(base) / self.cs(sym)
        rounded = dec(self.ex.amount_to_precision(sym, float(exact)))
        if rounded <= 0 or rounded != exact:
            raise ValueError("quantity is not an exact number of contracts")
        return format(rounded, "f")

    async def positions(self):
        active = {}
        for row in rows(await self.ex.private_get_account_positions({"instType":"SWAP"})):
            pos = dec(row.get("pos") or "0")
            if pos == 0:
                continue
            inst = row["instId"]
            if inst in active or row["posSide"] not in ("long","short") or pos<0 or row["mgnMode"]!="cross":
                raise ValueError("unexpected positions")
            # Unconfigured positions are retained as foreign inventory.
            symbols = [s for s in self.strategies if self.inst(s)==inst]
            ct = self.cs(symbols[0]) if symbols else Decimal(1)
            active[inst] = dict(symbol=inst,holdSide=row["posSide"],total=str(pos*ct),
                                openPriceAvg=row["avgPx"],markPrice=row["markPx"],
                                posId=row.get("posId"),lever=row.get("lever"))
        return active

    async def plans(self, symbol=None):
        plans = []
        for kind in ("conditional","oco","trigger","move_order_stop"):
            params = {"ordType":kind,"instType":"SWAP","limit":"100"}
            if symbol:
                params["instId"] = self.inst(symbol)
            data = rows(await self.ex.private_get_trade_orders_algo_pending(params))
            if len(data)>=100:
                raise ValueError("algo inventory incomplete")
            plans.extend(data)
        return plans

    async def account_snapshot(self,sym):
        conf = one(await self.ex.private_get_account_config())
        if conf.get("posMode")!="long_short_mode" or "trade" not in str(conf.get("perm","")).split(","):
            raise RuntimeError("OKX requires hedge mode and trade permission")
        data = rows(await self.ex.private_get_account_leverage_info({"instId":self.inst(sym),"mgnMode":"cross"}))
        if len(data)!=2 or {r.get("posSide") for r in data}!={"long","short"} or any(
            r.get("instId")!=self.inst(sym) or r.get("mgnMode")!="cross" for r in data):
            raise RuntimeError("OKX cross leverage inventory incomplete")
        values={dec(r["lever"]) for r in data}
        if len(values)!=1:
            raise RuntimeError("OKX long/short leverage differs")
        lev=values.pop()
        if not 0 < lev <= dec(self.c["leverage"]):
            raise RuntimeError("OKX leverage exceeds configured cap")
        bal = one(await self.ex.private_get_account_balance({"ccy":"USDT"}))
        usdt = [r for r in bal.get("details",[]) if r.get("ccy")=="USDT"]
        if len(usdt)!=1:
            raise RuntimeError("USDT account unavailable")
        r = usdt[0]
        return dict(posMode="hedge_mode",marginMode="crossed",crossedMarginLeverage=float(lev),
                    accountEquity=positive(r["eq"]),available=positive(r["availEq"]))

    def leverage_for(self, settings):
        actual=positive(settings["crossedMarginLeverage"])
        if settings.get("marginMode")!="crossed" or settings.get("posMode")!="hedge_mode" or actual>self.c["leverage"]:
            raise RuntimeError("OKX account mismatch")
        return actual

    async def api(self, endpoint, symbol=None, write=False, **params):
        # Only the two read operations consumed by Live.scan/cycle are bridged.
        if write:
            raise RuntimeError("Bitget order interface is forbidden on OKX")
        if endpoint=="account/account":
            return await self.account_snapshot(symbol)
        if endpoint=="order/orders-pending":
            data=rows(await self.ex.private_get_trade_orders_pending({"instType":"SWAP","limit":"100"}))
            return {"entrustedList":data}
        raise RuntimeError("unsupported compatibility operation")

    async def submit(self,symbol,state,action,size,**params):
        self.check_write()
        if action not in ("entry","trim","exit") or state.get("pending"):
            raise ValueError("invalid submission")
        oid = "S53O"+uuid.uuid4().hex[:27]
        side = state["side"]
        if side not in ("long","short"):
            raise ValueError("invalid side")
        # In OKX hedge mode, close side is opposite to the open side.
        side_order = "buy" if (side=="long")== (action=="entry") else "sell"
        qty = self.contracts(symbol,size)
        body = dict(instId=self.inst(symbol),tdMode="cross",clOrdId=oid,
                    side=side_order,posSide=side,sz=qty)
        if action=="entry":
            # FOK avoids a partial IOC fill whose attached SL may not activate.
            # If OKX rejects this combination, keep the journal pending: no retry.
            algoid = "S53A"+uuid.uuid4().hex[:27]
            attach = dict(attachAlgoClOrdId=algoid,slTriggerPx=params["presetStopLossPrice"],
                          slOrdPx="-1",slTriggerPxType="mark")
            if params.get("presetStopSurplusPrice"):
                attach.update(tpTriggerPx=params["presetStopSurplusPrice"],tpOrdPx="-1",tpTriggerPxType="mark")
            body.update(ordType="fok",px=params["price"],attachAlgoOrds=[attach])
            state["algo_client_id"]=algoid
        else:
            body["ordType"]="market"
        state["pending"]=dict(clientOid=oid,action=action,size=str(size))
        self.save()  # durable before any network write
        result=ack(await self.ex.private_post_trade_order(body))
        if result.get("clOrdId")!=oid or not result.get("ordId"):
            raise RuntimeError("missing order acknowledgement")
        state["pending"]["orderId"]=str(result["ordId"])
        self.save()

    async def settle(self,symbol,state):
        pending=state["pending"]
        detail=one(await self.ex.private_get_trade_order({"instId":self.inst(symbol),"clOrdId":pending["clientOid"]}))
        if detail.get("clOrdId")!=pending["clientOid"] or detail.get("instId")!=self.inst(symbol) or detail.get("posSide")!=state["side"]:
            raise ValueError("wrong order identity")
        if detail.get("state") not in ("filled","canceled"):
            return
        oid=str(detail["ordId"])
        if pending.get("orderId") and pending["orderId"]!=oid:
            raise ValueError("order identity changed")
        qty=dec(detail["accFillSz"])*self.cs(symbol)
        requested=dec(pending["size"])
        if qty<0 or qty>requested:
            raise ValueError("unexpected fill size")
        if qty==0:
            if pending["action"]!="entry" or detail["state"]=="filled":
                raise RuntimeError("close not filled")
            self.book[symbol]={"bar":state["bar"],"exit":state.get("exit",0)}
            self.save()
            await self.notify(symbol+" OKX FOK no fill")
            return
        data=rows(await self.ex.private_get_trade_fills({"instType":"SWAP","instId":self.inst(symbol),"ordId":oid,"limit":"100"}))
        if any(r.get("instId")!=self.inst(symbol) or r.get("posSide")!=state["side"] for r in data):
            raise ValueError("unexpected fills")
        normalized=[dict(tradeId=r["tradeId"],orderId=r["ordId"],baseVolume=str(dec(r["fillSz"])*self.cs(symbol)),price=r["fillPx"]) for r in data]
        price=fills_summary(normalized,oid,qty)
        state["last_fill"]=dict(order_id=oid,action=pending["action"],price=price,qty=str(qty))
        if pending["action"]=="entry":
            state.update(entry=price,qty=str(qty),risk_price=abs(price-state["sl"]),order_id=oid)
            if qty!=requested:
                state["force_exit"]=True
        else:
            remaining=dec(state["qty"])-qty
            if remaining<0:
                raise ValueError("overclose")
            state["qty"]=str(remaining)
            if pending["action"]=="trim" and qty==requested and remaining:
                state.update(tp1_hit=True,move=state["lock_target"],resize=True)
            elif remaining:
                state["force_exit"]=True
        state.pop("pending")
        self.save()
        await self.notify(f"{symbol} {state['side']} {pending['action']} fill={price} qty={qty}")

    async def owned_protection(self,sym,state):
        plans=await self.plans(sym)
        if not state.get("algo_client_id"):
            return None
        matches=[r for r in plans if r.get("algoClOrdId")==state["algo_client_id"]]
        if len(matches)!=1:
            return None
        r=matches[0]
        side="sell" if state["side"]=="long" else "buy"
        if (r.get("instId")!=self.inst(sym) or r.get("posSide")!=state["side"]
            or r.get("side")!=side or r.get("tdMode")!="cross" or not r.get("algoId")
            or r.get("slTriggerPxType")!="mark" or r.get("slOrdPx")!="-1"):
            return None
        if state.get("tp") and (dec(r.get("tpTriggerPx") or 0)!=dec(state["tp"]) or
            r.get("tpOrdPx")!="-1" or r.get("tpTriggerPxType")!="mark"):
            return None
        return r

    async def amend_stop(self,sym,state,algo,new_sl):
        self.check_write()
        body=dict(instId=self.inst(sym),algoId=algo["algoId"],cxlOnFail=False,
                  newSlTriggerPx=str(new_sl),newSlOrdPx="-1",newSlTriggerPxType="mark")
        if state.get("resize"):
            body["newSz"]=self.contracts(sym,state["qty"])
        state["amend_pending"]=dict(sl=str(new_sl),sz=self.contracts(sym,state["qty"]),ts=time.time())
        self.save()
        ack(await self.ex.private_post_trade_amend_algos(body))
        # no optimistic journal update: verify on the next poll

    async def manage(self,sym,state,row):
        if row is None:
            # Keep journal intact until owned exchange protection has disappeared.
            # A stale owned algo is not reused or silently cancelled after flat.
            if any(r.get("algoClOrdId")==state.get("algo_client_id") for r in await self.plans(sym)):
                raise RuntimeError("flat but owned algo pending; review required")
            if state.get("flat_since") is None:
                state["flat_since"]=time.time()
                self.save()
                return
            if time.time()-state["flat_since"]<15:
                return
            self.book[sym]={"bar":state["bar"],"exit":int(time.time()*1000),
                            "last_fill":state.get("last_fill")}
            self.save()
            await self.notify(sym+" flat confirmed on OKX")
            return
        state.pop("flat_since",None)
        if (row["holdSide"]!=state["side"] or dec(row["total"])!=dec(state["qty"])
            or not math.isclose(positive(row["openPriceAvg"]),state["entry"],rel_tol=1e-5)):
            raise RuntimeError("OKX position mismatch")
        if state.get("posId") and state["posId"]!=row.get("posId"):
            raise RuntimeError("OKX position ID changed")
        if not row.get("posId"):
            raise RuntimeError("position ID unavailable")
        state["posId"]=row["posId"]
        self.save()
        algo=await self.owned_protection(sym,state)
        if not algo or state.get("force_exit"):
            await self.notify(sym+" OKX protection absent or incomplete fill; closing owned position")
            return await self.close_position(sym,state)
        current=dec(algo.get("slTriggerPx") or 0)
        actual_sz=dec(algo.get("sz") or 0)
        expected_sz=dec(self.contracts(sym,state["qty"]))
        if state.get("amend_pending"):
            pending=state["amend_pending"]
            if current==dec(pending["sl"]) and actual_sz==dec(pending["sz"]):
                state.update(sl=float(current))
                for k in ("amend_pending","move","resize"):
                    state.pop(k,None)
                self.save()
            else:
                # uncertain amend, never repeat the same write blindly. If
                # unconfirmed after a grace period, close the verified owned position.
                if time.time()-pending.get("ts", 0)>30:
                    return await self.close_position(sym,state)
                raise RuntimeError("OKX amend not yet reconciled")
        if current!=dec(state["sl"]) or (not state.get("resize") and actual_sz!=expected_sz):
            await self.notify(sym+" OKX unexpected stop geometry; closing owned position")
            return await self.close_position(sym,state)
        mark=positive(row["markPrice"])
        strategy=self.strategies[sym]
        strategy._open_position,strategy._entry_price=state["side"],state["entry"]
        strategy.restore_quant_position(state)
        update=strategy.tick_open_position(mark)
        if update.action=="close":
            return await self.close_position(sym,state)
        if state.get("move") or state.get("resize") or update.action=="move_sl":
            target=positive(self.ex.price_to_precision(sym,state.get("move") or update.new_sl or state["sl"]))
            sign=1 if state["side"]=="long" else -1
            if sign*(mark-target)<=0:
                return await self.close_position(sym,state)
            if sign*(target-state["sl"])<0:
                target=state["sl"]
            if target!=state["sl"] or state.get("resize"):
                return await self.amend_stop(sym,state,algo,target)
        if update.action=="partial_tp":
            return await self.close_position(sym,state,update.new_sl)

    async def cycle(self,scan,session):
        # Do not open into foreign protective/trigger orders anywhere in account.
        if scan:
            owned={s.get("algo_client_id") for s in self.book.values() if s.get("qty") or s.get("pending")}
            if any(not a.get("algoClOrdId") or a["algoClOrdId"] not in owned for a in await self.plans()):
                log.warning("OKX foreign algo order: new entries blocked")
                scan=False
        return await super().cycle(scan,session)

async def run(config,strategies,telegram,session):
    if not enabled(config):
        log.error("OKX LIVE blocked by credentials or account settings; read-only checks only")
        from .sentinel_okx_preflight import run as preflight
        async def probe(ex, supported):
            import tempfile
            from pathlib import Path
            async def quiet(message):
                log.info("OKX READ-ONLY %s",message)
            with tempfile.TemporaryDirectory() as tmp:
                scanner=OKXLive(dict(config,paper=True),OKXConnector(ex),
                                [s for s in strategies if s.symbol in supported],
                                quiet,Path(tmp)/"probe.json")
                try:
                    for sym in supported:
                        try:
                            await scanner.scan(sym,{},False)
                            log.info("OKX READ-ONLY SCAN %s PASS",sym)
                        except Exception as exc:
                            log.warning("OKX READ-ONLY SCAN %s FAIL %s",sym,type(exc).__name__)
                finally:
                    scanner.lock.close()
        return await preflight(config, probe=probe)
    import ccxt.async_support as ccxt
    ex=ccxt.okx({"apiKey":config["api_key"].strip(),"secret":config["api_secret"].strip(),
                 "password":config["api_passphrase"].strip(),"enableRateLimit":True,
                 "options":{"defaultType":"swap","adjustForTimeDifference":True}})
    ex.has["fetchCurrencies"]=False
    async def notify(msg):
        log.info("Sentinel OKX LIVE %s",msg)
        if telegram:
            try:
                await telegram._send("Sentinel OKX LIVE | "+msg,parse_mode="")
            except Exception:
                log.warning("Telegram notification failed")
    try:
        result=await inspect(ex,config["symbols"])
        if not (result["hedge"] and result["trade_permission"] and result["supported"]==config["symbols"]):
            raise RuntimeError("OKX account or configured markets not verified")
        conf=one(await ex.private_get_account_config())
        uid=str(conf.get("uid") or "")
        if not uid:
            raise RuntimeError("OKX account identity missing")
        suffix=hashlib.sha256(uid.encode()).hexdigest()[:16]
        live=OKXLive(config,OKXConnector(ex),strategies,notify,f"/data/sentinel_okx_live_v53_{suffix}.json")
        await notify("Authenticated; separate OKX journal; checking position and order inventory")
        last=None
        while True:
            try:
                bucket=int(time.time())//300
                await live.cycle(bucket!=last,session)
                last=bucket
            except Exception as exc:
                log.warning("OKX cycle blocked %s",type(exc).__name__)
            await asyncio.sleep(15)
    except Exception as exc:
        log.error("OKX LIVE locked: %s",type(exc).__name__)
    finally:
        await ex.close()
