"""Sentinel V5.3 Classic USDT-M execution. Separate durable journal from PAPER."""
import asyncio
import fcntl
import json
import logging
import math
import re

def error_code(exc):
    match = re.search(r"""["']code["']\s*:\s*["']?(\d{5})(?!\d)""", str(exc))
    return match.group(1) if match else "unknown"

import os
import time
from decimal import Decimal
from pathlib import Path

from . import sentinel_v51_config as cfg

log = logging.getLogger("sentinel_live")
PRODUCT = "USDT-FUTURES"


def positive(x):
    value = float(x)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid positive number")
    return value


def enabled(config):
    return (config.get("paper") is False and config.get("exchange") == "bitget"
            and config.get("bitget_allow_live") is True and config.get("bitget_demo") is False
            and config.get("margin_mode") in ("cross", "crossed")
            and config.get("hedge_mode") and config.get("futures")
            and 0 < config["max_positions"] <= 2 and 0 < config["leverage"] <= 20
            and os.getenv("PAPER_TRADING", "").strip().lower() == "false"
            and os.getenv("SENTINEL_LIVE_ARMED", "").strip().lower() == "true"
            and os.getenv("BITGET_DEMO", "false").lower() == "false"
            and all(str(config.get(k) or "").strip() for k in ("api_key","api_secret","api_passphrase")))


def fills_summary(rows, oid, quantity):
    if not rows or len(rows) >= 100:
        raise ValueError("incomplete fill history")
    ids = set()
    total = cost = Decimal(0)
    for row in rows:
        key = row.get("tradeId")
        if not key or key in ids or str(row["orderId"]) != str(oid):
            raise ValueError("ambiguous fill")
        ids.add(key)
        q, px = Decimal(str(row["baseVolume"])), Decimal(str(row["price"]))
        positive(q)
        positive(px)
        total += q
        cost += q * px
    if total != Decimal(str(quantity)):
        raise ValueError("partial evidence")
    return float(cost / total)


class Live:
    def __init__(self, config, conn, strategies, notify, path):
        self.c, self.conn, self.ex = config, conn, conn._exchange
        self.strategies = {s.symbol:s for s in strategies}
        self.notify, self.path = notify, Path(path)
        self.lock = open(str(path)+".lock", "a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.book = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.save()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w") as stream:
            json.dump(self.book, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, self.path)
        fd = os.open(self.path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    async def api(self, endpoint, symbol=None, write=False, **params):
        if write and (not enabled(self.c) or self.conn.paper):
            raise RuntimeError("write disabled")
        if symbol:
            params["symbol"] = self.conn._raw_symbol(symbol)
        params["productType"] = PRODUCT
        try:
            result = await self.conn._private("v2/mix/"+endpoint, "POST" if write else "GET", params)
        except Exception as exc:
            log.error("BITGET endpoint=%s symbol=%s type=%s code=%s",endpoint,symbol,type(exc).__name__,error_code(exc))
            raise
        if str(result.get("code")) != "00000" or result.get("data") is None:
            raise RuntimeError("unconfirmed response")
        return result["data"]

    async def positions(self):
        rows = await self.api("position/all-position", marginCoin="USDT")
        if not isinstance(rows, list):
            raise ValueError("positions unavailable")
        active = {}
        for row in rows:
            if Decimal(str(row["total"])) == 0:
                continue
            key = row["symbol"]
            if key in active or row["holdSide"] not in ("long", "short"):
                raise ValueError("conflicting hedge positions")
            positive(row["total"])
            active[key] = row
        return active

    async def plans(self, symbol):
        data = await self.api("order/orders-plan-pending", symbol, planType="profit_loss", limit="100")
        rows = data["entrustedList"]
        if rows is None:
            rows = []
        if not isinstance(rows, list) or len(rows) >= 100:
            raise ValueError("plans unavailable")
        return rows

    async def protection(self, symbol, pos):
        rows = await self.plans(symbol)
        for kind, key in (("loss","sl"), ("profit","tp")):
            if not pos.get(key):
                continue
            matches = [r for r in rows if r.get("planType") in (kind+"_plan","pos_"+kind)
                       and (r.get("holdSide") or r.get("posSide")) == pos["side"]
                       and Decimal(str(r["triggerPrice"])) == Decimal(str(pos[key]))
                       and (r["planType"].startswith("pos_") or
                            Decimal(str(r["size"])) >= Decimal(str(pos["qty"])))]
            if len(matches) != 1:
                return None
            if key == "sl":
                stop = matches[0]
        return stop

    async def submit(self, symbol, state, action, size, **params):
        import uuid
        oid = "S53"+uuid.uuid4().hex[:26]
        state["pending"] = dict(clientOid=oid, action=action, size=size)
        self.save()
        data = await self.api("order/place-order", symbol, True, marginMode="crossed",
                              marginCoin="USDT", size=size, clientOid=oid,
                              side="buy" if state["side"]=="long" else "sell",
                              tradeSide="open" if action=="entry" else "close", **params)
        state["pending"]["orderId"] = str(data["orderId"])
        self.save()

    async def settle(self, symbol, state):
        pending = state["pending"]
        detail = await self.api("order/detail", symbol, clientOid=pending["clientOid"])
        if detail.get("clientOid") != pending["clientOid"] or detail.get("state") not in ("filled","canceled","cancelled"):
            return
        qty = Decimal(str(detail["baseVolume"]))
        if not qty:
            if detail["state"] == "filled":
                raise ValueError("filled without quantity")
            if pending["action"] != "entry":
                raise RuntimeError("exit rejected")
            self.book[symbol] = {"bar":state["bar"],"exit":state.get("exit",0)}
            self.save()
            await self.notify(symbol+" IOC no fill")
            return
        if qty < 0 or qty > Decimal(pending["size"]):
            raise ValueError("unexpected quantity")
        oid = str(detail["orderId"])
        data = await self.api("order/fills", symbol, orderId=oid, limit="100")
        price = fills_summary(data["fillList"], oid, qty)
        if pending["action"] == "entry":
            state.update(entry=price, qty=str(qty), risk_price=abs(price-state["sl"]), order_id=oid)
        else:
            remaining = Decimal(state["qty"])-qty
            if remaining < 0:
                raise ValueError("overclose")
            state["qty"] = str(remaining)
            if pending["action"] == "trim" and qty == Decimal(pending["size"]):
                state.update(tp1_hit=True, move=state["lock_target"])
            elif remaining:
                state["force_exit"] = True
        state.pop("pending")
        self.save()
        await self.notify(f"{symbol} {state['side']} {pending['action']} fill={price} qty={qty} SL={state['sl']} TP={state.get('tp') or state.get('tp1')}")

    def size(self, sym, base):
        cs = Decimal(str(self.ex.market(sym)["contractSize"]))
        qty = Decimal(self.ex.amount_to_precision(sym, float(Decimal(str(base))/cs))) * cs
        if qty <= 0 or qty > Decimal(str(base)):
            raise ValueError("invalid rounding")
        return format(qty, "f")

    async def close_position(self, sym, state, trim=None):
        size = state["qty"] if trim is None else self.size(sym, Decimal(state["qty"])/2)
        if trim is not None:
            state["lock_target"] = trim
        await self.submit(sym, state, "exit" if trim is None else "trim", size, orderType="market")

    async def manage(self, sym, state, row):
        if row is None:
            if state.get("flat_since") is None:
                state["flat_since"] = time.time()
                self.save()
                return
            if time.time()-state["flat_since"] < 15:
                return
            self.book[sym] = {"bar":state["bar"],"exit":int(time.time()*1000)}
            self.save()
            await self.notify(sym+" flat confirmed on Bitget")
            return
        state.pop("flat_since",None)
        if row["holdSide"] != state["side"] or Decimal(str(row["total"])) != Decimal(state["qty"]) or not math.isclose(
                positive(row["openPriceAvg"]),state["entry"],rel_tol=1e-5):
            raise RuntimeError("position mismatch")
        stop = await self.protection(sym,state)
        if not stop or state.get("force_exit"):
            await self.notify(sym+" missing protection or incomplete exit. Closing owned position")
            await self.close_position(sym,state)
            return
        strategy = self.strategies[sym]
        strategy._open_position, strategy._entry_price = state["side"], state["entry"]
        strategy.restore_quant_position(state)
        mark = positive(row["markPrice"])
        update = strategy.tick_open_position(mark)
        if update.action == "close":
            await self.close_position(sym,state)
        elif update.action == "partial_tp":
            await self.close_position(sym,state,update.new_sl)
        elif state.get("move") or update.action == "move_sl":
            target = self.ex.price_to_precision(sym,state.get("move") or update.new_sl)
            sign = 1 if state["side"]=="long" else -1
            if sign*(mark-float(target)) <= 0:
                await self.close_position(sym,state)
                return
            if sign*(float(target)-state["sl"]) > 0:
                await self.api("order/modify-tpsl-order",sym,True,marginCoin="USDT",
                               orderId=stop["orderId"],triggerPrice=target,
                               size="" if stop["planType"]=="pos_loss" else state["qty"])
                state["sl"] = float(target)
            state.pop("move",None)
            self.save()

    def leverage_for(self, settings):
        lev = self.c["leverage"]
        if settings.get("marginMode")!="crossed" or settings["posMode"]!="hedge_mode" or positive(settings["crossedMarginLeverage"])!=lev:
            raise RuntimeError("account mismatch")
        return lev

    async def scan(self, sym, active, allowed):
        from .strategies.sentinel_v52_runtime import validate_execution
        from .strategies.sentinel_quant_strategy import risk_size, FEE
        from .connectors.base import OHLCV
        strategy = self.strategies[sym]
        previous = self.book.get(sym,{})
        if previous.get("pending"):
            return
        if not previous.get("qty"):
            strategy._open_position = None
            strategy._pending_entry = False
            strategy._last_exit_ms = previous.get("exit",0)
        history = {}
        for tf,n in (("15m",600),("1h",420),("4h",160),("5m",300)):
            raw = await self.ex.fetch_ohlcv(sym,tf,limit=n if len(strategy._history_cache.get(tf,[]))<n-2 else 40)
            history[tf] = strategy.merge_history(tf,[OHLCV(*x[:6]) for x in raw],n)
        price = positive((await self.ex.fetch_ticker(sym))["last"])
        sig = await strategy.analyze(history["15m"],price,history)
        meta = sig.metadata or {}
        log.info("Sentinel %s scan %s %s", "READ-ONLY" if self.c.get("paper") else "LIVE", sym,meta.get("hold_reason") or meta.get("selected_strategy"))
        if not allowed or previous.get("qty") or not meta.get("v51_candidate"):
            return
        candidate = meta["v51_candidate"]
        bar, side, module = candidate["ts"],candidate["side"],meta["selected_strategy"]
        if bar <= previous.get("bar",0) or module not in cfg.TRI_MODULES or side not in ("long","short"):
            return
        if not validate_execution(meta,side,price,int(time.time()*1000),last_exit_ms=previous.get("exit",0)):
            return
        if sym.split("/")[0] in ("BTC","SOL") and any(
                key.startswith(("BTC","SOL")) and row["holdSide"]==side for key,row in active.items()):
            return
        if self.conn._raw_symbol(sym) in active or await self.plans(sym):
            return
        settings = await self.api("account/account",sym,marginCoin="USDT")
        if settings.get("posMode")!="hedge_mode":
            raise RuntimeError("hedge mode required")
        await self.conn.setup_futures(sym)
        settings = await self.api("account/account",sym,marginCoin="USDT")
        lev = self.leverage_for(settings)
        equity, free = positive(settings["accountEquity"]),positive(settings["available"])
        px = self.ex.price_to_precision(sym,meta["limit_price"])
        stop = self.ex.price_to_precision(sym,meta["stop_loss"])
        entry, sl = positive(px),positive(stop)
        sign = 1 if side=="long" else -1
        if sign*(entry-sl)<=0 or sign*(entry-meta["limit_price"])>1e-10:
            return
        amount = risk_size(entry,sl,equity*.5 if module==cfg.HUNTER_MODULE else equity,free,lev,fee=FEE)
        if module==cfg.HYBRID_MODULE:
            amount = min(amount,min(1.50,equity*.005)/(abs(entry-sl)+max(.0016*entry,FEE*(entry+sl)+.0004*entry)))
        qty = self.size(sym,amount)
        market = self.ex.market(sym)
        limits = market.get("limits") or {}
        def valid(q):
            return (float(q)/positive(market["contractSize"]) >= float((limits.get("amount") or {}).get("min") or 0)
                    and float(q)*entry >= float((limits.get("cost") or {}).get("min") or 0))
        if not valid(qty) or not market.get("linear") or market.get("settle") != "USDT" or not market.get("swap"):
            return
        params = dict(orderType="limit",force="ioc",price=px,presetStopLossPrice=stop)
        tp = None
        if module in cfg.FIXED_MODULES:
            params["presetStopSurplusPrice"] = self.ex.price_to_precision(sym,meta["take_profit"])
            tp = positive(params["presetStopSurplusPrice"])
            if sign*(tp-entry)<=0:
                return
        elif not valid(self.size(sym,Decimal(qty)/2)):
            return
        now = int(time.time()*1000)
        if now-bar > cfg.ENTRY_WINDOW_MS or now < bar:
            return
        state = dict(bar=bar,side=side,ts=now,module=module,quant_version=cfg.TRI_VERSION,
                     sl=sl,tp=tp,tp1=meta.get("tp1_price"),tp1_close_pct=meta["tp1_close_pct"])
        self.book[sym] = state
        await self.submit(sym,state,"entry",qty,**params)

    async def cycle(self, scan, session):
        active = await self.positions()
        blocked = False
        managed = set()
        for sym,state in list(self.book.items()):
            try:
                if state.get("pending"):
                    blocked = True
                    await self.settle(sym,state)
                elif state.get("qty"):
                    key = self.conn._raw_symbol(sym)
                    await self.manage(sym,state,active.get(key))
                    managed.add(key)
            except Exception as exc:
                blocked = True
                log.error("LIVE management %s %s",sym,type(exc).__name__)
                if not state.get("warned"):
                    state["warned"] = True
                    self.save()
                    await self.notify(sym+" management requires review "+type(exc).__name__)
        if not scan:
            return
        if set(active)-managed:
            blocked = True
        orders = await self.api("order/orders-pending")
        if "entrustedList" not in orders or orders["entrustedList"]:
            blocked = True
        log.info("Sentinel LIVE positions=%d blocked=%s",len(active),blocked)
        for sym in self.strategies:
            try:
                allowed = (not blocked and len(active)<self.c["max_positions"]
                           and not any(x.get("pending") for x in self.book.values())
                           and (sym.split("/")[0] in ("BTC","SOL") or session(self.c)["entry_allowed"]))
                await self.scan(sym,active,allowed)
            except Exception as exc:
                log.warning("LIVE scan %s %s",sym,type(exc).__name__)
                if self.book.get(sym,{}).get("pending"):
                    await self.notify(sym+" submission uncertain, reconciliation pending")


def credential_status(value):
    if not value or not value.strip():
        return "EMPTY"
    v = value.strip()
    if v.startswith("$"+"{{") or set(v)=={"*"}:
        return "PLACEHOLDER"
    if len(v)>1 and v[0]==v[-1] and v[0] in ("'", chr(34)):
        return "QUOTED"
    if any(not ch.isprintable() for ch in v):
        return "CONTROL_CHARACTER"
    return "PRESENT" if v==value else "OUTER_WHITESPACE"


async def verify_access(exchange, config):
    for attr, key in (("apiKey","api_key"),("secret","api_secret"),("password","api_passphrase")):
        if not config.get(key) or getattr(exchange,attr,None)!=config[key]:
            raise RuntimeError("CCXT credential mapping failed")
    log.info("PREFLIGHT credential mapping verified")
    balance = await exchange.fetch_balance({"productType":"USDT-FUTURES"})
    if not isinstance(balance,dict) or not isinstance(balance.get("USDT"),dict):
        raise ValueError("Missing USDT account")
    log.info("PREFLIGHT signed USDT balance verified")


async def run(config, strategies, telegram, session):
    from .connectors.bitget_conn import BitgetConnector
    preflight = os.getenv("SENTINEL_LIVE_ARMED", "").lower() != "true"
    if preflight:
        log.info("Sentinel LIVE preflight only, no order submission")
    config = dict(config)
    for key in ("api_key","api_secret","api_passphrase"):
        name = "BITGET_"+key.upper()
        value = os.environ.get(name)
        config[key] = str(value or "").strip()
        log.info("Credential %s %s",name,"ABSENT" if value is None else credential_status(value))
    if not all(config[k] for k in ("api_key","api_secret","api_passphrase")):
        log.error("Sentinel LIVE LOCKED missing Bitget credentials")
        while True:
            await asyncio.sleep(300)
    if not preflight and not enabled(config):
        log.error("Sentinel LIVE LOCKED — check explicit arm, Bitget live permission, credentials, demo and limits")
        while True:
            await asyncio.sleep(300)
    conn = BitgetConnector(api_key=config["api_key"],api_secret=config["api_secret"],
                           passphrase=config["api_passphrase"],paper=False,futures=True,
                           leverage=config["leverage"],hedge_mode=True,margin_mode="cross",
                           demo_trading=False,allow_live_trading=True)
    async def notify(message):
        log.info("Sentinel LIVE %s",message)
        if telegram:
            await telegram._send("Sentinel LIVE | "+message,parse_mode="")
    try:
        conn._exchange.has["fetchCurrencies"] = False
        conn._exchange.options["adjustForTimeDifference"] = True
        await conn._exchange.load_markets()
        log.info("PREFLIGHT markets loaded")
        live = Live(config,conn,strategies,notify,"/data/sentinel_live_v53.json")
        if preflight:
            await verify_access(conn._exchange,config)
        inventory = await live.positions()
        if preflight:
            for sym in live.strategies:
                account = await live.api("account/account",sym,marginCoin="USDT")
                plans = await live.plans(sym)
                log.info("PREFLIGHT %s mode=%s margin=%s leverage=%s plans=%d available_positive=%s",
                         sym, account.get("posMode"),account.get("marginMode"),account.get("crossedMarginLeverage"),
                         len(plans),float(account.get("available") or 0)>0)
            orders = await live.api("order/orders-pending")
            log.info("PREFLIGHT OK positions=%d orders=%d",len(inventory),len(orders["entrustedList"] or []))
            while True:
                await asyncio.sleep(300)
        if telegram:
            async def status(text):
                cmd = text.split()[0].split("@")[0].lower()
                if cmd not in ("/stats","/balance","/status","/positions","/help","/logic"):
                    return
                if cmd == "/help":
                    return await telegram._send("Sentinel LIVE /status /positions /balance /stats /logic",parse_mode="")
                if cmd == "/logic":
                    return await telegram._send("Sentinel LIVE V5.3 | Donchian + EMA/Fib: TP1 1.5R 50%, Chandelier runner | Hunter 1.35R | Hybrid 1.5R",parse_mode="")
                try:
                    rows = await live.positions()
                    balance = await live.api("account/account",next(iter(live.strategies)),marginCoin="USDT")
                    lines = ["Sentinel LIVE | Bitget USDT-M",f"Equity {balance['accountEquity']} | Available {balance['available']}",
                             f"Positions {len(rows)}"]
                    for key,row in rows.items():
                        lines.append(f"{key} {row['holdSide']} qty={row['total']} entry={row['openPriceAvg']} mark={row['markPrice']}")
                    for symbol,state in live.book.items():
                        if state.get("pending"):
                            lines.append(symbol+" reconciliation pending")
                        elif state.get("qty") and live.conn._raw_symbol(symbol) in rows:
                            lines.append(f"{symbol} {state['module']} SL={state['sl']} TP={state.get('tp') or state.get('tp1')}")
                    await telegram._send("\n".join(lines),parse_mode="")
                except Exception:
                    await telegram._send("Sentinel LIVE | Account snapshot unavailable",parse_mode="")
            telegram._handle_command = status
            telegram.start_polling(asyncio.get_running_loop())
        await notify("Bitget authenticated | "+", ".join(live.strategies))
        last = None
        while True:
            try:
                bucket = int(time.time())//300
                await live.cycle(bucket!=last,session)
                last = bucket
            except Exception as exc:
                log.error("LIVE cycle blocked %s",type(exc).__name__)
            await asyncio.sleep(15)
    except Exception as exc:
        log.error("Sentinel startup failed %s code=%s",type(exc).__name__,error_code(exc))
        if error_code(exc)=="40012" and preflight:
            log.error("LOCKED | Bitget 40012 | Check API key and its passphrase in Railway, then redeploy.")
            await asyncio.Event().wait()
        raise RuntimeError("LIVE startup failed") from None
    finally:
        await conn.close()
