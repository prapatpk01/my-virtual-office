"""Isolated execution rehearsal for EMA Hybrid. No real-account order path."""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import os
import re
import tempfile
import uuid
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

from ema_hybrid_bot.bitget_preflight import PRODUCT, _rows

DEMO_KEYS = ("EMA_BITGET_DEMO_API_KEY", "EMA_BITGET_DEMO_API_SECRET", "EMA_BITGET_DEMO_API_PASSPHRASE")
GET_PATHS = {
    "/api/v2/mix/market/contracts", "/api/v2/mix/market/ticker",
    "/api/v2/mix/account/account", "/api/v2/mix/position/all-position",
    "/api/v2/mix/order/orders-pending", "/api/v2/mix/order/orders-plan-pending",
    "/api/v2/mix/order/detail",
}
POST_PATHS = {"/api/v2/mix/order/place-order", "/api/v2/mix/order/modify-tpsl-order"}


class Blocked(RuntimeError):
    pass


def number(value) -> Decimal:
    try:
        n = Decimal(str(value))
    except InvalidOperation:
        raise Blocked("invalid numeric field") from None
    if not n.is_finite():
        raise Blocked("non-finite numeric field")
    return n


def positive(value) -> Decimal:
    n = number(value)
    if n <= 0:
        raise Blocked("invalid quantity or price")
    return n


def text(n: Decimal) -> str:
    return format(n, "f")


def obj(response) -> dict:
    if not isinstance(response, dict) or response.get("code") != "00000" or not isinstance(response.get("data"), dict):
        raise Blocked("unverified response")
    return response["data"]


def single(rows, reason) -> dict:
    if len(rows) != 1:
        raise Blocked(reason)
    return rows[0]


def guard_request(url, method, headers):
    u = urlsplit(url)
    allowed = GET_PATHS if method == "GET" else POST_PATHS if method == "POST" else set()
    if (u.scheme, u.netloc) != ("https", "api.bitget.com") or u.path not in allowed or headers.get("paptrading") != "1":
        raise Blocked("request outside the Bitget Demo allowlist")


def demo_client(env):
    if env.get("EMA_BITGET_DEMO_EXECUTION") != "yes" or env.get("PAPER_TRADING") != "true":
        raise Blocked("explicit EMA_BITGET_DEMO_EXECUTION=yes and PAPER_TRADING=true required")
    values = [env.get(k, "") for k in DEMO_KEYS]
    if not all(v.strip() for v in values):
        raise Blocked("dedicated EMA Bitget Demo credentials are missing")
    for v, production_name in zip(values, ("BITGET_API_KEY", "BITGET_API_SECRET", "BITGET_API_PASSPHRASE")):
        if production_name != "BITGET_API_PASSPHRASE" and v == env.get(production_name):
            raise Blocked("Demo credentials must not reuse the production key")
    from ccxt.async_support import bitget

    class DemoCCXT(bitget):
        async def fetch(self, url, method="GET", headers=None, body=None):
            guard_request(url, method, self.prepare_request_headers(headers))
            return await super().fetch(url, method, headers, body)

    return DemoCCXT({
        "apiKey": values[0], "secret": values[1], "password": values[2],
        "enableRateLimit": True, "verbose": False, "timeout": 5000,
        "headers": {"paptrading": "1"}, "options": {"defaultType": "swap", "defaultSubType": "linear"},
    })


@dataclass(frozen=True)
class Plan:
    symbol: str
    side: str
    amount: str
    stop: str
    target: str
    margin_mode: str
    leverage: int
    run_id: str

    @property
    def route_side(self):
        return {"long": "buy", "short": "sell"}[self.side]


class Rehearsal:
    def __init__(self, exchange, path):
        self.exchange = exchange
        self.path = Path(path)
        self.state = self._read()

    def _read(self):
        try:
            data = json.loads(self.path.read_text())
        except FileNotFoundError:
            return None
        if not isinstance(data, dict) or data.get("version") != 1 or data.get("mode") != "BITGET_DEMO":
            raise Blocked("not an EMA Demo journal")
        return data

    def _save(self):
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, delete=False) as handle:
            tmp = handle.name
            try:
                json.dump(self.state, handle, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(tmp, self.path)
                d = os.open(self.path.parent, os.O_DIRECTORY)
                try:
                    os.fsync(d)
                finally:
                    os.close(d)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)

    async def _call(self, method, **params):
        try:
            return await getattr(self.exchange, method)({"productType": PRODUCT, **params})
        except Blocked:
            raise
        except Exception:
            # No provider exceptions or credentials in operator output.
            raise Blocked(f"{method} not confirmed; inspect exchange and journal before further actions") from None

    async def _config(self, symbol):
        return single(_rows(await self._call("publicMixGetV2MixMarketContracts", symbol=symbol)), "contract not confirmed")

    async def _ticker(self, symbol):
        return single(_rows(await self._call("publicMixGetV2MixMarketTicker", symbol=symbol)), "ticker not confirmed")

    async def _positions(self, symbol):
        rows = _rows(await self._call("privateMixGetV2MixPositionAllPosition", marginCoin="USDT"))
        return [x for x in rows if x.get("symbol", "").upper() == symbol and number(x.get("total")) != 0]

    async def _orders(self, symbol, plan_type=None):
        method = "privateMixGetV2MixOrderOrdersPlanPending" if plan_type else "privateMixGetV2MixOrderOrdersPending"
        args = {"planType": plan_type} if plan_type else {}
        rows = _rows(await self._call(method, symbol=symbol, limit="100", **args), "entrustedList")
        if len(rows) >= 100:
            raise Blocked("incomplete order snapshot")
        if any(row.get("symbol", "").upper() != symbol for row in rows):
            raise Blocked("order snapshot contains the wrong symbol")
        return rows

    async def _detail(self, p, client_id):
        result = obj(await self._call("privateMixGetV2MixOrderDetail", symbol=p.symbol, clientOid=client_id))
        if (result.get("clientOid") != client_id or result.get("symbol", "").upper() != p.symbol
                or result.get("posSide") != p.side or result.get("posMode") != "hedge_mode"):
            raise Blocked("order detail does not match journal")
        return result

    async def _filled(self, p, key, expected):
        detail = await self._detail(p, self.state[key]["client_id"])
        if detail.get("state") != "filled" or positive(detail.get("baseVolume")) != expected or not detail.get("orderId"):
            raise Blocked("complete fill not verified")
        return detail

    async def _place(self, p, key, amount, opening=False):
        old = self.state.get(key)
        if old is not None:
            raise Blocked(f"{key} already recorded; use status, not a second submission")
        client_id = f"ema-demo-{p.run_id}-{key}"
        self.state[key] = {"client_id": client_id, "amount": text(amount)}
        self._save()  # Persist every intent before contacting the exchange.
        payload = dict(symbol=p.symbol, marginMode=p.margin_mode, marginCoin="USDT",
                       size=text(amount), side=p.route_side, tradeSide="open" if opening else "close",
                       orderType="market", clientOid=client_id)
        if opening:
            payload.update(presetStopLossPrice=p.stop, presetStopSurplusPrice=p.target,
                           presetStopLossExecutePrice="0", presetStopSurplusExecutePrice="0")
        event = obj(await self._call("privateMixPostV2MixOrderPlaceOrder", **payload))
        if event.get("clientOid") != client_id or not event.get("orderId"):
            raise Blocked("order acceptance not confirmed; query status without resubmitting")
        self.state[key]["id"] = str(event["orderId"])
        self._save()
        return {"accepted": key, "filled": False}

    async def start(self, symbol, side, amount, stop, target, margin_mode, leverage):
        if self.state is not None:
            raise Blocked("journal already exists; never re-open the same run")
        symbol = symbol.upper()
        if not re.fullmatch(r"[A-Z0-9]{2,24}USDT", symbol) or side not in ("long", "short"):
            raise Blocked("invalid symbol or hedge side")
        cfg = await self._config(symbol)
        if (cfg.get("symbol", "").upper() != symbol or cfg.get("symbolStatus") != "normal"
                or cfg.get("symbolType") != "perpetual" or "USDT" not in cfg.get("supportMarginCoins", [])):
            raise Blocked("contract is not an active USDT perpetual")
        qty_step = positive(cfg["sizeMultiplier"])
        qty = positive(amount)
        stop, target = positive(stop), positive(target)
        ticker = await self._ticker(symbol)
        if ticker.get("symbol", "").upper() != symbol:
            raise Blocked("unexpected ticker symbol")
        ref = positive(ticker["lastPr"])
        price_step = positive(cfg["priceEndStep"]).scaleb(-int(cfg["pricePlace"]))
        if any(value % price_step for value in (stop, target)):
            raise Blocked("protection does not match contract price tick")
        if not (stop < ref < target if side == "long" else target < ref < stop):
            raise Blocked("stop and target are on the wrong sides of the demo price")
        if abs(ref - stop) / ref > Decimal("0.05"):
            raise Blocked("demo stop is over 5% from the reference price")
        if qty % qty_step or qty < positive(cfg["minTradeNum"]) or qty > positive(cfg["maxMarketOrderQty"]):
            raise Blocked("quantity outside contract limits")
        if not positive(cfg["minTradeUSDT"]) <= qty * ref <= Decimal("100"):
            raise Blocked("demo notional must meet the exchange minimum and not exceed 100 USDT")
        if margin_mode not in {"crossed", "isolated"} or not 1 <= leverage <= 20:
            raise Blocked("invalid demo margin mode or leverage")
        account = obj(await self._call("privateMixGetV2MixAccountAccount", symbol=symbol, marginCoin="USDT"))
        lever_field = "crossedMarginLeverage" if margin_mode == "crossed" else (
            "isolatedLongLever" if side == "long" else "isolatedShortLever")
        if (account.get("posMode") != "hedge_mode" or account.get("marginMode") != margin_mode
                or positive(account.get(lever_field)) != leverage):
            raise Blocked("Demo account mode or leverage mismatch; settings were not changed")
        if await self._positions(symbol):
            raise Blocked("demo symbol already has exposure")
        for category in (None, "normal_plan", "track_plan", "profit_loss"):
            if await self._orders(symbol, category):
                raise Blocked("demo symbol already has pending orders")
        p = Plan(symbol, side, text(qty), text(stop), text(target), margin_mode, leverage, uuid.uuid4().hex[:20])
        self.state = {"version": 1, "mode": "BITGET_DEMO", "plan": asdict(p),
                      "qty_step": text(qty_step), "price_step": text(price_step), "min_qty": cfg["minTradeNum"]}
        return await self._place(p, "entry", qty, opening=True)

    async def _protection(self, p, row):
        orders = await self._orders(p.symbol, "profit_loss")
        stop_id, target_id = row.get("stopLossId"), row.get("takeProfitId")
        if not stop_id or not target_id or stop_id == target_id:
            raise Blocked("native stop/target IDs not visible on the position")
        def find(id_, plan):
            candidates = [r for r in orders if str(r.get("orderId")) == str(id_)
                          and r.get("posSide") == p.side and r.get("planType") == plan]
            return single(candidates, "native position protection not verified")
        stop, target = find(stop_id, "pos_loss"), find(target_id, "pos_profit")
        if positive(target.get("triggerPrice")) != positive(p.target):
            raise Blocked("native target differs from journal")
        observed = positive(stop.get("triggerPrice"))
        intended = positive(self.state["lock"]["price"]) if "lock" in self.state else positive(p.stop)
        if observed != intended:
            raise Blocked("active stop differs from journal; do not retry automatically")
        for key, val in (("stop_id", str(stop_id)), ("target_id", str(target_id))):
            if self.state.get(key, val) != val:
                raise Blocked("native protection ID changed outside the journal")
            self.state[key] = val
        self._save()
        return stop

    async def status(self):
        if self.state is None:
            raise Blocked("no Demo journal")
        p = Plan(**self.state["plan"])
        original = positive(p.amount)
        entry_order = await self._filled(p, "entry", original)
        avg = positive(entry_order.get("priceAvg"))
        if not (positive(p.stop) < avg < positive(p.target) if p.side == "long"
                else positive(p.target) < avg < positive(p.stop)):
            raise Blocked("fill outside planned protection range")
        risk = abs(avg - positive(p.stop))
        if "entry_price" in self.state and (positive(self.state["entry_price"]) != avg or positive(self.state["entry_risk"]) != risk):
            raise Blocked("entry-time risk changed")
        self.state.update(entry_price=text(avg), entry_risk=text(risk))
        left = original
        for kind in ("trim", "exit"):
            if kind in self.state:
                qty = positive(self.state[kind]["amount"])
                await self._filled(p, kind, qty)
                left -= qty
        rows = await self._positions(p.symbol)
        if left == 0:
            if rows or await self._orders(p.symbol, "profit_loss"):
                raise Blocked("exit not flat or protection still outstanding")
            self._save()
            return {"status": "flat", "remaining": "0", "risk": text(risk)}
        row = single(rows, "exchange quantity missing or ambiguous")
        if (row.get("holdSide") != p.side or row.get("posMode") != "hedge_mode"
                or positive(row.get("total")) != left):
            raise Blocked("exchange quantity differs from journal")
        stop = await self._protection(p, row)
        self._save()
        return {"status": "protected", "remaining": text(left), "risk": text(risk),
                "stop": stop, "trimmed": "trim" in self.state, "locked": "lock" in self.state}

    async def advance(self, action):
        current = await self.status()
        if current["status"] != "protected":
            raise Blocked("position not available in Demo")
        p = Plan(**self.state["plan"])
        remain = positive(current["remaining"])
        if action == "trim":
            if "trim" in self.state:
                raise Blocked("TP1 already recorded")
            step, minimum = positive(self.state["qty_step"]), positive(self.state["min_qty"])
            qty = (remain * Decimal("0.70") // step) * step
            last = positive((await self._ticker(p.symbol))["lastPr"])
            entry, risk = positive(self.state["entry_price"]), positive(current["risk"])
            tp1 = entry + (1 if p.side == "long" else -1) * Decimal("1.22") * risk
            if not (last >= tp1 if p.side == "long" else last <= tp1):
                raise Blocked("demo price has not reached the 1.22R TP1 trigger")
            if min(qty, remain - qty) < minimum:
                raise Blocked("cannot split the size into two permitted lots")
            return await self._place(p, "trim", qty)
        if action == "exit":
            return await self._place(p, "exit", remain)
        if action == "lock" and "trim" in self.state and "lock" not in self.state:
            sign = 1 if p.side == "long" else -1
            step = positive(self.state["price_step"])
            raw = positive(self.state["entry_price"]) + sign * Decimal("0.15") * positive(current["risk"])
            price = (raw // step) * step
            mark = positive((await self._ticker(p.symbol))["lastPr"])
            if not (positive(p.stop) < price < min(mark, positive(p.target)) if sign == 1
                    else max(mark, positive(p.target)) < price < positive(p.stop)):
                raise Blocked("new stop would be invalid or triggered immediately")
            self.state["lock"] = {"price": text(price)}
            self._save()
            result = obj(await self._call("privateMixPostV2MixOrderModifyTpslOrder", symbol=p.symbol,
                         marginCoin="USDT", orderId=self.state["stop_id"], triggerPrice=text(price),
                         triggerType="fill_price", executePrice="0", size=""))
            if str(result.get("orderId")) != self.state["stop_id"]:
                raise Blocked("stop update identity not confirmed; check status, do not retry")
            return {"accepted": "lock", "verified": False}
        raise Blocked("cannot perform that transition")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal")
    parser.add_argument("action", choices=("check", "start", "status", "trim", "lock", "exit"))
    parser.add_argument("--symbol")
    parser.add_argument("--side", choices=("long", "short"))
    parser.add_argument("--amount")
    parser.add_argument("--stop")
    parser.add_argument("--target")
    parser.add_argument("--margin-mode", choices=("crossed", "isolated"))
    parser.add_argument("--leverage", type=int)
    args = parser.parse_args()
    if args.action == "check" and not re.fullmatch(r"[A-Z0-9]{2,24}USDT", (args.symbol or "").upper()):
        raise Blocked("check requires --symbol")
    if args.action != "check" and not (args.journal or "").endswith(".ema-bitget-demo.json"):
        raise Blocked("journal must end in .ema-bitget-demo.json and be separate from PAPER state")
    exchange = demo_client(os.environ)
    try:
        if args.action == "check":
            try:
                response = await exchange.privateMixGetV2MixAccountAccount({
                    "symbol": args.symbol.upper(), "marginCoin": "USDT", "productType": PRODUCT,
                })
            except Exception:
                raise Blocked("Demo authentication was not confirmed") from None
            account = obj(response)
            mode, margin = account.get("posMode"), account.get("marginMode")
            result = {"status":"demo_authenticated", "hedge_mode": mode == "hedge_mode",
                      "margin_mode": margin if margin in {"crossed", "isolated"} else "unknown"}
            print(json.dumps(result), flush=True)
            return
        path = Path(args.journal).resolve()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run = Rehearsal(exchange, path)
            if args.action == "start":
                fields = (args.symbol, args.side, args.amount, args.stop, args.target, args.margin_mode, args.leverage)
                if any(x is None for x in fields):
                    raise Blocked("start requires all explicit order details")
                result = await run.start(*fields)
            elif args.action == "status":
                result = await run.status()
                result.pop("stop", None)
            else:
                result = await run.advance(args.action)
            print(json.dumps(result), flush=True)
    finally:
        await exchange.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (ValueError, OSError, Blocked) as exc:
        print(f"DEMO BLOCKED: {exc if isinstance(exc, Blocked) else type(exc).__name__}", flush=True)
        raise SystemExit(1) from None
