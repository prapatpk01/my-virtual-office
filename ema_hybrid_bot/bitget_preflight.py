"""EMA-only Bitget Classic USDT futures account probe. GET operations only."""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Mapping

PRODUCT = "USDT-FUTURES"
KEYS = ("BITGET_API_KEY", "BITGET_API_SECRET", "BITGET_API_PASSPHRASE")
READS = (
    ("accounts", "privateMixGetV2MixAccountAccounts", {}),
    ("positions", "privateMixGetV2MixPositionAllPosition", {"marginCoin": "USDT"}),
    ("orders", "privateMixGetV2MixOrderOrdersPending", {"limit": "100"}),
    ("trigger", "privateMixGetV2MixOrderOrdersPlanPending", {"planType": "normal_plan", "limit": "100"}),
    ("trailing", "privateMixGetV2MixOrderOrdersPlanPending", {"planType": "track_plan", "limit": "100"}),
    ("protection", "privateMixGetV2MixOrderOrdersPlanPending", {"planType": "profit_loss", "limit": "100"}),
)


@dataclass(frozen=True)
class Result:
    status: str
    detail: str
    positions: int = 0
    orders: int = 0
    plans: int = 0
    funded: bool = False
    demo: bool = False
    account_only: bool = False
    equity: Decimal | None = None
    available: Decimal | None = None
    locked: Decimal | None = None
    margin_used: Decimal | None = None
    unrealized: Decimal | None = None
    cross_available: Decimal | None = None
    protection_types: tuple[tuple[str, int], ...] = ()

    def balance_message(self, paper_balance: Decimal | float | None) -> str:
        def money(value):
            return "N/A" if value is None else f"{value:,.4f} USDT"

        lines = ["💰 EMA Hybrid — Balance",
                 f"PAPER simulator: {money(paper_balance)}",
                 "━━━━━━━━━━━━━━━━━━━━",
                 f"BITGET {'DEMO' if self.demo else 'REAL'} — USDT Futures (read-only)" if self.status == "ok" else "BITGET — USDT Futures (read-only)"]
        if self.status != "ok":
            lines += [f"Account read: {self.status} ({self.detail})",
                      "Actual account balance unavailable; NOT zero."]
        else:
            lines += [f"Account Equity: {money(self.equity)}",
                      f"Available: {money(self.available)}",
                      f"Used Margin: {money(self.margin_used)}",
                      f"Locked: {money(self.locked)}",
                      f"Unrealized PnL: {money(self.unrealized)}",
                      f"Cross Available: {money(self.cross_available)}"]
        lines.append("No exchange orders sent. PAPER guard remains active.")
        return "\n".join(lines)

    def log_line(self) -> str:
        if self.status != "ok":
            return f"[EMA BITGET PREFLIGHT] {self.status}: {self.detail}; no orders sent"
        account = "DEMO" if self.demo else "REAL"
        if self.account_only:
            return f"[EMA BITGET PREFLIGHT] ok: authenticated {account} balance GET; no orders sent"
        types = ",".join(f"{key}:{count}" for key, count in self.protection_types) or "none"
        return (
            f"[EMA BITGET PREFLIGHT] ok: authenticated {account} Classic USDT-FUTURES GETs; "
            f"funded={self.funded} positions={self.positions} pending_orders={self.orders} "
            f"pending_plans={self.plans} protection_types={types}; no orders sent; LIVE remains disabled"
        )


def _rows(response, key=None) -> list:
    if not isinstance(response, dict) or response.get("code") != "00000":
        raise ValueError("invalid API result")
    data = response.get("data")
    if key is not None:
        if not isinstance(data, dict) or key not in data:
            raise ValueError("missing order data")
        data = data[key]
        # Bitget may return a null list for a successful empty order page.
        if data is None:
            data = []
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise ValueError("invalid rows")
    return data


def _numeric(raw) -> Decimal:
    try:
        value = Decimal(str(raw))
    except InvalidOperation as exc:
        raise ValueError("invalid numeric field") from exc
    if not value.is_finite():
        raise ValueError("non-finite numeric field")
    return value


def _new_client(settings):
    # Delegate all request signing and credential handling to CCXT.
    from ccxt.async_support import bitget
    return bitget(settings)


def _optional_numeric(row: dict, key: str) -> Decimal | None:
    value = row.get(key)
    return None if value is None or value == "" else _numeric(value)


def _account_fields(accounts: list) -> dict:
    rows = [a for a in accounts if a.get("marginCoin") == "USDT"]
    if len(rows) != 1:
        raise ValueError("no unique USDT account row returned")
    row = rows[0]
    equity = _numeric(row.get("accountEquity"))
    cross = _optional_numeric(row, "crossedMargin")
    isolated = _optional_numeric(row, "isolatedMargin")
    return dict(equity=equity, funded=equity > 0,
                available=_optional_numeric(row, "available"),
                locked=_optional_numeric(row, "locked"),
                margin_used=(cross + isolated if cross is not None and isolated is not None else None),
                unrealized=_optional_numeric(row, "unrealizedPL"),
                cross_available=_optional_numeric(row, "crossedMaxAvailable"))


def _protection_counts(rows: list) -> tuple[tuple[str, int], ...]:
    # As in Adaptive, classify explicit TP/SL types, never infer a stop from a TP.
    known = {"loss_plan", "pos_loss", "profit_plan", "pos_profit"}
    counts = {}
    for row in rows:
        plan = str(row.get("planType") or "").lower()
        kind = plan if plan in known else "unknown"
        counts[kind] = counts.get(kind, 0) + 1
    return tuple(sorted(counts.items()))


async def run_probe(
    env: Mapping[str, str] | None = None, *, factory=None, deadline: float = 16.0, account_only: bool = False
) -> Result:
    env = os.environ if env is None else env
    if env.get("PAPER_TRADING", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return Result("skipped", "explicit PAPER_TRADING=true required")
    product = env.get("BITGET_PRODUCT_TYPE", PRODUCT).strip().upper()
    if product != PRODUCT:
        return Result("skipped", "only Classic USDT-FUTURES is supported")
    demo = env.get("BITGET_DEMO", "false").strip().lower()
    if demo not in {"0", "false", "no", "off", "1", "true", "yes", "on"}:
        return Result("skipped", "BITGET_DEMO must be true or false")
    values = [env.get(k, "") for k in KEYS]
    missing = [k for k, v in zip(KEYS, values) if not v.strip()]
    if missing:
        return Result("skipped", "missing " + ", ".join(missing))
    exchange = None
    step = "client"
    try:
        exchange = (factory or _new_client)({
            "apiKey": values[0],
            "secret": values[1],
            "password": values[2],
            "verbose": False,
            "enableRateLimit": True,
            "timeout": 4000,
            "options": {"defaultType": "swap", "defaultSubType": "linear"},
            **({"headers": {"paptrading": "1"}} if demo in {"1", "true", "yes", "on"} else {}),
        })
        results = {}
        async with asyncio.timeout(deadline):
            for step, name, extra in (READS[:1] if account_only else READS):
                response = await getattr(exchange, name)({"productType": product, **extra})
                order_page = step not in {"accounts", "positions"}
                data = _rows(response, "entrustedList" if order_page else None)
                # A full page is not a complete snapshot. Do not imply the count
                # is exact and never let a partial read become an "empty" result.
                if order_page and len(data) >= 100:
                    return Result("incomplete", f"{step} snapshot exceeds one page")
                results[step] = data
            step = "payload"
            fields = _account_fields(results["accounts"])
            context = dict(demo=demo in {"1", "true", "yes", "on"}, account_only=account_only)
            if account_only:
                return Result("ok", product, **fields, **context)
            positions = sum(_numeric(p.get("total")) != 0 for p in results["positions"])
            return Result(
                "ok", product, positions, len(results["orders"]),
                sum(len(results[k]) for k in ("trigger", "trailing", "protection")),
                protection_types=_protection_counts(results["protection"]),
                **fields, **context,
            )
    except Exception as exc:
        # No exception text: some CCXT errors may include request/response data.
        name = type(exc).__name__
        if name not in {"AuthenticationError", "PermissionDenied", "InvalidNonce",
                        "ExchangeNotAvailable", "DDoSProtection", "RateLimitExceeded",
                        "RequestTimeout", "TimeoutError", "NetworkError", "AttributeError",
                        "ExchangeError", "BadRequest", "ValueError"}:
            name = "ProbeError"
        return Result("failed", f"{step}: {name}")
    finally:
        if exchange is not None:
            try:
                await asyncio.wait_for(exchange.close(), timeout=3)
            except Exception:
                pass


async def _main() -> int:
    result = await run_probe()
    print(result.log_line(), flush=True)
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))


async def read_position_ledger(env=None, *, factory=None, days=7, now_ms=None):
    """Explicit operator request, Classic USDT futures history GET only.
    Never merges real account history into PAPER journal.
    """
    import time
    env = os.environ if env is None else env
    if env.get("PAPER_TRADING", "").strip().lower() not in {"1", "true", "yes"}:
        return {"status": "skipped", "detail": "PAPER required"}
    if env.get("BITGET_PRODUCT_TYPE", PRODUCT).strip().upper() != PRODUCT:
        return {"status": "skipped", "detail": "USDT-FUTURES required"}
    demo = env.get("BITGET_DEMO", "false").strip().lower()
    if demo not in {"0", "false", "no", "off", "1", "true", "yes", "on"}:
        return {"status": "skipped", "detail": "invalid demo flag"}
    values = [env.get(k, "") for k in KEYS]
    if any(not v.strip() for v in values):
        return {"status": "skipped", "detail": "missing credentials"}
    exchange = None
    try:
        exchange = (factory or _new_client)({
            "apiKey": values[0], "secret": values[1], "password": values[2],
            "enableRateLimit": True, "timeout": 4000, "verbose": False,
            "options": {"defaultType": "swap", "defaultSubType": "linear"},
            **({"headers": {"paptrading": "1"}} if demo in {"1","true","yes","on"} else {}),
        })
        end = int(now_ms if now_ms is not None else time.time()*1000)
        start = end - min(max(int(days), 1), 30)*86_400_000
        by_id = {}
        cursor = None
        complete = False
        async with asyncio.timeout(15):
            for _ in range(5):
                response = await exchange.privateMixGetV2MixPositionHistoryPosition({
                    "productType": PRODUCT, "startTime": str(start), "endTime": str(end),
                    "limit": "100", **({"idLessThan": cursor} if cursor else {}),
                })
                rows = _rows(response, "list")
                for row in rows:
                    if row.get("marginCoin") != "USDT":
                        raise ValueError("unexpected currency")
                    pid = str(row.get("positionId") or "")
                    if not pid:
                        raise ValueError("missing position id")
                    by_id[pid] = _numeric(row.get("netProfit"))
                if len(rows) < 100:
                    complete = True
                    break
                nxt = str(response["data"].get("endId") or "")
                if not nxt or nxt == cursor:
                    break
                cursor = nxt
        return {"status": "ok" if complete else "incomplete", "count": len(by_id),
                "net": sum(by_id.values(), Decimal(0)),
                "demo": demo in {"1","true","yes","on"}, "days": min(max(int(days),1),30)}
    except Exception as exc:
        return {"status": "failed", "detail": type(exc).__name__}
    finally:
        if exchange is not None:
            try:
                await asyncio.wait_for(exchange.close(), timeout=3)
            except Exception:
                pass
