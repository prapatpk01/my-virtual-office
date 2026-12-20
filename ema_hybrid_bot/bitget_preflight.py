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

    def log_line(self) -> str:
        if self.status != "ok":
            return f"[EMA BITGET PREFLIGHT] {self.status}: {self.detail}; no orders sent"
        return (
            "[EMA BITGET PREFLIGHT] ok: authenticated Classic USDT-FUTURES GETs; "
            f"funded={self.funded} positions={self.positions} pending_orders={self.orders} "
            f"pending_plans={self.plans}; no orders sent; LIVE remains disabled"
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


async def run_probe(
    env: Mapping[str, str] | None = None, *, factory=None, deadline: float = 16.0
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
            for step, name, extra in READS:
                response = await getattr(exchange, name)({"productType": product, **extra})
                order_page = step not in {"accounts", "positions"}
                data = _rows(response, "entrustedList" if order_page else None)
                # A full page is not a complete snapshot. Do not imply the count
                # is exact and never let a partial read become an "empty" result.
                if order_page and len(data) >= 100:
                    return Result("incomplete", f"{step} snapshot exceeds one page")
                results[step] = data
            step = "payload"
            accounts = [a for a in results["accounts"] if a.get("marginCoin") == "USDT"]
            if len(accounts) != 1:
                return Result("incomplete", "no unique USDT account row returned")
            funded = _numeric(accounts[0].get("accountEquity")) > 0
            positions = sum(_numeric(p.get("total")) != 0 for p in results["positions"])
            return Result(
                "ok", product, positions, len(results["orders"]),
                sum(len(results[k]) for k in ("trigger", "trailing", "protection")), funded,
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
