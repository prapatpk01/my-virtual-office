"""Read-only account inventory, adapted from Adaptive's startup diagnostic.

Receives an already authenticated read-only diagnostic session. No order or
account mutations, no paper ledger access, and no execution decisions.
"""
import asyncio
from decimal import Decimal, InvalidOperation


def _position_count(rows):
    if not isinstance(rows, list):
        raise ValueError("unexpected position response")
    count = 0
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("unexpected position row")
        try:
            contracts = Decimal(str(row.get("contracts")))
        except (InvalidOperation, ValueError, TypeError):
            raise ValueError("missing position quantity") from None
        if not contracts.is_finite():
            raise ValueError("invalid position quantity")
        count += int(contracts != 0)
    return count


def _order_count(rows):
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("unexpected order response")
    return len(rows)


def _plan_count(response):
    if not isinstance(response, dict) or str(response.get("code")) != "00000":
        raise ValueError("unexpected protection plan response")
    data = response.get("data")
    if not isinstance(data, dict) or "entrustedList" not in data:
        raise ValueError("missing protection plan list")
    rows = data["entrustedList"]
    if rows is None:
        rows = []
    return _order_count(rows)


async def account_inventory(account, timeout=8):
    """Read three account inventories, keeping failures distinct from zero.

    Results are counts only; orders and plans are first-response counts, not
    guaranteed complete paginated totals. Nothing is logged from raw errors.
    """
    params = {"productType": "USDT-FUTURES"}

    async def read(name, method, args, normalize):
        try:
            call = getattr(account, method)
            rows = await asyncio.wait_for(call(*args), timeout=timeout)
            return name, {"status": "OK", "count": normalize(rows)}
        except Exception as exc:
            return name, {"status": "UNAVAILABLE", "count": None, "error": type(exc).__name__}

    checks = await asyncio.gather(
        read("positions", "fetch_positions", (None, {**params, "marginCoin": "USDT"}), _position_count),
        read("open_orders", "fetch_open_orders", (None, None, None, params), _order_count),
        read("protection_plans", "privateMixGetV2MixOrderOrdersPlanPending",
             ({**params, "planType": "profit_loss", "limit": "100"},), _plan_count),
    )
    return dict(checks)
