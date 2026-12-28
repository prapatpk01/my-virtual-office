"""Offline fill-evidence checks for Sentinel V5.3 (no exchange access).

This is a diagnostic only. It consumes previously exported or mocked receipts;
it does not authorize entries, submit/amend orders, or modify runtime state.
Quantities must already be normalized to the same base-asset units.
"""
from decimal import Decimal, InvalidOperation
from collections.abc import Mapping


def _number(value):
    try:
        result = Decimal(str(value))
        return result if result.is_finite() else None
    except (InvalidOperation, ValueError, TypeError):
        return None


def audit_fill_evidence(*, order_id, symbol, side, expected_qty, fills,
                        pending=False, quantity_tolerance="0.00000001"):
    """Return diagnostic status, weighted price, fees, and observed quantity.

    Missing, ambiguous, partial or conflicting evidence is never reported as
    confirmed. Fee currencies remain separate; no implicit FX conversion.
    This does not decide whether a position is open or safe to trade.
    """
    target, tolerance = _number(expected_qty), _number(quantity_tolerance)
    report = {"status": "UNVERIFIED", "quantity": None, "avg_price": None,
              "fees": {}, "issues": []}
    issues = report["issues"]
    if pending:
        issues.append("UNRESOLVED_ORDER")
    if not order_id or not symbol or side not in ("long", "short"):
        issues.append("INVALID_EXPECTATION")
    if target is None or target <= 0 or tolerance is None or tolerance < 0:
        issues.append("INVALID_EXPECTED_QUANTITY")
    if issues:
        return report
    seen = {}
    qty = notional = Decimal(0)
    fees = {}
    for fill in fills:
        if not isinstance(fill, Mapping):
            issues.append("MALFORMED_FILL")
            continue
        if fill.get("order_id") != order_id:
            continue
        if fill.get("symbol") != symbol or fill.get("position_side") != side:
            issues.append("IDENTITY_MISMATCH")
            continue
        key = fill.get("fill_id")
        q, price = _number(fill.get("quantity")), _number(fill.get("price"))
        commission = _number(fill.get("fee"))
        currency = fill.get("fee_currency")
        if (not isinstance(key, str) or not key or q is None or q <= 0
                or price is None or price <= 0 or commission is None or commission < 0
                or not isinstance(currency, str) or not currency):
            issues.append("INCOMPLETE_FILL")
            continue
        fingerprint = (q, price, commission, currency)
        if key in seen:
            if seen[key] != fingerprint:
                issues.append("CONFLICTING_DUPLICATE")
            continue
        seen[key] = fingerprint
        qty += q
        notional += q * price
        fees[currency] = fees.get(currency, Decimal(0)) + commission
    report.update(quantity=str(qty), fees={k: str(v) for k, v in fees.items()})
    if qty > 0:
        report["avg_price"] = str(notional / qty)
    if not seen:
        issues.append("NO_CONFIRMED_FILL_EVIDENCE")
    elif qty < target - tolerance:
        issues.append("PARTIAL_QUANTITY")
    elif qty > target + tolerance:
        issues.append("EXCESS_QUANTITY")
    if not issues:
        report["status"] = "MATCHED_EVIDENCE"
    return report


def audit_position_snapshot(*, symbol, side, entry_order, close_orders, fills,
                            observed_remaining, quantity_tolerance="0.00000001"):
    """Compare offline order receipts with a saved position quantity.

    Orders describe previously observed quantities, not new instructions.
    This report is diagnostic only and has no persistence or execution hooks.
    It is intended to exercise partial closes and restart reconciliation in tests.
    """
    result = {"status": "UNVERIFIED", "issues": [], "entry": None,
              "closes": [], "calculated_remaining": None}
    issues = result["issues"]
    remaining, tolerance = _number(observed_remaining), _number(quantity_tolerance)
    if remaining is None or remaining < 0 or tolerance is None or tolerance < 0:
        issues.append("INVALID_POSITION_SNAPSHOT")
        return result
    if not isinstance(entry_order, Mapping):
        issues.append("MISSING_ENTRY_ORDER")
        return result
    orders = [entry_order, *close_orders]
    if any(not isinstance(order, Mapping) for order in orders):
        issues.append("MALFORMED_ORDER")
        return result
    ids = [order.get("order_id") for order in orders]
    if any(not isinstance(key, str) or not key for key in ids):
        issues.append("MISSING_ORDER_ID")
        return result
    if len(ids) != len(set(ids)):
        issues.append("DUPLICATE_ORDER_ID")
        return result
    receipts = list(fills)
    fill_orders = {}
    for row in receipts:
        if not isinstance(row, Mapping):
            issues.append("MALFORMED_FILL")
            continue
        if row.get("order_id") not in ids:
            continue
        key = row.get("fill_id")
        if isinstance(key, str) and key:
            previous = fill_orders.setdefault(key, row["order_id"])
            if previous != row["order_id"]:
                issues.append("FILL_ID_REUSED_ACROSS_ORDERS")
    for index, order in enumerate(orders):
        report = audit_fill_evidence(
            order_id=order["order_id"], symbol=symbol, side=side,
            expected_qty=order.get("quantity"), fills=receipts,
            pending=bool(order.get("pending")), quantity_tolerance=tolerance,
        )
        if index == 0:
            result["entry"] = report
        else:
            result["closes"].append(report)
        issues.extend(f"{order['order_id']}:{issue}" for issue in report["issues"])
    if issues:
        return result
    opened = Decimal(result["entry"]["quantity"])
    closed = sum((Decimal(row["quantity"]) for row in result["closes"]), Decimal(0))
    calculated = opened - closed
    result["calculated_remaining"] = str(calculated)
    if calculated < -tolerance:
        issues.append("CLOSE_EXCEEDS_ENTRY")
    if abs(calculated - remaining) > tolerance:
        issues.append("RESTART_QUANTITY_MISMATCH")
    if not issues:
        result["status"] = "MATCHED_EVIDENCE"
    return result
