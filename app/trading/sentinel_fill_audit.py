"""Offline fill-evidence checks for Sentinel V5.3 (no exchange access).

This is a diagnostic only. It consumes previously exported or mocked receipts;
it does not authorize entries, submit/amend orders, or modify runtime state.
Quantities must already be normalized to the same base-asset units.
"""
from decimal import Decimal, InvalidOperation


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
        if fill.get("order_id") != order_id:
            continue
        if fill.get("symbol") != symbol or fill.get("position_side") != side:
            issues.append("IDENTITY_MISMATCH")
            continue
        key = fill.get("fill_id")
        q, price = _number(fill.get("quantity")), _number(fill.get("price"))
        commission = _number(fill.get("fee"))
        currency = fill.get("fee_currency")
        if (not key or q is None or q <= 0 or price is None or price <= 0
                or commission is None or commission < 0 or not currency):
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
