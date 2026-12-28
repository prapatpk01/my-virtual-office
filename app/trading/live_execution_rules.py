"""Adaptive live execution sizing, quote and accounting helpers."""
import math

class OrderNotSent(RuntimeError):
    """Pre-order validation rejected; no exchange trade request was attempted."""

def fixed_live_size(entry, unit_risk, cash, equity, leverage, margin, max_loss):
    """Fixed target size, never increases risk or silently shrinks order."""
    if not all(math.isfinite(x) and x>0 for x in (entry,unit_risk,cash,equity,leverage,margin,max_loss)):
        return 0.,"INVALID_LIVE_SIZE"
    if .95*min(cash,equity)<margin:
        return 0.,"INSUFFICIENT_MARGIN"
    qty=margin*leverage/entry
    if qty*unit_risk>max_loss:
        return 0.,"FIXED_SIZE_RISK_CAP"
    return qty,"PASS"
