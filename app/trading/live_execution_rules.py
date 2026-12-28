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

def adaptive_live_size(entry, unit_risk, cash, equity, leverage, margin, max_loss):
    """Cap notional and estimated stop loss without changing SL or TP."""
    if not all(math.isfinite(x) and x>0 for x in (entry,unit_risk,cash,equity,leverage,margin,max_loss)):
        return 0.,"INVALID_LIVE_SIZE"
    available_margin=min(margin,.95*min(cash,equity))
    qty=min(available_margin*leverage/entry,max_loss/unit_risk)
    if not math.isfinite(qty) or qty<=0:
        return 0.,"INSUFFICIENT_MARGIN"
    return qty,"PASS"

def live_size(entry,unit_risk,cash,equity,leverage,margin,max_loss,mode):
    if mode=="adaptive":
        return adaptive_live_size(entry,unit_risk,cash,equity,leverage,margin,max_loss)
    if mode=="fixed":
        return fixed_live_size(entry,unit_risk,cash,equity,leverage,margin,max_loss)
    return 0.,"INVALID_LIVE_SIZING_MODE"
