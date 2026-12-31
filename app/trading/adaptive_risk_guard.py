"""Persisted account-wide risk tiers for LIVE entry only."""
import math
from dataclasses import dataclass

COOLDOWN = 6 * 3600

@dataclass(frozen=True)
class Decision:
    mode: str
    risk: float
    max_positions: int
    drawdown: float
    reason: str
    state: dict

def evaluate(equity, peak, now, state):
    if not all(math.isfinite(v) and v > 0 for v in (equity, peak, now)):
        raise ValueError("Invalid account guard inputs")
    if not isinstance(state, dict):
        raise ValueError("Invalid persisted account guard")
    until = float(state.get("protect_until", 0))
    recovery = float(state.get("recovery_until", 0))
    if not all(math.isfinite(v) and v >= 0 for v in (until, recovery)):
        raise ValueError("Invalid persisted deadlines")
    peak = max(peak, equity)
    dd = max(0., (peak-equity)/peak)
    breached = equity <= .85 * peak
    if now < until or breached:
        # Renew only on expiration, not on every scan. Never reset the peak.
        if now >= until:
            until = now + COOLDOWN
        recovery = 0.
        mode, risk, count = "PROTECT", 0., 0
        reason = f"ACCOUNT_DRAWDOWN_COOLDOWN_{math.ceil(until-now)}s"
    else:
        if until:
            # Resume conservatively for one six-hour observation window.
            recovery, until = now + COOLDOWN, 0.
        if now < recovery or equity <= .90 * peak:
            mode, risk, count = "DEFENSIVE", 1.5, 1
        elif equity <= .95 * peak:
            mode, risk, count = "CAUTION", 2.5, 1
        else:
            mode, risk, count = "NORMAL", 3., 2
        if now >= recovery:
            recovery = 0.
        reason = "PASS"
    return Decision(mode, risk, count, dd, reason,
                    {"protect_until": until, "recovery_until": recovery, "mode": mode})

# Operator-approved single-entry exception, limited to this exact window.
# It never resets the peak, cooldown deadlines, or trade history.
ONE_ENTRY_KEY = "manual_reentry_20261231_once"
ONE_ENTRY_EXPIRES = 1798698720  # 15:32 KST

def one_entry_available(account, now):
    return (math.isfinite(now) and 0 < now < ONE_ENTRY_EXPIRES
            and ONE_ENTRY_KEY not in account)

def one_entry_decision(decision, account, now, open_positions, normal_cap):
    """Only the account entry lock is overridden, not the underlying state."""
    if (decision.mode != "PROTECT" or open_positions != 0
            or not one_entry_available(account, now)
            or not math.isfinite(normal_cap) or normal_cap <= 0):
        return decision, False
    return Decision("ONE_ENTRY_OVERRIDE", min(3., normal_cap), 1,
                    decision.drawdown, "PASS", decision.state), True

def reserve_one_entry(account, now, symbol):
    """Return state to durably persist BEFORE invoking the exchange adapter.

    Failed/uncertain attempts also consume this authorization; never retry blindly.
    """
    if not one_entry_available(account, now):
        raise ValueError("Single-entry authorization expired or already consumed")
    return dict(account, **{ONE_ENTRY_KEY: {"attempted_at": now, "symbol": str(symbol)}})
