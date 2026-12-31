"""Pure Council entry economics for live preflight and comparison.

No orders, sizing, votes, exits, or stop/target geometry are changed here.
"""
from __future__ import annotations
import math
from .adaptive_v92 import net_rr_and_risk

PROPOSED_LIMITS = {
    ("V8.4", "*"): .20,
    ("V9.3H-SK", "SOL"): .25,
    ("V9.3H-SK", "XAU"): .25,
    ("V9.3H-SK", "CL"): .25,
    ("V9.3S", "CL"): .25,
}
MIN_NET_RR = 1.10
LIVE_SINGLE_TP_R = 1.12
LIVE_SINGLE_MIN_NET_RR = .70

def single_tp_plan(plan):
    """Reprice reward only. Keep entry and stop geometry unchanged."""
    side=plan.get("side") or plan.get("direction")
    entry=float(plan["entry"]); sl=float(plan["sl"])
    sg=1 if side=="LONG" else -1 if side=="SHORT" else 0
    risk=sg*(entry-sl)
    if not sg or not math.isfinite(risk) or risk<=0 or min(entry,sl)<=0:
        raise ValueError("Invalid single-TP geometry")
    reward=float(plan.get("regime_rr",LIVE_SINGLE_TP_R))
    if "regime_rr" in plan and not 1.15<=reward<=1.35:
        raise ValueError("Invalid regime reward")
    target=entry+sg*reward*risk
    if not math.isfinite(target) or target<=0:raise ValueError("Invalid target")
    return dict(plan,tp=target,tp1=target,tp2=target,tp1_r=reward,tp2_r=reward,single_tp=True)


def compare(version, asset, plan, old_reason, fee=.0006, slip=.0001):
    """Compare economics of unchanged geometry, not final trade eligibility."""
    if not plan:
        return None
    try:
        entry, sl, tp1, tp2 = (float(plan[k]) for k in ("entry", "sl", "tp1", "tp2"))
        side = plan.get("side") or plan.get("direction")
        if side not in ("LONG", "SHORT"): return None
        sg = 1 if side == "LONG" else -1
        if not all(math.isfinite(x) and x > 0 for x in (entry, sl, tp1, tp2)): return None
        if not all(math.isfinite(x) and 0 <= x <= .01 for x in (fee, slip)): return None
        if min(sg*(entry-sl), sg*(tp1-entry)) <= 0 or sg*(tp2-tp1) < 0: return None
        cost = 2*(fee+slip)*entry/abs(entry-sl)
        rr, _ = net_rr_and_risk(entry, sl, tp1, tp2, side, fee, slip)
        cap = PROPOSED_LIMITS.get((version, asset), PROPOSED_LIMITS.get((version, "*")))
        band = ("EXCELLENT" if cost <= .15 else "GOOD" if cost <= .20 else
                "ACCEPTABLE" if cost <= .25 else "ELEVATED" if cost <= .30 else "EXPENSIVE")
        proposed = ("COST_R_GATE" if cap is not None and cost > cap + 1e-12 else
                    "NET_RR" if rr < (LIVE_SINGLE_MIN_NET_RR if plan.get("single_tp") else MIN_NET_RR) else "PASS")
        # Don't make a non-economic failure a hypothetical passing setup.
        if old_reason not in ("PASS", "COST_R_GATE", "NET_RR"):
            proposed = old_reason
        return dict(side=side, cost_r=cost, net_rr=rr, cap=cap, band=band,
                    current=old_reason, proposed=proposed)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
