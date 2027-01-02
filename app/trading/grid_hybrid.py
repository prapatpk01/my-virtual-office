"""Dynamic Hybrid 6E policy: M5 entries, H1/M15 regime-aware selection.

Keep the proven V3.2 ATR/price spacing and frozen risk geometry. Change only
the eligibility of new E5/E6 rounds; no existing basket is re-sized.
"""
from . import basket_grid_multi as five

VERSION="DYNAMIC HYBRID 6E"
POLICY="E5_VOLUME_E6_M15"


def regime(s):
    h,q=s.get("hour"),s.get("quarter")
    if h==q=="RANGE":
        return "RANGE"
    if h==q and h in ("LONG","SHORT"):
        return "TREND_"+h
    if h not in ("LONG","SHORT","RANGE") or q not in ("LONG","SHORT","RANGE"):
        return "UNKNOWN"
    return "TRANSITION"


def filter_signals(s,rows):
    """Filter individual candidates before conflict resolution, never the whole engine pool."""
    s.update(market_regime=regime(s),blocked_patterns=[],hybrid_policy=POLICY)
    if s["trigger"] in ("VOLATILITY_GUARD","WAIT_H1"):
        return
    hits=[]
    for hit in s["patterns"]:
        engine,side=hit.split("_")[0],hit.rsplit("_",1)[1]
        opposite="SHORT" if side=="LONG" else "LONG"
        reason=None
        if engine=="E6" and s["quarter"]!=side:
            reason="M15_NOT_ALIGNED"
        if engine=="E5":
            if s["quarter"]==opposite:
                reason="M15_OPPOSITE"
            elif len(rows)<21 or rows[-1][5]<sum(x[5] for x in rows[-21:-1])/20:
                reason="RETEST_VOLUME_BELOW_AVG20"
        if reason:
            s["blocked_patterns"].append(hit+":"+reason)
        else:
            hits.append(hit)
    five.choose(s,hits)
    s.pop("breakout_level",None)
    if s["trigger"].startswith("E5_"):
        d=1 if s["trigger"].endswith("LONG") else -1
        s["breakout_level"]=five.breakout_level(rows,d,s["atr"])


def entry_plan(s,p):
    """Adapt spacing to current price and ATR, frozen for this basket."""
    atr=s["atr"]
    price_floor=.004*p
    atr_width=.85*atr
    return dict(kind=POLICY,regime=regime(s),base_step=max(price_floor,atr_width),
                entry_atr=atr,spacing_driver="ATR" if atr_width>price_floor else "PRICE_FLOOR")
