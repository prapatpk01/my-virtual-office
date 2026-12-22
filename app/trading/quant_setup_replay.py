"""Bounded, read-only comparison of closed-bar *setups*, not fills or PnL."""
from collections import Counter
from .strategies import sentinel_quant_strategy as v22
from .strategies import sentinel_quant_v21_reference as v21


def compare_setups(candles, hourly, symbol, now_ms):
    b = v22.closed(candles, v22.TF, now_ms)
    h = v22.closed(hourly, 4*v22.TF, now_ms)
    counts = {"V2.1": Counter(), "V2.2": Counter()}
    checked = 0
    # At most 96 completed historical 15m bars; use the exact same input
    # for each version; future hourly closes never enter a past evaluation.
    for i in range(max(99,len(b)-96),len(b)):
        hs=[x for x in h if x.timestamp+4*v22.TF <= b[i].timestamp+v22.TF]
        if len(hs)<60:
            continue
        sample=b[max(0,i-299):i+1]
        for name, fn in (("V2.1",v21.evaluate),("V2.2",lambda a,c:v22.evaluate(a,c,symbol=symbol))):
            d,p = fn(sample,hs[-100:])
            counts[name][p["module"] if p else d["reason"]] += 1
        checked += 1
    return {"closed_bars":checked,"mode":"SETUP_ONLY_NOT_PNL","counts":{k:dict(v) for k,v in counts.items()}}


def format_setup_replay(symbol, result):
    """Readable, compact single log record for Railway (no raw dict or line splitting)."""
    counts = result.get("counts", {})
    before, after = counts.get("V2.1", {}), counts.get("V2.2", {})
    bars = result.get("closed_bars", 0)
    modules = ("MEAN_REVERSION", "VOLATILITY_EXPANSION")
    a = sum(before.get(m, 0) for m in modules)
    b = sum(after.get(m, 0) for m in modules)
    labels = {
        "NOT_BALANCED": "Market not balanced",
        "WAIT_EXPANSION": "Wait expansion",
        "WAIT_ZSCORE_REENTRY": "Wait Z-score reentry",
        "NET_RR_OR_RISK_BLOCK": "V2.1 RR/risk block",
        "NET_RR_BLOCK": "Net RR block",
        "STOP_DISTANCE_BLOCK": "Stop distance block",
        "ATR_RISK_BLOCK": "ATR risk block",
        "VOLATILITY_SHOCK": "Volatility shock",
        "SESSION_GAP_WARMUP": "Session gap warmup",
        "INSUFFICIENT_DATA": "Insufficient data",
    }
    def pair(key):
        return f"{before.get(key, 0)} → {after.get(key, 0)}"

    parts = [
        f"[QUANT SETUP REPLAY READ ONLY] {symbol}",
        f"15M closed bars: {bars}",
        "Setup only — no trades/PnL",
        "V2.1 → V2.2",
        f"🎯 SETUPS: {a} → {b} ({b-a:+d})",
        f"Mean Reversion: {pair(modules[0])}",
        f"Volatility Expansion: {pair(modules[1])}",
    ]
    risk_keys = ("NET_RR_OR_RISK_BLOCK", "NET_RR_BLOCK", "STOP_DISTANCE_BLOCK", "ATR_RISK_BLOCK")
    reasons = (set(before) | set(after)) - set(modules) - set(risk_keys)
    ordered = [k for k in labels if k in reasons]
    ordered += sorted(reasons - set(ordered))
    if ordered or any(k in before or k in after for k in risk_keys):
        parts.append("⏳ NOT SELECTED")
        parts.extend(f"{labels.get(k,k)}: {pair(k)}" for k in ordered)
        if any(k in before or k in after for k in risk_keys):
            ra = sum(before.get(k, 0) for k in risk_keys)
            rb = sum(after.get(k, 0) for k in risk_keys)
            parts.append(f"RR / Risk blocks: {ra} → {rb}")
            breakdown = [f"{labels[k]} {after[k]}" for k in risk_keys if after.get(k)]
            if breakdown:
                parts.append("V2.2 detail: " + ", ".join(breakdown))
    if not bars:
        parts.append("No eligible historical bars")
    return " | ".join(parts)
