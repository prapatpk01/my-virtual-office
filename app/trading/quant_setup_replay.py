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
