"""Compare the prior 6-leg strategy against the E2 policy on contiguous Bitget M5 OHLCV.
Input JSON array or JSONL: [open_ms, open, high, low, close, base_volume].
Only information from completed candles is used; price sampled at the next M5 open.
This approximates, but does not recreate, the deployed 15/60s paper execution.
"""
import bisect
import json
import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_six as six, smart_grid as grid


def replay(path):
    raw=Path(path).read_text()
    try:
        m=json.loads(raw)
    except json.JSONDecodeError:
        m=[json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(m)<=2412 or any(y[0]-x[0]!=300000 for x,y in zip(m,m[1:])):
        raise ValueError("Need contiguous 5m rows and 2412 warmup candles")
    def agg(ms):
        groups={}
        for r in m:
            groups.setdefault(r[0]//ms*ms,[]).append(r)
        return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)]
                for t,x in groups.items() if len(x)==ms//300000]
    tf={ms:agg(ms) for ms in (300000,900000,3600000)}
    split=(len(m)+2412)//2
    for lo,hi in ((2412,split),(split,len(m))):
        books={k:dict(cash=300.,legs={},closed=0,cooldown=0) for k in ("prior","e2_policy")}
        peak=dict.fromkeys(books,300.)
        dd=dict.fromkeys(books,0.)
        for idx in range(lo,hi):
            t,p,*_=m[idx]
            rows=[]
            for ms,data in tf.items():
                i=bisect.bisect_left(data,[t//ms*ms])
                rows.append(data[i-200:i])
            signal=grid.indicators(*rows,t)
            six.evaluate(signal,m[idx-288:idx])
            for k,b in books.items():
                event=six.advance(b,signal,p,t/1000)
                if k=="prior" and event.startswith("OPEN_E2_"):
                    b["basket"].pop("vwap_min_r",None)
                    b["basket"].pop("e2_deep_m15_veto",None)
                eq=b["cash"]+b.get("floating",0.)
                peak[k]=max(peak[k],eq)
                dd[k]=max(dd[k],1-eq/peak[k])
        kst=timezone(timedelta(hours=9))
        print("PERIOD KST",datetime.fromtimestamp(m[lo][0]/1000,kst),datetime.fromtimestamp(m[hi-1][0]/1000,kst))
        for k,b in books.items():
            r=b.get("results",{})
            g,l=r.get("gains",0.),r.get("losses",0.)
            closed=b["closed"]
            print(k, "closed",closed,"WR",round(100*r.get("w",0)/closed,2) if closed else None,
                  "PF",round(g/l,3) if l else None,"closed_net",round(g-l,4),
                  "open_net",round(b.get("floating",0.),4),"max_DD_pct",round(dd[k]*100,3))
            print("E2", b.get("engines",{}).get("E2",{}))

if __name__=="__main__":
    replay(sys.argv[1])
