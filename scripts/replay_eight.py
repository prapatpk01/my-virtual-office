import bisect,json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "app"))
from trading import basket_grid_multi, basket_grid_eight, smart_grid as g
m=json.load(open(sys.argv[1]))
if len(m)<=2412 or any(y[0]-x[0]!=300000 for x,y in zip(m,m[1:])):
    raise ValueError("Need contiguous Bitget 5m OHLCV with 2412 warmup bars")
def agg(ms):
    groups={}
    for r in m:groups.setdefault(r[0]//ms*ms,[]).append(r)
    return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)] for t,x in groups.items() if len(x)==ms//300000]
tf={ms:agg(ms) for ms in (300000,900000,3600000)}
for bg in (basket_grid_multi,basket_grid_eight):
    b=dict(cash=300.,legs={},closed=0,cooldown=0)
    peak=300.
    dd=0.
    for idx,(t,p,*_) in enumerate(m[2412:],2412):
        rows=[]
        for ms,data in tf.items():
            i=bisect.bisect_left(data,[t//ms*ms])
            rows.append(data[i-200:i])
        s=g.indicators(*rows,t)
        bg.evaluate(s,m[idx-288:idx])
        bg.advance(b,s,p,t/1000)
        equity=b["cash"]+b.get("floating",0)
        peak=max(peak,equity)
        dd=max(dd,1-equity/peak)
    print("peak-to-trough DD",dd)
    print(bg.analytics(b))
    print(bg.__file__,m[2412][0],t,b.get('results'),b['cash'],b.get('floating'))
