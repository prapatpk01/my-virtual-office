import bisect,json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "app"))
from trading import basket_grid_multi,basket_grid_six,smart_grid as g
m=json.load(open(sys.argv[1]))
if len(m)<=2412 or any(y[0]-x[0]!=300000 for x,y in zip(m,m[1:])):
    raise ValueError("Need contiguous Bitget 5m OHLCV with 2412 warmup bars")
def agg(ms):
    groups={}
    for r in m:groups.setdefault(r[0]//ms*ms,[]).append(r)
    return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)] for t,x in groups.items() if len(x)==ms//300000]
tf={ms:agg(ms) for ms in (300000,900000,3600000)}

# Reset the account at the boundary so the earlier run cannot carry exposure into the later one.
split=1797654300000
for start,end in [(m[2412][0],split),(split,m[-1][0]+1)]:
    books=[dict(cash=300.,legs={},closed=0,cooldown=0) for _ in range(2)]
    peak=[300.,300.]
    dd=[0.,0.]
    for idx,(t,p,*_) in enumerate(m):
        if not start<=t<end:continue
        rows=[]
        for ms,data in tf.items():
            i=bisect.bisect_left(data,[t//ms*ms])
            rows.append(data[i-200:i])
        s=g.indicators(*rows,t)
        basket_grid_six.evaluate(s,m[idx-288:idx])
        for j,b in enumerate(books):
            signal=s.copy()
            if j==0:signal.pop("breakout_level",None)
            basket_grid_six.advance(b,signal,p,t/1000)
            equity=b["cash"]+b.get("floating",0)
            peak[j]=max(peak[j],equity)
            dd[j]=max(dd[j],1-equity/peak[j])
    for j,b in enumerate(books):
        r=b["results"]
        print(start,end,("original","confirmed")[j],b["closed"],r["w"],r["gains"]/r["losses"],r["gains"]-r["losses"],dd[j])
