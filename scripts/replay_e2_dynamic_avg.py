"""Replay weighted E2 grid on consecutive Bitget OHLCV, both explicit sizing interpretations."""
import bisect,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_e2 as e2,smart_grid as g
if len(sys.argv)!=3:raise SystemExit("Usage: replay_e2_dynamic_avg.py candles.jsonl results.json")
m=[json.loads(x) for x in open(sys.argv[1])]
assert all(y[0]-x[0]==300000 for x,y in zip(m,m[1:]))
def agg(ms):
    groups={}
    for r in m:groups.setdefault(r[0]//ms*ms,[]).append(r)
    return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)] for t,x in groups.items() if len(x)==ms//300000]
tf={n*60000:agg(n*60000) for n in (5,15,60)}
times={k:[r[0] for r in v] for k,v in tf.items()}
modes=("margin","risk")
start=2412;bounds=[start,start+(len(m)-start)//3,start+2*(len(m)-start)//3,len(m)]
result={}
for lo,hi in zip(bounds,bounds[1:]):
    books={k:dict(cash=300.,legs={},closed=0,cooldown=0) for k in modes}
    peak=dict.fromkeys(modes,300.);dd=dict.fromkeys(modes,0.);blocks=dict.fromkeys(modes,0);opens=dict.fromkeys(modes,0);max_risk=dict.fromkeys(modes,0.)
    for idx in range(lo,hi):
        t,p,*_=m[idx]
        a=[]
        for ms in tf:
            i=bisect.bisect_left(times[ms],t//ms*ms);a.append(tf[ms][max(0,i-200):i])
        s=g.indicators(*a,t);i=bisect.bisect_left(times[300000],t);e2.evaluate(s,tf[300000][max(0,i-288):i],vwap_mode="direction")
        for k,b in books.items():
            event=e2.advance(b,s,p,t/1000,sizing_mode=k,entry_model=e2.V3_VERSION,target_schedule=(.85,)*5)
            if event.startswith("SIZE_"):blocks[k]+=1
            if event.startswith("OPEN"):
                opens[k]+=1;max_risk[k]=max(max_risk[k],b["basket"]["risk"])
            eq=b["cash"]+b.get("floating",0);peak[k]=max(peak[k],eq);dd[k]=max(dd[k],1-eq/peak[k])
    out={}
    for k,b in books.items():
        r=b.get("results",{});n=b["closed"];w=r.get("w",0);gain,loss=r.get("gains",0.),r.get("losses",0.)
        out[k]=dict(n=n,w=w,gain=gain,loss=loss,net=gain-loss,dd=dd[k],floating=b.get("floating",0),blocks=blocks[k],opens=opens[k],max_planned_risk=max_risk[k])
        print(lo,k,n,round(w/n*100,1) if n else None,round(gain/loss,3) if loss else None,round(gain-loss,4),round(dd[k]*100,3),round(out[k]["floating"],4),round(max_risk[k],4),flush=True)
    result[str(lo)]=out;Path(sys.argv[2]).write_text(json.dumps(result))
