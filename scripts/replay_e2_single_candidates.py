"""Replay single E2 grid on contiguous 5m Bitget OHLCV JSONL, no future bars."""
import bisect,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_e2 as e2,smart_grid as g
if len(sys.argv)!=3:raise SystemExit("Usage: replay_e2_single.py candles.jsonl results.json")
m=[json.loads(x) for x in open(sys.argv[1])]
assert all(y[0]-x[0]==300000 for x,y in zip(m,m[1:]))
def agg(ms):
    groups={}
    for r in m:groups.setdefault(r[0]//ms*ms,[]).append(r)
    return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)] for t,x in groups.items() if len(x)==ms//300000]
tf={n*60000:agg(n*60000) for n in (5,15,60)}
times={k:[r[0] for r in v] for k,v in tf.items()}
modes={k:("recovering","direction",.004,.85) for k in ("base","pullback","vwap3","vwap6","no_chase","vwap6_noc","two_hist","positive_line","wide_grid","narrow_grid")}
modes["wide_grid"]=("recovering","direction",.005,.85)
modes["narrow_grid"]=("recovering","direction",.0035,.85)
start=2412;bounds=[start,start+(len(m)-start)//3,start+2*(len(m)-start)//3,len(m)]
result={}
for lo,hi in zip(bounds,bounds[1:]):
    books={k:dict(cash=300.,legs={},closed=0,cooldown=0) for k in modes}
    peak=dict.fromkeys(modes,300.);dd=dict.fromkeys(modes,0.);blocks=dict.fromkeys(modes,0);opens=dict.fromkeys(modes,0)
    for idx in range(lo,hi):
        t,p,*_=m[idx]
        a=[]
        for ms in tf:
            i=bisect.bisect_left(times[ms],t//ms*ms);a.append(tf[ms][max(0,i-200):i])
        s=g.indicators(*a,t);i=bisect.bisect_left(times[300000],t)
        rows=tf[300000][max(0,i-288):i]
        signals={}
        for k,(mac,vwap,floor,mult) in modes.items():
            if (mac,vwap) not in signals:
                v=dict(s);e2.evaluate(v,rows,macd_mode=mac,vwap_mode=vwap);signals[(mac,vwap)]=v
            b=books[k];v=dict(signals[(mac,vwap)])
            if v["trigger"].startswith("E2_"):
                d=1 if v["trigger"].endswith("LONG") else -1
                atr=v["atr"];c=rows[-1][4]
                ok=True
                if k=="pullback":ok="PULLBACK" in v["trigger"]
                if k in ("vwap3","vwap6","vwap6_noc"):ok=d*(c-v["vwap"])<=(3 if k=="vwap3" else 6)*atr
                if k in ("no_chase","vwap6_noc"):ok=ok and d*(c-v["ema"][0])<=.65*atr
                if k=="positive_line":ok=d*v["macd"]>0
                if k=="two_hist":
                    h1,h2,h3=[x[2] for x in list(e2.macd([x[4] for x in rows]))[-3:]]
                    ok=d*(h3-h2)>0 and d*(h2-h1)>0
                if not ok:v.update(trigger="WAIT_FILTER",patterns=[])
            event=e2.advance(b,v,p,t/1000,floor=floor,atr_mult=mult)
            if event=="SIZE_BELOW_MINIMUM":blocks[k]+=1
            if event.startswith("OPEN"):opens[k]+=1
            eq=b["cash"]+b.get("floating",0);peak[k]=max(peak[k],eq);dd[k]=max(dd[k],1-eq/peak[k])
    out={}
    for k,b in books.items():
        r=b.get("results",{});n=b["closed"];w=r.get("w",0);gain,loss=r.get("gains",0.),r.get("losses",0.)
        out[k]=dict(n=n,w=w,gain=gain,loss=loss,net=gain-loss,dd=dd[k],floating=b.get("floating",0),blocks=blocks[k],opens=opens[k])
        print(lo,k,n,round(w/n*100,1) if n else None,round(gain/loss,3) if loss else None,round(gain-loss,4),round(dd[k]*100,3),round(out[k]["floating"],4),flush=True)
    result[str(lo)]=out;Path(sys.argv[2]).write_text(json.dumps(result))
