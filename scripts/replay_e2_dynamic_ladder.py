"""Compare the fixed 0.85R and V3 dynamic basket TP on the same consecutive Bitget M5 bars.
Replay only closed M15 setups using H1/M30 context. M5 open-only and both OHLC path assumptions;
no funding or actual fills; all costs as in paper logic. Usage: input.jsonl output.json [days].
"""
import bisect,json,sys
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_e2 as e2,smart_grid as g

def run(candles,days=30):
    rows=sorted(candles)
    assert all(y[0]-x[0]==300000 for x,y in zip(rows,rows[1:])), "missing or duplicate M5 bars"
    assert len(rows)>=days*288+2400, "need 30 days plus H1 warmup"
    start=len(rows)-days*288
    def aggregate(ms):
        groups=defaultdict(list)
        for r in rows:groups[r[0]//ms*ms].append(r)
        return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)] for t,x in groups.items() if len(x)==ms//300000]
    tfs={ms:aggregate(ms) for ms in (900000,1800000,3600000)}
    ts={ms:[r[0] for r in v] for ms,v in tfs.items()}
    def signal(t):
        a=[]
        for ms,n in ((900000,288),(1800000,200),(3600000,200)):
            i=bisect.bisect_left(ts[ms],t//ms*ms)
            a.append(tfs[ms][max(0,i-n):i])
        s=g.indicators(*a,t,entry_period=900000,context_periods=(1800000,3600000))
        e2.evaluate(s,a[0],vwap_mode="direction")
        return s
    scenarios={}
    for name,schedule in (("fixed_085",(.85,)*5),("dynamic_v3",e2.V31_TARGET_SCHEDULE)):
        for path in ("open_only","O-H-L-C","O-L-H-C"):
            b=dict(cash=300.,legs={},closed=0,cooldown=0)
            scenarios[name+"_"+path]=dict(b=b,schedule=schedule,path=path,peak=300.,dd=0.,trades=[],opens=0,max_risk=0.)
    def sample(sc,s,p,t):
        b=sc["b"]
        event=e2.advance(b,s,p,t,sizing_mode="margin",target_schedule=sc["schedule"],entry_model=e2.V3_VERSION)
        if event.startswith("OPEN"):
            sc["opens"]+=1;sc["max_risk"]=max(sc["max_risk"],b["basket"]["risk"])
        if event.startswith("CLOSE"):sc["trades"].append(dict(b["history"][0]))
        eq=b["cash"]+b.get("floating",0)
        sc["peak"]=max(sc["peak"],eq);sc["dd"]=max(sc["dd"],1-eq/sc["peak"])
    def move(sc,s,p0,p1,t):
        # Process every crossed grid/exit level in price order; strict TP uses next price tick.
        b=sc["b"];cur=p0
        while b.get("basket"):
            a=b["basket"];n=len(a["fills"]);d=a["d"];v=e2.values(a,cur)
            tp=v["tp"]+d*.000001
            levels=[a["stop"],tp]
            if n<5:levels.append(a["levels"][n])
            crossed=[x for x in levels if (cur<x<=p1 if p1>cur else p1<=x<cur)]
            if not crossed:break
            nxt=min(crossed) if p1>cur else max(crossed)
            sample(sc,s,nxt,t);cur=nxt
        sample(sc,s,p1,t)
    previous_bucket=None
    for t,o,h,l,c,*_ in rows[start:]:
        bucket=t//900000
        if bucket!=previous_bucket:
            s=signal(t);previous_bucket=bucket
        for sc in scenarios.values():
            sample(sc,s,o,t/1000)
            if sc["path"]=="open_only":continue
            path=[o,h,l,c] if sc["path"]=="O-H-L-C" else [o,l,h,c]
            for j,(a,z) in enumerate(zip(path,path[1:]),1):
                move(sc,s,a,z,t/1000+j*75)
    results={}
    for k,sc in scenarios.items():
        b=sc["b"];r=b.get("results",{});n=b["closed"];w=r.get("w",0);losses=r.get("l",0);gain,loss=r.get("gains",0.),r.get("losses",0.)
        counts=Counter(str(x["count"])+"_"+x["reason"] for x in sc["trades"])
        pnls=defaultdict(float)
        for x in sc["trades"]:pnls[str(x["count"])]+=x["net"]
        results[k]=dict(n=n,w=w,l=losses,wr=w/n if n else None,pf=gain/loss if loss else None,net=gain-loss,avg_win=gain/w if w else None,avg_loss=-loss/losses if losses else None,dd=sc["dd"],floating=b.get("floating",0),opens=sc["opens"],max_risk=sc["max_risk"],counts=dict(counts),net_by_count=dict(pnls))
    return dict(start=rows[start][0],end=rows[-1][0]+300000,source="Bitget BTCUSDT USDT-FUTURES 5m",results=results)

if __name__=="__main__":
    data=[json.loads(x) for x in open(sys.argv[1])]
    result=run(data,int(sys.argv[3]) if len(sys.argv)>3 else 30)
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
