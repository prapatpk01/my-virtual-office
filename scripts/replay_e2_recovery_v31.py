"""Compare V3 vs V3.1 with/without VWAP on consecutive Bitget M5 candles.
Production add/exit logic, 30 days plus warmup. Open-only stress and two OHLC paths;
intrabar timestamps are simulated, so elapsed-time gates are approximate."""
import bisect,json,sys
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_e2 as e2,smart_grid as g

def run(rows,days=30):
    rows=sorted(rows);start=len(rows)-days*288
    assert start>=2400 and all(y[0]-x[0]==300000 for x,y in zip(rows,rows[1:]))
    def agg(ms):
        groups=defaultdict(list)
        for r in rows:groups[r[0]//ms*ms].append(r)
        return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)] for t,x in groups.items() if len(x)==ms//300000]
    tfs={ms:agg(ms) for ms in (900000,1800000,3600000)}
    ts={ms:[r[0] for r in v] for ms,v in tfs.items()}
    def signals(t):
        a=[]
        for ms,n in ((900000,288),(1800000,200),(3600000,200)):
            i=bisect.bisect_left(ts[ms],t//ms*ms)
            a.append(tfs[ms][max(0,i-n):i])
        base=g.indicators(*a,t,entry_period=900000,context_periods=(1800000,3600000))
        out={}
        for mode in ("direction","off"):
            s=dict(base);e2.evaluate(s,a[0],vwap_mode=mode);out[mode]=s
        return out
    scenarios={}
    for name,model,mode in (("v3_baseline",e2.V3_VERSION,"direction"),("v31_vwap",e2.V31_VERSION,"direction"),("v31_no_vwap",e2.V31_VERSION,"off")):
        for path in ("open_only","O-H-L-C","O-L-H-C"):
            b=dict(cash=300.,legs={},closed=0,cooldown=0)
            scenarios[name+"_"+path]=dict(b=b,model=model,mode=mode,path=path,peak=300.,dd=0.,trades=[],opens=0,maxrisk=0.)
    def sample(sc,s,p,t):
        b=sc["b"];event=e2.advance(b,s,p,t,entry_model=sc["model"],target_schedule=e2.V31_TARGET_SCHEDULE)
        if event.startswith("OPEN"):
            sc["opens"]+=1;sc["maxrisk"]=max(sc["maxrisk"],b["basket"]["risk"])
        if event.startswith("CLOSE"):sc["trades"].append(dict(b["history"][0]))
        eq=b["cash"]+b.get("floating",0.);sc["peak"]=max(sc["peak"],eq);sc["dd"]=max(sc["dd"],1-eq/sc["peak"])
    def move(sc,s,p0,p1,t):
        b=sc["b"];cur=p0
        while b.get("basket"):
            a=b["basket"];n=len(a["fills"]);d=a["d"];v=e2.values(a,cur)
            levels=[a["stop"],v["tp"]+d*.000001]
            if n<5:
                levels.append(e2.next_add(a,cur,t)["threshold"] if a["entry_model"] in e2.RECOVERY_MODELS else a["levels"][n])
            crossed=[x for x in levels if (cur<x<=p1 if p1>cur else p1<=x<cur)]
            if not crossed:break
            nxt=min(crossed) if p1>cur else max(crossed)
            sample(sc,s,nxt,t);cur=nxt
        sample(sc,s,p1,t)
    previous=None;setups=Counter()
    for t,o,h,l,c,*_ in rows[start:]:
        bucket=t//900000
        if bucket!=previous:
            sig=signals(t);previous=bucket
            for mode,s in sig.items():
                if s["trigger"].startswith("E2_"):setups[mode]+=1
        for sc in scenarios.values():
            s=sig[sc["mode"]];sample(sc,s,o,t/1000)
            if sc["path"]=="open_only":continue
            path=[o,h,l,c] if sc["path"]=="O-H-L-C" else [o,l,h,c]
            for j,(a,z) in enumerate(zip(path,path[1:]),1):move(sc,s,a,z,t/1000+j*75)
    results={}
    for k,sc in scenarios.items():
        b=sc["b"];r=b.get("results",{});n=b["closed"];w=r.get("w",0);l=r.get("l",0);gain,loss=r.get("gains",0.),r.get("losses",0.)
        counts=Counter(str(x["count"])+"_"+x["reason"] for x in sc["trades"])
        pnls=defaultdict(float)
        for x in sc["trades"]:pnls[str(x["count"])]+=x["net"]
        results[k]=dict(n=n,w=w,l=l,wr=w/n if n else None,pf=gain/loss if loss else None,net=gain-loss,avg_win=gain/w if w else None,avg_loss=-loss/l if l else None,dd=sc["dd"],floating=b.get("floating",0),opens=sc["opens"],max_risk=sc["maxrisk"],counts=dict(counts),net_by_count=dict(pnls))
    return dict(start=rows[start][0],end=rows[-1][0]+300000,source="Bitget BTCUSDT USDT-FUTURES 5m",setups=dict(setups),results=results)
if __name__=="__main__":
    result=run([json.loads(x) for x in open(sys.argv[1])])
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2))
    for k,v in result["results"].items():
        print(k,v["n"],v["w"],v["l"],round(v["pf"],3),round(v["net"],4),round(v["dd"]*100,3),round(v["floating"],4),v["counts"])
    print("closed M15 qualifying signals:",result["setups"])
