"""V11.1 closed candle entry overlay. Legacy identifiers keep ledger attribution stable."""
from dataclasses import replace
from statistics import mean, pstdev
from .aegis import candle
from .aegis_v22 import aggregate
from .adaptive_v11 import profile
from .adaptive_cost_audit import single_tp_plan, compare
from .adaptive_council import LIVE_VERSIONS as ENGINES

def session_levels(hist, day):
    for start, required in [(day, 12), (day-86400,288)]:
        rows=[r for r in hist if start<=r[0]<start+86400]
        if (len(rows)>=required and rows[0][0]==start and
            rows[-1][0]-start==300*(len(rows)-1) and sum(r[5] for r in rows)>0
            and max(r[2] for r in rows)>min(r[3] for r in rows)):
            yield profile(rows)

def reversal(hist, last, sign, atr):
    # Sweep in discount/premium, displacement through micro structure,
    # first return to the last opposing candle's body.
    _,o,h,l,c,_=last
    if sign*(c-o)<=0:return False
    for i in range(len(hist)-7,len(hist)-1):
        zone=hist[i-20:i]
        hi=max(r[2] for r in zone);lo=min(r[3] for r in zone)
        sweep=hist[i]
        if not (sweep[3]<lo<sweep[4] if sign>0 else sweep[2]>hi>sweep[4]):continue
        pivot=max(x[2] for x in zone[-3:]) if sign>0 else min(x[3] for x in zone[-3:])
        for j in range(i+1,len(hist)):
            impulse=hist[j]
            if sign*(impulse[4]-pivot)<=0 or sign*(impulse[4]-impulse[1])<.7*atr:continue
            block=next((x for x in reversed(hist[i-1:j]) if sign*(x[4]-x[1])<0),None)
            if not block:continue
            edge=max(block[1],block[4]) if sign>0 else min(block[1],block[4])
            if sign*(edge-(hi+lo)/2)>0:continue
            if any(x[3]<=edge<=x[2] for x in hist[j+1:]):continue
            if l<=edge<=h and sign*(c-edge)>0:return True
    return False

def prepare(symbol,ops,plans,inds,rows,bar,price,fee,slip):
    bars=[candle(x) for x in rows[-577:]]
    if len(bars)<73 or not ops[3].fresh or bars[-1][0]+300!=bar:
        plans.clear()
        return [replace(x,candidate=False) for x in ops],"STALE"
    hist=bars[:-1]
    t,o,h,l,c,v=bars[-1]
    atr=mean(max(a[4],b[2])-min(a[4],b[3]) for a,b in zip(hist[-15:],hist[-14:]))
    avg=mean(x[5] for x in hist[-20:])
    if min(atr,avg)<=0:raise ValueError("No liquidity")
    rv=v/avg
    side="LONG" if c>o else "SHORT"
    sg=1 if c>o else -1
    body=abs(c-o)/max(h-l,1e-12)
    h1=aggregate(hist[-288:],3600,bar-300)
    m15=aggregate(bars[-73:],900,bar)
    def slope(seq):
        if len(seq)<5:return 0
        return (mean(x[4] for x in seq[-2:])-mean(x[4] for x in seq[-5:-2]))/atr
    ht,mt=slope(h1),slope(m15)
    mid=mean(x[4] for x in hist[-9:])
    def level(seq):
        return max(x[2] for x in seq) if sg>0 else min(x[3] for x in seq)
    prev=hist[-1]
    edge=level(hist[-21:-1])
    broke=sg*(prev[4]-edge)>0 and sg*(prev[4]-prev[1])>.7*atr
    compressed=sum(2*pstdev(x[4] for x in hist[-21-k:-1-k])<1.5*atr for k in range(3))
    retest=broke and compressed>=2 and l<=edge<=h and sg*(c-edge)>0 and rv>=1 and prev[5]>=1.3*avg and body>=.45
    failed=broke and sg*(c-edge)<=0
    rev=reversal(hist,bars[-1],sg,atr)
    trend=sg*ht>.4 and sg*mt>0
    regime=("REVERSAL" if rev else "BREAKOUT" if retest or sg*(c-level(hist[-20:]))>0
            else "PULLBACK" if trend and l<=mid<=h else "TREND" if abs(ht)>.4 else "RANGE")
    rr={"BREAKOUT":1.35,"TREND":1.30,"PULLBACK":1.25,"REVERSAL":1.20,"RANGE":1.15}[regime]
    ops=list(ops)
    def offer(i,trigger,style,stop,quality):
        if not ops[i].fresh:return
        name=ENGINES[i]
        risk=sg*(price-stop)
        if not .0025*price<=risk<=.03*price:return
        plans[name]=dict(entry=price,side=side,sl=stop,style=style,trigger=trigger,
                         quality=quality,cycle=str(int(t)),atr=atr,rvol=rv)
        ops[i]=replace(ops[i],side=side,candidate=True,strong=True)
    stop=(min(l,prev[3]) if sg>0 else max(h,prev[2]))-sg*.2*atr
    # E3 does not mirror E2's SMC bias. Require separate reversal evidence.
    plans.pop(ENGINES[2],None)
    ops[2]=replace(ops[2],candidate=False,side="NEUTRAL",strong=False)
    # A sweep that reclaimed a recent extreme can vote before a full OB retest.
    for i in range(len(bars)-1,len(bars)-7,-1):
        x=bars[i];window=bars[i-12:i]
        bottom=min(y[3] for y in window);top=max(y[2] for y in window)
        bull=x[3]<bottom<min(c,x[4]) and c>x[1]
        bear=x[2]>top>max(c,x[4]) and c<x[1]
        if bull!=bear:
            ops[2]=replace(ops[2],side="LONG" if bull else "SHORT",
                           strong=c>x[2] if bull else c<x[3])
            break
    if rev:
        extreme=min(x[3] for x in bars[-9:]) if sg>0 else max(x[2] for x in bars[-9:])
        offer(2,"Sweep / MSS / fresh OB","SMC_MTF_V2",extreme-sg*.2*atr,85)
    if retest:offer(3,"Squeeze retest","BREAKOUT",stop,85)
    levels=list(session_levels(hist,int(t)//86400*86400))
    wick=(min(c,o)-l if sg>0 else h-max(c,o))
    for vp in levels:
        val=vp["val" if sg>0 else "vah"]
        if l<=val<=h and sg*(c-val)>0 and wick>=abs(c-o)>0 and rv>=1.2:
            offer(4,"Session VA rejection","AUCTION",stop,85)
            break
        if trend and rv>=1.2 and body>=.5 and any(l<=z<=h and sg*(c-z)>0 and sg*(prev[4]-z)>0 for z in [vp["poc"]]+vp["lvn"]):
            offer(4,"Session POC/LVN retest","AUCTION",stop,80)
            break
    # Acceptance is context only. It never supplies an order or a strong vote.
    if ops[4].side=="NEUTRAL" and ops[4].fresh:
        vp=inds.get("E5",{})
        if vp.get("poc") and vp.get("vwap"):
            above=min(c,prev[4])>max(vp["poc"],vp["vwap"])
            below=max(c,prev[4])<min(vp["poc"],vp["vwap"])
            if above or below:
                ops[4]=replace(ops[4],side="LONG" if above else "SHORT",strong=False)
    for i,x in enumerate(ops):
        p=plans.get(x.version)
        if not x.candidate or not p:continue
        sign=1 if x.side=="LONG" else -1
        ok=x.fresh and abs(price-c)<=.65*atr and sign*(c-o)>0 and abs(c-o)<=1.5*atr
        if i==0:
            ok &= trend and sg*(c-mid)>0 and abs(c-mid)<2*atr and (l<=mid<=h or sg*(c-prev[4])>0)
        if i==1:
            ok &= sg*mt>0 and sg*ht>=0 and body>=.35 and abs(c-mid)<2*atr
        if i==3:
            ok &= retest or (compressed>=2 and body>=.55 and not failed and rv>=1.3)
        p=single_tp_plan(dict(p,regime_rr=rr))
        cost=compare(x.version,symbol.split('/')[0],p,"PASS",fee,slip)
        if not ok or not cost or cost["proposed"]!="PASS" or cost["cost_r"]>.25:
            plans.pop(x.version,None)
            ops[i]=replace(x,candidate=False,strong=False)
        else:
            plans[x.version]=dict(p,net_rr=cost["net_rr"])
    return ops,regime

def prioritize(ops,regime):
    # Do not remove opposing candidates. Council still vetoes conflicting setups.
    active=[x for x in ops if x.candidate and x.fresh]
    if len(active)<2 or len({x.side for x in active})>1:return ops
    preferred={"BREAKOUT":3,"TREND":0,"PULLBACK":1,"REVERSAL":2,"RANGE":4}.get(regime)
    if preferred is None or ops[preferred] not in active:return ops
    return [x if i==preferred else replace(x,candidate=False) for i,x in enumerate(ops)]
