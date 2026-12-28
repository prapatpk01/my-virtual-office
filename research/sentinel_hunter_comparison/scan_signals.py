"""Use pinned production pure signal functions on closed archived Bitget bars."""
import json, pathlib, datetime, bisect, concurrent.futures, collections, hashlib
from smc_reversal_v11 import Bar
from smc_reversal_v12 import scan, SetupConfig,RiskConfig,price_plan
from trading.strategies.sentinel_quant_strategy import Bar as SBar
from trading.strategies import sentinel_momentum_runner_v5 as v5, sentinel_momentum_runner_v51 as v51, sentinel_fib_v52 as fib
UTC=datetime.timezone.utc
END=int(datetime.datetime(2026,12,27,tzinfo=UTC).timestamp());START60=END-60*86400; START30=END-30*86400
SYMS=['BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT']
FROZEN=json.load(open('v12_frozen.json'))
HSET=SetupConfig(**FROZEN['setup']);HRISK=RiskConfig(**FROZEN['risk'])
def source(s):
    rows=json.load(open(f'data/{s}.json'))
    m=[Bar(int(x[0])//1000+300,*[float(y) for y in x[1:6]]) for x in rows]
    assert len(m)==24768 and m[-1].t==END and all(b.t-a.t==300 for a,b in zip(m,m[1:]))
    return m
def aggregate(bars,step):
    groups={}
    for b in bars:
        t=((b.t-1)//step+1)*step
        groups.setdefault(t,[]).append(b)
    return [Bar(t,bb[0].o,max(b.h for b in bb),min(b.l for b in bb),bb[-1].c,sum(b.v for b in bb))
      for t,bb in sorted(groups.items()) if t<=END and len(bb)==step//300]
def to_s(b,step):return SBar((b.t-step)*1000,b.o,b.h,b.l,b.c,b.v)
def work(sym):
    m=source(sym);tf=[aggregate(m,step) for step in (900,3600,14400)]
    st=[[to_s(b,d) for b in a] for a,d in zip(tf,(900,3600,14400))]
    times=[[b.t for b in a] for a in tf]
    sigs={};trail={};counts=collections.Counter()
    # Store real closed H1 trail per timestamp and exact hourly signal.
    for i,b in enumerate(tf[1]):
        if b.t<START60-3600 or b.t>=END:continue
        h=st[1][max(0,i-99):i+1];fidx=bisect.bisect_right(times[2],b.t)
        f=st[2][max(0,fidx-100):fidx]
        trail[b.t]=v5.trail_levels(h)
        if b.t<START60:continue
        d,p=v51.evaluate(h,f,v51.PROFILES[-1]);counts['D:'+d['reason']]+=1
        if p:sigs.setdefault(b.t,[]).append(p)
    for i,b in enumerate(tf[0]):
        if not START60<=b.t<END:continue
        # Necessary close-direction condition from production Fib code.
        # Neither directional trigger can pass if this fails.
        if i==0 or not ((b.c>b.o and b.c>tf[0][i-1].c) or (b.c<b.o and b.c<tf[0][i-1].c)):
            counts['F:DIR_PREFILTER']+=1;continue
        hidx=bisect.bisect_right(times[1],b.t)
        d,p=fib.evaluate(st[0][max(0,i-599):i+1],st[1][max(0,hidx-420):hidx])
        counts['F:'+d['reason']]+=1
        if p:sigs.setdefault(b.t,[]).append(p)
    hunter=scan(m,*tf,start=START60,asof=END,config=HSET)
    for p in hunter:
        if p['asof']>=END:continue
        # Existing frozen Hunter gates and costs, fixed parameters.
        why,plan=price_plan(p,HRISK,entry=p['entry'],cost_price=p['entry']*.0014)
        counts['H:'+why]+=1
        if plan:sigs.setdefault(p['asof'],[]).append(dict(module='SMC_HUNTER_V12',side=p['side'].lower(),sign=1 if p['side']=='LONG' else -1,
            atr=p['atr'],ts=p['asof']*1000,signal_close=p['entry'],hunter=p))
    out={'signals':sigs,'trail':trail,'counts':dict(counts)}
    pathlib.Path(f'signals_{sym}.json').write_text(json.dumps(out,separators=(',',':')))
    print(sym,dict(counts),flush=True)
    return sym
if __name__=='__main__':
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        print(list(pool.map(work,SYMS)))
