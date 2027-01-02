import bisect,json,sys,datetime,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
if len(sys.argv)!=3:raise SystemExit('Usage: python '+sys.argv[0]+' candles.jsonl results.json')
from trading import basket_grid_six as six,smart_grid as g
m=[json.loads(x) for x in open(sys.argv[1])]
assert all(y[0]-x[0]==300000 for x,y in zip(m,m[1:]))
def agg(ms):
    groups={}
    for r in m:groups.setdefault(r[0]//ms*ms,[]).append(r)
    return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)] for t,x in groups.items() if len(x)==ms//300000]
pipelines={5:(5,15,60),10:(10,30,60),15:(15,30,60),30:(30,60,120)}
tf={n*60000:agg(n*60000) for n in (5,10,15,30,60,120)}
times={k:[r[0] for r in v] for k,v in tf.items()}
def plan(s,p,kind):
    if kind=='classic':return None
    if s['hour']==s['quarter']=='RANGE':reg='RANGE'
    elif s['hour']==s['quarter'] and s['hour'] in ('LONG','SHORT'):reg='TREND'
    else:reg='TRANSITION'
    if kind=='atr':floor,mult=.0025,1.0
    elif kind=='hybrid':floor,mult={'RANGE':(.0022,.95),'TREND':(.003,1.10),'TRANSITION':(.0035,1.2)}[reg]
    elif kind=='conservative':floor,mult={'RANGE':(.0028,1.0),'TREND':(.0035,1.05),'TRANSITION':(.004,1.1)}[reg]
    return dict(kind=kind,regime=reg,base_step=max(floor*p,mult*s['atr']),entry_atr=s['atr'])
start=2412
bounds=[start,start+(len(m)-start)//3,start+2*(len(m)-start)//3,len(m)]
modes={(tf,k) for tf in pipelines for k in ('classic','atr','hybrid','conservative')}
summary={}
for lo,hi in zip(bounds,bounds[1:]):
    books={k:dict(cash=300.,legs={},closed=0,cooldown=0) for k in modes}
    peak=dict.fromkeys(modes,300.);dd=dict.fromkeys(modes,0.);blocks=dict.fromkeys(modes,0);signals={};events={k:[] for k in modes}
    for idx in range(lo,hi):
        t,p,*_=m[idx]
        for n,pipeline in pipelines.items():
            periods=tuple(x*60000 for x in pipeline)
            bucket=t//periods[0]
            if n not in signals or signals[n][0]!=bucket:
                a=[]
                for ms in periods:
                    i=bisect.bisect_left(times[ms],t//ms*ms)
                    a.append(tf[ms][max(0,i-200):i])
                s=g.indicators(*a,t,entry_period=periods[0],context_periods=periods[1:])
                i=bisect.bisect_left(times[periods[0]],t//periods[0]*periods[0])
                six.evaluate(s,tf[periods[0]][max(0,i-288):i])
                signals[n]=(bucket,s)
            s=signals[n][1]
            for k in ('classic','atr','hybrid','conservative'):
                key=(n,k);b=books[key]
                e=six.advance(b,s,p,t/1000,grid_plan=plan(s,p,k) if not b.get('basket') else None)
                if e=='SIZE_BELOW_MINIMUM':blocks[key]+=1
                if e.startswith('CLOSE_'):events[key].append(dict(b['history'][0]))
                eq=b['cash']+b.get('floating',0.)
                peak[key]=max(peak[key],eq);dd[key]=max(dd[key],1-eq/peak[key])
    print("PERIOD",datetime.datetime.fromtimestamp(m[lo][0]/1000,datetime.timezone.utc),datetime.datetime.fromtimestamp(m[hi-1][0]/1000,datetime.timezone.utc),flush=True)
    out={}
    for key,b in sorted(books.items()):
        r=b.get('results',{});n=b['closed'];w=r.get('w',0);g1,l=r.get('gains',0.),r.get('losses',0.)
        v=dict(n=n,w=w,gain=g1,loss=l,net=g1-l,pf=g1/l if l else None,dd=dd[key],floating=b.get('floating',0),blocks=blocks[key],engines=b.get('engines',{}),events=events[key])
        out[str(key)]=v
        print(key,'n',n,'WR',round(w/n*100,1) if n else None,'PF',round(g1/l,3) if l else None,'net',round(g1-l,4),'DD%',round(dd[key]*100,3),'open',round(v['floating'],4),'size blocks',v['blocks'],flush=True)
    summary[str(lo)]=out
    with open(sys.argv[2],'w') as f:json.dump(summary,f)
