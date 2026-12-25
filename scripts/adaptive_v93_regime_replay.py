"""V9.3 research replay. Run only with public Bitget OHLCV and funding files.
No connector imports or authenticated requests; candidate uses same function as shadow.
"""
from __future__ import annotations
import bisect,collections,concurrent.futures,datetime,hashlib,json,math,pickle,sys,statistics
from pathlib import Path
from trading import adaptive_v93 as v,aegis
from trading.adaptive_v93_shadow import Book,modeled_funding
ROOT=Path('/tmp/adaptive-regime-market')
SYMS=('BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT')
def utc(x):return int(datetime.datetime.fromisoformat(x+'T00:00:00+00:00').timestamp())
DEV={'dev1':(utc('2026-06-20'),utc('2026-08-20')),'dev2':(utc('2026-08-20'),utc('2026-10-20')),'dev3':(utc('2026-10-20'),utc('2026-12-25')+9*3600)}
HOLD={'reserve1':(utc('2026-03-27'),utc('2026-05-09')),'reserve2':(utc('2026-05-09'),utc('2026-06-20'))}
def load(s):
    f=ROOT/f'{s}-5m.json';rows=v.normalized(json.load(open(f)));assert all(b[0]-a[0]==300 for a,b in zip(rows,rows[1:]))
    return rows,dict(n=len(rows),first=rows[0][0],last=rows[-1][0],sha256=hashlib.sha256(f.read_bytes()).hexdigest())
def aggregate(rows,tf):
    chunks=collections.defaultdict(list)
    for r in rows:chunks[int(r[0]//tf*tf)].append(r)
    return [(t,z[0][1],max(x[2] for x in z),min(x[3] for x in z),z[-1][4],sum(x[5] for x in z)) for t,z in sorted(chunks.items()) if len(z)==tf//300]
def prep(args):
    s,stage=args
    rows,meta=load(s);windows=DEV if stage=='dev' else HOLD;start=min(a for a,b in windows.values());end=max(b for a,b in windows.values())
    # Use warmup without ever processing reserve signals during development.
    rows=[r for r in rows if start-7*86400<=r[0]<end]
    m=aggregate(rows,900);h=aggregate(rows,3600);mt=[r[0]+900 for r in m];ht=[r[0]+3600 for r in h];key=None;ctx=None
    out={};cache={}
    for j,row in enumerate(rows):
        t=row[0]+300
        if t<start or j<59:continue
        im=bisect.bisect_right(mt,t);ih=bisect.bisect_right(ht,t)
        if (im,ih)!=key:
            ctx=v.context(m[max(0,im-139):im],h[max(0,ih-89):ih]);key=(im,ih)
        five=rows[j-59:j+1]
        rec=[]
        for p in v.PROFILES[:2]:
            d=v.diagnose(five,ctx,p)
            if d.get('status')=='CANDIDATE':
                sh=aegis.inspect_m5(five,t+1)
                if sh.block:d=dict(d,status='WAIT',reason='AEGIS_BLOCK',regime='SHOCK')
            if d.get('status')!='CANDIDATE':d={k:d[k] for k in ('status','reason','regime','side') if k in d}
            rec.append(d)
        out[int(row[0])]=rec
        if j%10000==0:print('PREP',stage,s,j,len(rows),flush=True)
    pickle.dump((meta,out),open(ROOT/f'{s}-{stage}-v93.pkl','wb'),protocol=4)
    print('PREP_DONE',stage,s,len(out),flush=True)
def fund_rates(s):
    f=ROOT/f'fund-{s}.json'
    raw={int(k)//1000:float(x) for k,x in json.load(open(f)).items()}
    return raw,min(raw),max(raw)
def simulate(data,features,fund,p,window,stress=1.):
    book=Book(p,v.FEE*stress,v.SLIP*stress)
    a,b=window;events={s:{int(r[0]):r for r in data[s] if a<=r[0]<b} for s in SYMS}
    for t in range(a,b,300):
        for s in SYMS:
            row=events[s].get(t)
            if not row:continue
            f=features[s].get(t)
            candidate=None
            if f:
                d=f[1 if p.name=='selective' else 0]
                if d['regime'] not in p.enabled and d.get('status')=='CANDIDATE':candidate=dict(d,status='WAIT',reason='REGIME_DISABLED')
                elif d.get('status')=='CANDIDATE':candidate=dict(d,profile=p.name)
                else:candidate=d
            rates,first,last=fund[s]
            funding=rates.get(t) if first<=t<=last else modeled_funding(s,t)
            book.step(s,row,candidate,funding)
    book.finish(b)
    m=book.metrics();assert abs(m['net']-(book.s['cash']-1000))<.001
    return m
def run(stage):
    data={};features={};meta={};fund={}
    for s in SYMS:
        data[s],meta[s]=load(s);cache,features[s]=pickle.load(open(ROOT/f'{s}-{stage}-v93.pkl','rb'));assert cache==meta[s]
        fund[s]=fund_rates(s)
    windows=DEV if stage=='dev' else HOLD
    if stage=='dev':
        report=dict(data=meta,funding={s:dict(first=fund[s][1],last=fund[s][2],n=len(fund[s][0]),sha256=hashlib.sha256((ROOT/f'fund-{s}.json').read_bytes()).hexdigest(),modeled_adverse=v.FUNDING_EST.get(s.replace('USDT',''))) for s in SYMS},windows=DEV,holdout_windows=HOLD,results={},method='5M closed decisions; next M5 open; adverse-first OHLC; actual available Bitget funding, otherwise adverse rate estimate; 0.06% fee and .01% slip per side; stress 1.5x; $1k independently each window; no historical news calendar; no live orders')
        profiles=v.PROFILES
    else:
        report=json.load(open('/tmp/adaptive-regime-dev.json'));profiles=[next(p for p in v.PROFILES if p.name==report['selected'])]
    for p in profiles:
        res={}
        for w,window in windows.items():
            res[w]=simulate(data,features,fund,p,window);res[w+'_stress']=simulate(data,features,fund,p,window,1.5)
            rr=res[w];print(stage,p.name,w,rr['n'],rr['net'],rr['pf'],rr['dd'],'stress',res[w+'_stress']['net'],flush=True)
        if stage=='dev':report['results'][p.name]=res
        else:report['holdout']=res
    def pass_window(res,w,min_n):
        x=res[w];return x['n']>=min_n and x['net']>0 and (x['pf'] or 0)>1.10 and x['dd']<10 and res[w+'_stress']['net']>0
    if stage=='dev':
        # Freeze combined profile BEFORE reserve preparation. Module-only tests
        # diagnose edge, not a license to use reserve to select modules.
        def grade(p):
            r=report['results'][p.name];xs=[r[w] for w in DEV];ys=[r[w+'_stress'] for w in DEV]
            adequate=all(x['n']>=20 for x in xs)
            score=min(x['net'] for x in xs)+.3*min(x['net'] for x in ys)-.2*max(x['dd'] for x in xs) if adequate else -1e6
            return all(pass_window(r,w,20) for w in DEV),score
        chosen=max(v.PROFILES[:2],key=grade);report['selected']=chosen.name;report['dev_qualified']=grade(chosen)[0]
        print('LOCKED',chosen.name,report['dev_qualified'],flush=True);path='/tmp/adaptive-regime-dev.json'
    else:
        report['qualified']=report['dev_qualified'] and all(pass_window(report['holdout'],w,15) for w in HOLD)
        print('QUALIFIED',report['qualified'],flush=True);path='/tmp/adaptive-regime-report.json'
    json.dump(report,open(path,'w'),indent=2,allow_nan=False)
if __name__=='__main__':
    stage=sys.argv[1]
    if len(sys.argv)>2 and sys.argv[2]=='prepare':
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(prep,[(s,stage) for s in SYMS]))
    else:run(stage)
