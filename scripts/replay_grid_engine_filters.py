import json,bisect,sys,datetime
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
if len(sys.argv)!=3:raise SystemExit('Usage: python '+sys.argv[0]+' candles.jsonl results.json')
from trading import basket_grid_six as six,smart_grid as g,basket_grid_multi as five
m=[json.loads(x) for x in open(sys.argv[1])]
def agg(ms):
    groups={}
    for r in m:groups.setdefault(r[0]//ms*ms,[]).append(r)
    return [[t,x[0][1],max(a[2] for a in x),min(a[3] for a in x),x[-1][4],sum(a[5] for a in x)] for t,x in groups.items() if len(x)==ms//300000]
tf={n*60000:agg(n*60000) for n in (5,15,60)}
times={k:[r[0] for r in v] for k,v in tf.items()}
def variant(s,rows,kind):
    if s['trigger'] in ('VOLATILITY_GUARD','WAIT_H1'):return s
    hits=[]
    for h in s['patterns']:
        e,side=h.split('_')[0],h.rsplit('_',1)[1]
        opp='SHORT' if side=='LONG' else 'LONG'
        if e=='E6':
            if kind=='no6':continue
            if kind in ('align6','align56','dyn','dyn2') and s['quarter']!=side:continue
            if kind in ('strong6','strong56','dyn2') and (s['quarter']!=side or s['hour']!=side or rows[-1][5]<1.3*sum(x[5] for x in rows[-21:-1])/20):continue
        if e=='E5' and kind in ('align56','strong56','dyn','dyn2') and s['quarter']==opp:continue
        hits.append(h)
    v=dict(s)
    five.choose(v,hits)
    if v['trigger'].startswith('E5_'):
        v['breakout_level']=five.breakout_level(rows,1 if v['trigger'].endswith('LONG') else -1,v['atr'])
    if v['trigger'].startswith('E6_'):
        d=1 if v['trigger'].endswith('LONG') else -1
        v['breakout_level']=max(x[2] for x in rows[-13:-1]) if d==1 else min(x[3] for x in rows[-13:-1])
    return v
def plan(s,p,k):
    if k not in ('dyn','dyn2'):return None
    e=s['trigger'].split('_')[0]
    trend=s['hour']==s['quarter'] and s['hour'] in ('LONG','SHORT')
    # classic spacing for proven E1/E3/E2 and use range-aware spacing for E4;
    # breakout engines modest narrower spacing only in aligned trends.
    floor,mult=(.004,.85)
    if e=='E4':floor,mult=(.0035,1.0)
    if e in ('E5','E6') and trend:floor,mult=(.0035,1.05)
    return dict(kind=k,regime='TREND' if trend else 'RANGE' if s['hour']==s['quarter']=='RANGE' else 'TRANSITION',base_step=max(floor*p,mult*s['atr']),entry_atr=s['atr'])
start=2412;bounds=[start,start+(len(m)-start)//3,start+2*(len(m)-start)//3,len(m)]
modes=('classic','no6','align6','align56','strong6','strong56','dyn','dyn2')
result={}
for lo,hi in zip(bounds,bounds[1:]):
    books={k:dict(cash=300.,legs={},closed=0,cooldown=0) for k in modes}
    peak=dict.fromkeys(modes,300.);dd=dict.fromkeys(modes,0.);blocks=dict.fromkeys(modes,0)
    for idx in range(lo,hi):
        t,p,*_=m[idx]
        a=[]
        for ms in tf:
            i=bisect.bisect_left(times[ms],t//ms*ms);a.append(tf[ms][max(0,i-200):i])
        s=g.indicators(*a,t);i=bisect.bisect_left(times[300000],t);rows=tf[300000][max(0,i-288):i];six.evaluate(s,rows)
        for k,b in books.items():
            v=s if k=='classic' else variant(s,rows,k)
            basket=b.get('basket')
            if basket and k in ('dyn','dyn2') and basket.get('engine')=='E6' and basket['d']*(v['m5_close']-basket.get('breakout_level',v['m5_close']))<=0:
                v=dict(v,detail='VOLATILITY_GUARD')
            e=six.advance(b,v,p,t/1000,grid_plan=plan(v,p,k) if not basket else None)
            if e.startswith('OPEN_E6_') and k in ('dyn','dyn2'):b['basket']['breakout_level']=v['breakout_level']
            if e=='SIZE_BELOW_MINIMUM':blocks[k]+=1
            eq=b['cash']+b.get('floating',0.);peak[k]=max(peak[k],eq);dd[k]=max(dd[k],1-eq/peak[k])
    out={}
    for k,b in books.items():
        r=b.get('results',{});n=b['closed'];w=r.get('w',0);gain,loss=r.get('gains',0.),r.get('losses',0.)
        out[k]=dict(n=n,w=w,gain=gain,loss=loss,net=gain-loss,dd=dd[k],floating=b.get('floating',0),blocks=blocks[k],engines=b.get('engines',{}))
        print(lo,k,n,round(w/n*100,1) if n else None,round(gain/loss,3) if loss else None,round(gain-loss,4),round(dd[k]*100,3),round(out[k]['floating'],4),flush=True)
    result[str(lo)]=out
    json.dump(result,open(sys.argv[2],'w'))
