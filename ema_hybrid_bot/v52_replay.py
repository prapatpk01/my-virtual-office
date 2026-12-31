"""Offline portfolio simulator. Input: SYMBOL*.csv M5 and SYMBOL.json funding."""
from pathlib import Path
import json,sys
import pandas as pd
from hybrid_regime_v1_1 import allowed_session
from v52_research import features,NAMES,FIELDS,council,protection,health_vote
from v52_chief_research import decide as chief_decide

FEE=.0006
SLIP=.0001
STEP=pd.Timedelta(minutes=5)

def load(folder,s):
    x=pd.concat([pd.read_csv(p,header=None,names=['ts']+FIELDS) for p in Path(folder).glob(s+'*.csv')])
    x=x.drop_duplicates().set_index('ts').sort_index()
    x.index=pd.to_datetime(x.index,unit='ms',utc=True)
    x=x.loc[[allowed_session(s+'USDT',t) for t in x.index]]
    data=json.loads((Path(folder)/(s+'.json')).read_text())['data']
    rates={pd.Timestamp(int(r['fundingTime']),unit='ms',tz='UTC'):float(r['fundingRate']) for r in data if r['symbol']==s+'USDT'}
    if not rates:raise ValueError('missing funding')
    o,h=features(x,s)
    return x.to_dict('index'),o.T.to_dict('series'),h.to_dict('index'),rates

def replay(inputs,start,end,only=None,guard=True,manage=True,touch=False,weighted=True,confirm=2,chief=False,min_bias=.5,health_m15=False):
    opened={}
    done=[]
    for t in pd.date_range(start,end,freq='5min',inclusive='left'):
        options=[]
        for s,(bars,signals,health,rates) in inputs.items():
            if t not in bars:continue
            bar=bars[t]
            if s in opened:
                p=opened[s]
                p['net']-=p['d']*p['qty']*bar['open']*rates.get(t,0.)
                continue
            if t not in signals or not allowed_session(s+'USDT',t):continue
            row=signals[t]
            origin=only
            d=council(row,only)
            if chief:
                d,origin,_=chief_decide(row,min_bias=min_bias)
            elif not weighted and row.regime!='SHOCK':
                d=next((j for j in (1,-1) if sum(j*row[n]>0 for n in NAMES)>=3 and any(j*row[n]==1 for n in NAMES)),0)
            if not d:continue
            e=bar['open']*(1+d*SLIP)
            stop=row.low_stop if d==1 else row.high_stop
            risk=d*(e-stop)
            cost=2*(FEE+SLIP)*max(e,stop)
            if risk<=0 or cost/risk>.25 or (1.532*risk-cost)/(risk+cost)<1.05:continue
            options.append((sum(max(0,d*row[n]) for n in NAMES),s,d,e,stop,risk,cost,origin))
        for _,s,d,e,stop,risk,cost,origin in sorted(options,reverse=True):
            if len(opened)>=2:break
            if s in ('BTC','SOL') and any(k in ('BTC','SOL') and p['d']==d for k,p in opened.items()):continue
            qty=min(400/e,3/(risk+cost))
            opened[s]=dict(s=s,d=d,e=e,stop=stop,r=risk,cost=cost/risk,qty=qty,net=-FEE*e*qty,
                           peak=0.,tp=False,start=t,opposed=0,origin=origin)
        for s,p in list(opened.items()):
            bars,signals,health,_=inputs[s]
            if t not in bars:continue
            b=bars[t]
            d,e,r=p['d'],p['e'],p['r']
            adverse=b['low' if d==1 else 'high']
            best=b['high' if d==1 else 'low']
            close=b['close']
            now=d*(close-e)/r
            def sell(px,fraction=1.):
                q=p['qty']*fraction
                fill=px*(1-d*SLIP)
                p['net']+=q*(d*(fill-e)-FEE*fill)
                p['qty']-=q
            reason=None
            if d*(adverse-p['stop'])<=0:
                sell(p['stop'] if d*(b['open']-p['stop'])>=0 else b['open'])
                reason='STOP'
            else:
                objective=d*((best if touch else close)-e)/r
                if objective>=2:
                    if touch and not p['tp']:
                        sell(e+d*1.22*r,.6)
                        p['tp']=True
                    sell(e+d*2*r if touch else close)
                    reason='TP2'
                elif objective>=1.22 and not p['tp']:
                    sell(e+d*1.22*r if touch else close,.6)
                    p['tp']=True
                votes=list(health[t+STEP].values())
                if health_m15:
                    # Sensitivity only. Evaluate opposition on completed M15
                    # using the five directional ballots; no simulated M5 fast exit.
                    next_signal=signals.get(t+STEP)
                    votes=(list(chief_decide(next_signal,min_bias=min_bias,held=d)[2].values())
                           if next_signal is not None else [])
                p['peak']=max(p['peak'],now)
                p['opposed']=p['opposed']+1 if health_vote(votes,d) else 0
                if not reason and manage and p['opposed']>=confirm:
                    sell(close)
                    reason='VOTE'
                if not reason and t+STEP==end:
                    sell(close)
                    reason='END'
                if not reason:
                    confirmed=sum(v==d for v in votes)>=2
                    lock=protection(p['peak'],now,confirmed,p['cost']) if guard else -1.
                    if p['tp']:lock=max(lock,.15)
                    p['stop']=e+d*r*max(lock,d*(p['stop']-e)/r)
            if reason:
                done.append(dict(p,end=t+STEP,reason=reason))
                del opened[s]
    if opened:raise ValueError('incomplete final bars')
    return pd.DataFrame(done)

def summary(df):
    if df.empty:return 'n=0'
    v=df.net
    equity=pd.concat([pd.Series([0.]),v.cumsum()],ignore_index=True)
    return f'n={len(v)} WR={(v>0).mean():.1%} net={v.sum():+.2f} DD={(equity.cummax()-equity).max():.2f} PF={v[v>0].sum()/max(.00001,-v[v<0].sum()):.2f}'

if __name__=='__main__':
    data={s:load(sys.argv[1],s) for s in ('BTC','SOL','CL','XAU')}
    end=min(max(v[0]) for v in data.values())+STEP
    start=max(max(min(v[1]),min(v[3])) for v in data.values()).ceil('1D')
    print(start,end)
    for label,kw in [(n,dict(only=n,guard=False,manage=False)) for n in NAMES]+[
        ('direction',dict(weighted=False,guard=False,manage=False)),
        ('weighted',dict(guard=False,manage=False)),('guard',dict(manage=False)),
        ('health',dict(guard=False,confirm=1)),('immediate',dict(confirm=1)),('full',{}),('touch',dict(touch=True))]:
        df=replay(data,start,end,**kw)
        print(label,summary(df))
        if label=='full' and not df.empty:
            for s,g in df.groupby('s'):print(' ',s,summary(g))
            print('last 30%',summary(replay(data,(start+(end-start)*.7).ceil('5min'),end)))
