"""HYBRID REGIME HUNTER V1.0. Offline, cached public candles, no exchange APIs/orders.
Opening timestamp input; all indicators/structures at closed-bar time.
"""
from __future__ import annotations
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
SYMBOLS=('BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT')
END=pd.Timestamp('2026-12-27T00:00:00Z')
START=END-pd.Timedelta(days=60);MID=END-pd.Timedelta(days=30)
FEE=.0006;SLIP=.0002;CAP=400.;RISK=1.5
def load(path):
    raw=Path(path).read_bytes();rows=json.loads(raw)
    df=pd.DataFrame([r[:6] for r in rows],columns=['t','open','high','low','close','volume'])
    df.index=pd.to_datetime(df.pop('t').astype('int64'),unit='ms',utc=True);df=df.astype(float).sort_index()
    assert df.index.is_unique and df.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=5)).all()
    assert np.isfinite(df.to_numpy()).all() and (df[['open','high','low','close']]>0).all().all() and (df.volume>=0).all()
    assert (df.high>=df[['open','low','close']].max(axis=1)).all() and (df.low<=df[['open','high','close']].min(axis=1)).all()
    return df,hashlib.sha256(raw).hexdigest()
def resample(df,minutes):
    return df.resample(f'{minutes}min',label='right',closed='left').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna()
def feats(d):
    d=d.copy();h,l,c=d.high,d.low,d.close
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    def w(x):return x.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    d['atr']=w(tr); up=h.diff();dn=-l.diff()
    p=100*w(up.where((up>dn)&(up>0),0))/d.atr.replace(0,np.nan)
    m=100*w(dn.where((dn>up)&(dn>0),0))/d.atr.replace(0,np.nan)
    d['adx']=w((100*(p-m).abs()/(p+m).replace(0,np.nan)))
    d['ema50']=c.ewm(span=50,adjust=False,min_periods=50).mean();d['ema200']=c.ewm(span=200,adjust=False,min_periods=200).mean()
    d['slope']=d.ema50-d.ema50.shift(3)
    d['rvol']=d.volume/d.volume.shift().rolling(20).mean().replace(0,np.nan)
    mf=((2*c-h-l)/(h-l).replace(0,np.nan)).fillna(0)*d.volume
    d['cmf']=mf.rolling(20).sum()/d.volume.rolling(20).sum().replace(0,np.nan)
    # Micro BOS of completed 3 bars; not including signal bar.
    d['microhi']=h.shift().rolling(3).max();d['microlo']=l.shift().rolling(3).min()
    return d
def context(base,sym,variant='baseline'):
    h=feats(resample(base,60))
    # Prior UTC day: shift daily index to end of preceding day / next day's open.
    daily=base.resample('1D',label='right',closed='left').agg({'high':'max','low':'min'})
    h['pdh']=daily.high.reindex(h.index,method='ffill');h['pdl']=daily.low.reindex(h.index,method='ffill')
    sessions=base.resample('8h',label='right',closed='left').agg({'high':'max','low':'min'})
    sessions=sessions[sessions.index.hour.isin([8,16])]
    h['sh']=sessions.high.reindex(h.index,method='ffill');h['sl']=sessions.low.reindex(h.index,method='ffill')
    # H1 timestamp is close; at midnight previous day's range is now known.
    hi=h.high.values;lo=h.low.values;c=h.close.values
    lastH=lastL=None;oldH=oldL=None;imp=None
    out=[]; deep=.786 if sym in ('SOLUSDT','XAUUSDT') else .618
    for i,(ts,row) in enumerate(h.iterrows()):
        a=row.atr;adx=row.adx;e50=row.ema50;e200=row.ema200
        # Confirm a pivot two bars after its occurrence; tie does not confirm.
        if i>=4:
            j=i-2
            if hi[j]>max(hi[j-2:j]) and hi[j]>max(hi[j+1:i+1]):
                oldH,lastH=lastH,(j,hi[j])
            if lo[j]<min(lo[j-2:j]) and lo[j]<min(lo[j+1:i+1]):
                oldL,lastL=lastL,(j,lo[j])
        side=0;mode='WAIT';zlo=zhi=math.nan;zoneid=-1;confluence=False;conf=0
        if i>1 and lastH and lastL:
            broke_up=c[i]>lastH[1] and c[i-1]<=lastH[1] and lastL[0]<i and hi[i]>lastL[1]
            broke_dn=c[i]<lastL[1] and c[i-1]>=lastL[1] and lastH[0]<i and lo[i]<lastH[1]
            if broke_up:imp=(i,1,lastL[1],hi[i],lastH[1],lastL[0])
            elif broke_dn:imp=(i,-1,lo[i],lastH[1],lastL[1],lastH[0])
        if all(np.isfinite(x) for x in [a,adx,e50,e200,row.slope]) and a>0:
            # A directional structure is established by the latest confirmed BOS,
            # then H1 EMA direction and slope must agree. No future pivots.
            if adx>22 and abs(e50-e200)>=.5*a and imp and i-imp[0]<=24:
                k,sg,L,H,broken,anchor=imp
                if (sg*(e50-e200)>0 and sg*row.slope>0 and sg*(c[i]-e200)>0 and H>L and c[i]>L and c[i]<H+3*a):
                    mode='TREND';side=sg;zoneid=k
                    zlo,zhi=(H-deep*(H-L),H-.5*(H-L)) if sg==1 else (L+.5*(H-L),L+deep*(H-L))
                    # Check overlap against closed known levels/imbalances,
                    # latest opposite candle in the pre-BOS leg as OB.
                    near=lambda x:zlo-.2*a<=x<=zhi+.2*a
                    overlap=lambda L2,H2:H2>=zlo-.2*a and L2<=zhi+.2*a
                    conf=int(near(e50))+int(near(broken))
                    fvg=False
                    for j in range(max(2,k-8),i+1):
                        if sg==1 and lo[j]>hi[j-2] and overlap(hi[j-2],lo[j]):fvg=True
                        if sg==-1 and hi[j]<lo[j-2] and overlap(hi[j],lo[j-2]):fvg=True
                    ob=False
                    for j in range(k-1,max(anchor-1,k-9),-1):
                        if sg*(h.close.iloc[j]-h.open.iloc[j])<0:
                            ob=overlap(lo[j],hi[j]);break
                    conf+=int(fvg)+int(ob);confluence=conf>=1
            # Range requires a valid already completed prior-day bracket,
            # no prior-hour close outside, sufficient target room. Do not
            # treat narrow ADX alone as a range.
            elif adx<20:
                brackets=[(row.pdl,row.pdh)]
                if variant=='flex':brackets.insert(0,(row.sl,row.sh))
                for low,high in brackets:
                    if np.isfinite(low) and np.isfinite(high) and 2*a<=high-low<=12*a and low<=c[i]<=high:
                        mode='RANGE';zoneid=int(ts.floor('D').timestamp()) if variant=='baseline' else hash((round(low,8),round(high,8)));zlo=low;zhi=high;confluence=True;conf=1;break
        out.append((mode,side,zoneid,zlo,zhi,confluence,conf,adx,a,e50,e200))
    return pd.DataFrame(out,index=h.index,columns=['mode','bias','zoneid','zlo','zhi','conf','conf_n','h_adx','h_atr','h_ema50','h_ema200'])
def allowed_session(sym,t):
    # match existing bots' commodity early-open window: Sun 18 UTC to Fri 22 UTC
    return sym in ('BTCUSDT','SOLUSDT') or t.weekday()<4 or (t.weekday()==4 and t.hour<22) or (t.weekday()==6 and t.hour>=18)
def signals(base,sym,mins,volume,ctx,variant='baseline',costcap=.20,min_room=1.5):
    e=feats(resample(base,mins)).join(ctx.reindex(resample(base,mins).index,method='ffill'))
    records={};pending=None;counts={};labels={}
    def count(k):counts[k]=counts.get(k,0)+1
    def signal(i,t,r,sg,anchor,kind):
        a=r.atr
        body=abs(r.close-r.open);span=r.high-r.low
        wick=(min(r.open,r.close)-r.low) if sg==1 else (r.high-max(r.open,r.close))
        prev=e.iloc[i-1]
        eng=(sg*(r.close-r.open)>0 and sg*(prev.close-prev.open)<0 and min(r.open,r.close)<=min(prev.open,prev.close) and max(r.open,r.close)>=max(prev.open,prev.close))
        rejection=span>0 and wick>=max(1.5*body,.3*span) and sg*(r.close-r.open)>0
        strong=bool(rejection or eng)
        volOK=np.isfinite(r.rvol) and r.rvol>1.2
        flow=np.isfinite(r.cmf) and sg*r.cmf>0
        if volume=='strict' and not volOK:count('VOLUME');return
        if volume=='score' and (not(volOK or flow) if variant=='flex' else int(volOK)+int(flow)+int(strong)<2):count('VOLUME_SCORE');return
        sl=anchor-sg*.5*a;dist=sg*(r.close-sl)
        if not .4*a<=dist<=5*a:count('STOP_RANGE');return
        cost=(2*FEE+2*SLIP)*r.close/dist
        if cost>costcap:count('COST');return
        target=2.2
        if kind=='RANGE':
            room=sg*((r.zhi if sg==1 else r.zlo)-r.close)/dist
            if room<min_room:count('ROOM');return
            target=min(target,room)
        records[t]=dict(side=sg,sl=sl,signal=r.close,atr=a,mode=kind,tp2r=target,zoneid=int(r.zoneid),room=r.zhi if sg==1 else r.zlo)
        count('SIGNALS_'+kind)
    for i,(t,r) in enumerate(e.iterrows()):
        if t<START-pd.Timedelta(hours=1) or i<30:continue
        if r['mode'] not in ('TREND','RANGE') or not np.isfinite(r.atr) or r.atr<=0 or not allowed_session(sym,t):
            pending=None;continue
        count('BARS_'+r['mode'])
        # Keep AOI/sweep state bounded; reset on new regime / anchor.
        key=(r['mode'],r.zoneid,r.bias)
        if pending and (pending['key']!=key or i-pending['i']>4):pending=None
        mode=r['mode']
        if mode=='TREND' and r.conf:
            sg=int(r.bias)
            touch=r.low<=r.zhi and r.high>=r.zlo
            if touch and pending is None:pending=dict(key=key,i=i,side=sg,anchor=r.low if sg==1 else r.high,pa=False)
            if pending:
                pending['anchor']=min(pending['anchor'],r.low) if sg==1 else max(pending['anchor'],r.high)
                body=abs(r.close-r.open);span=r.high-r.low
                wick=(min(r.open,r.close)-r.low) if sg==1 else (r.high-max(r.open,r.close))
                prev=e.iloc[i-1]
                eng=sg*(r.close-r.open)>0 and sg*(prev.close-prev.open)<0 and min(r.open,r.close)<=min(prev.open,prev.close) and max(r.open,r.close)>=max(prev.open,prev.close)
                reject=span>0 and wick>=max(body*1.5,span*.3) and sg*(r.close-r.open)>0
                pending['pa']=pending['pa'] or reject or eng
                micro=r.close>r.microhi if sg==1 else r.close<r.microlo
                # The direction must reclaim the AOI, but cannot chase far.
                near=(r.close>=r.zlo and r.close<=r.zhi+.75*r.atr) if sg==1 else (r.close<=r.zhi and r.close>=r.zlo-.75*r.atr)
                if (pending['pa'] and micro if variant=='baseline' else (reject or eng or (pending['pa'] and micro))) and near:
                    signal(i,t,r,sg,pending['anchor'],'TREND');pending=None
        elif mode=='RANGE':
            su=r.low<r.zlo-.02*r.atr and r.close>=r.zlo and r.close<r.zhi
            sd=r.high>r.zhi+.02*r.atr and r.close<=r.zhi and r.close>r.zlo
            if su!=sd and pending is None:
                sg=1 if su else -1;pending=dict(key=key,i=i,side=sg,anchor=r.low if sg==1 else r.high)
            if pending:
                sg=pending['side'];pending['anchor']=min(pending['anchor'],r.low) if sg==1 else max(pending['anchor'],r.high)
                micro=r.close>r.microhi if sg==1 else r.close<r.microlo
                near=(r.zlo<=r.close<=r.zlo+.30*(r.zhi-r.zlo)) if sg==1 else (r.zhi-.30*(r.zhi-r.zlo)<=r.close<=r.zhi)
                if micro and near:
                    signal(i,t,r,sg,pending['anchor'],'RANGE');pending=None
    return records,counts
def simulate(base,sym,sigs,start,end,fee=FEE,slip=SLIP,costcap=.20):
    """5m intrabar conservative model. Entry next candle open; no same-candle
    lookahead. Stop before profit when ambiguous. BE applies after TP1, same
    bar retrace conservatively stops remainder if both touched."""
    trades=[];p=None;last_exit=pd.Timestamp('2000-01-01T00:00Z')
    def realize(p,price,frac,reason,t):
        exit_px=price*(1-p['side']*slip);qty=p['qty']*frac
        return qty*p['side']*(exit_px-p['entry'])-fee*qty*(p['entry']+exit_px),exit_px
    def finish(t,price,reason):
        nonlocal p,last_exit
        net,exit_px=realize(p,price,p['remaining'],reason,t);net+=p['partial']
        trades.append(dict(symbol=sym,mode=p['mode'],entry_time=p['t'].isoformat(),exit_time=t.isoformat(),entry=p['entry'],exit=exit_px,sl_initial=p['initial_sl'],qty=p['qty'],risk_cash=p['risk_cash'],net=net,R=net/p['risk_cash'],reason=reason,tp1=p['trimmed']))
        p=None;last_exit=t
    sub=base.loc[(base.index>=start)&(base.index<end)]
    for t,r in sub.iterrows():
        if p is None and t in sigs and t-last_exit>=pd.Timedelta(minutes=30) and allowed_session(sym,t):
            s=sigs[t];sg=s['side'];entry=r.open*(1+sg*slip);dist=sg*(entry-s['sl'])
            if 0<dist<=5*s['atr'] and sg*(entry-s['signal'])<=.25*s['atr'] and (2*fee+2*slip)*entry/dist<=costcap:
                targetr=s['tp2r']
                if s['mode']=='RANGE':targetr=min(2.2,sg*(s['room']-entry)/dist)
                if targetr>=1.5:
                    qty=min(CAP/entry,RISK/(dist+(2*fee+2*slip)*entry))
                    if qty>0:p=dict(side=sg,entry=entry,sl=s['sl'],initial_sl=s['sl'],tp1=entry+sg*1.5*dist,tp2=entry+sg*targetr*dist,qty=qty,risk_cash=dist*qty,t=t,mode=s['mode'],trimmed=False,remaining=1.,partial=0.)
        if p is None:continue
        sg=p['side']
        stop=r.low<=p['sl'] if sg==1 else r.high>=p['sl']
        hit1=r.high>=p['tp1'] if sg==1 else r.low<=p['tp1']
        hit2=r.high>=p['tp2'] if sg==1 else r.low<=p['tp2']
        close_t=t+pd.Timedelta(minutes=5)
        if stop:
            # Handle gap through SL unfavorably.
            px=min(r.open,p['sl']) if sg==1 else max(r.open,p['sl'])
            finish(close_t,px,'BE' if p['trimmed'] else 'SL');continue
        if not p['trimmed'] and hit1:
            net,_=realize(p,p['tp1'],.5,'TP1',close_t);p['partial']+=net;p['trimmed']=True;p['remaining']=.5
            p['sl']=p['entry']*(1+sg*(2*fee+slip))
            retrace=r.low<=p['sl'] if sg==1 else r.high>=p['sl']
            # Same-bar ordering unknown when both BE/TP2 touched: prefer BE.
            if retrace:finish(close_t,p['sl'],'BE_SAME_BAR');continue
        if p and p['trimmed'] and hit2:finish(close_t,p['tp2'],'TP2');continue
        if p and close_t-p['t']>=pd.Timedelta(hours=24):
            finish(close_t,r.close,'TIME_EXIT')
    if p and len(sub):
        finish(end,sub.iloc[-1].close,'WINDOW_END')
    return trades
def metrics(rows,start_balance=300):
    v=np.array([x['net'] for x in rows],float);rr=np.array([x['R'] for x in rows],float)
    wins=(v>1e-9).sum();loss=(v<-1e-9).sum();neg=-v[v<0].sum();pos=v[v>0].sum()
    eq=start_balance+np.r_[0,np.cumsum(v)];dd=((np.maximum.accumulate(eq)-eq)/np.maximum.accumulate(eq)).max()*100
    return dict(n=len(v),wins=int(wins),losses=int(loss),wr=round(100*wins/len(v),2) if len(v) else None,net=round(v.sum(),4),sumR=round(rr.sum(),4),avgR=round(rr.mean(),4) if len(v) else None,pf=round(pos/neg,4) if neg>0 else None,closedDDpct=round(dd,4),tp1=sum(x['tp1'] for x in rows))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data',default='data');ap.add_argument('--output',default='results.json');ap.add_argument('--variant',choices=['baseline','flex'],default='baseline');ap.add_argument('--cost-cap',type=float,default=.20);args=ap.parse_args()
    result={'coverage':{},'config':{'start':START.isoformat(),'mid':MID.isoformat(),'end':END.isoformat(),'risk_budget':RISK,'notional_cap':CAP,'fee_per_side':FEE,'slippage_per_side':SLIP,'variant':args.variant,'cost_cap':args.cost_cap,'note':'No funding/quote-level fills; closed-equity drawdown. Four independent $300 sleeves; aggregate DD on $1,200; validation is final 30d. Shifted confirmed pivot and next-open fills.'},'metrics':{},'trades':{}}
    for sym in SYMBOLS:
        base,sha=load(Path(args.data)/(sym+'.json'));result['coverage'][sym]=dict(rows=len(base),first=base.index[0].isoformat(),last=base.index[-1].isoformat(),sha256=sha)
        ctx=context(base,sym,args.variant);print(sym,'regimes',ctx.loc[START:END].mode.value_counts().to_dict() if False else ctx.loc[START:END]['mode'].value_counts().to_dict(),flush=True)
        for mins in (5,15):
            for vo in ('strict','score'):
                name=f'{mins}M-{vo}';sig,counts=signals(base,sym,mins,vo,ctx,args.variant,args.cost_cap)
                for label,a,b in [('60D',START,END),('CAL30',START,MID),('VAL30',MID,END)]:
                    t=simulate(base,sym,sig,a,b,costcap=args.cost_cap);key=f'{name}/{label}/{sym}'
                    result['trades'][key]=t;result['metrics'][key]=dict(metrics(t),TREND=metrics([x for x in t if x['mode']=='TREND']),RANGE=metrics([x for x in t if x['mode']=='RANGE']),diagnostics=counts)
                print(name,sym,metrics(result['trades'][f'{name}/60D/{sym}']),flush=True)
    for mins in (5,15):
        for vo in ('strict','score'):
            n=f'{mins}M-{vo}'
            for label in ('60D','CAL30','VAL30'):
                rows=sorted([x for s in SYMBOLS for x in result['trades'][f'{n}/{label}/{s}']],key=lambda x:x['exit_time'])
                result['metrics'][f'{n}/{label}/ALL']=dict(metrics(rows,1200),TREND=metrics([x for x in rows if x['mode']=='TREND'],1200),RANGE=metrics([x for x in rows if x['mode']=='RANGE'],1200))
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False))
    print('AGGREGATE')
    for k,v in result['metrics'].items():
        if k.endswith('/ALL'):print(k,{a:v[a] for a in ('n','wr','net','sumR','pf','closedDDpct','tp1')},flush=True)
if __name__=='__main__':main()
