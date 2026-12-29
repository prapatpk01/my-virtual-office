# Export from prapatpk01/my-virtual-office, commit 16b11752749883d277338bc0c26466727640a2ad
# Source: app/trading/strategies/hybrid_regime_v11.py
# Source: app/trading/strategies/hybrid_regime_observer.py
# Original closed-candle signal logic plus pure plan helper from observer.
# DataFrame indexes: UTC candle CLOSE times. No broker or ledger.
"""Hybrid Regime V1.1 paper observer (renamed research V1.2 mixed).
Pure signal calculation; no exchange, account, or order methods.
Input indexes are CLOSED H1/M15 bar timestamps.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd
FEE=.0006
SLIP=.0002
TARGET_R=1.50
COST_CAPS={"BTCUSDT":.20,"SOLUSDT":.25,"XAUUSDT":.35,"CLUSDT":.35}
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
def context(h1,sym,variant='flex'):
    h=feats(h1)
    # Prior UTC day: shift daily index to end of preceding day / next day's open.
    daily=h1.resample('1D',label='right',closed='right').agg({'high':'max','low':'min','close':'count'});daily=daily[daily.close==24]
    h['pdh']=daily.high.reindex(h.index,method='ffill');h['pdl']=daily.low.reindex(h.index,method='ffill')
    sessions=h1.resample('8h',label='right',closed='right').agg({'high':'max','low':'min','close':'count'});sessions=sessions[sessions.close==8]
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
            if imp and abs(e50-e200)>=.5*a and (adx>22 and i-imp[0]<=24 or 20<=adx<=22 and i-imp[0]<=6):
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
def missing_bars(index,minutes,symbol):
    """Index contains UTC closes. Only ignore missing opens outside the configured session."""
    step=pd.Timedelta(minutes=minutes)
    gaps=index.to_series().diff().iloc[1:]
    skipped=0
    for end,delta in gaps[gaps!=step].items():
        if delta<=step or delta%step or delta>pd.Timedelta(days=4):
            return -1
        for opening in pd.date_range(end-delta,end-step,inclusive='left',freq=step):
            if symbol not in ('XAUUSDT','CLUSDT') or allowed_session(symbol,opening):
                return -1
            skipped+=1
    return skipped

def signals(m15,sym,ctx,costcap=.20):
    variant='flex';volume='score';min_room=1.50
    e=feats(m15).join(ctx.reindex(m15.index,method='ffill'))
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
        if i<30:continue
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

def closed_frame(bars,minutes,now_ms):
    step=minutes*60_000
    data={}
    for b in bars or []:
        t=int(b.timestamp)
        if t%step or t+step>now_ms:
            continue
        vals=[float(getattr(b,c)) for c in ('open','high','low','close','volume')]
        if not all(math.isfinite(x) for x in vals) or min(vals[:4])<=0 or vals[4]<0 or vals[1]<max(vals[0],vals[2],vals[3]) or vals[2]>min(vals[0],vals[1],vals[3]):
            raise ValueError('invalid OHLCV')
        if t in data and data[t]!=vals:
            raise ValueError('conflicting bars')
        data[t]=vals
    if not data:
        return pd.DataFrame(columns=['open','high','low','close','volume'],index=pd.DatetimeIndex([],tz='UTC'))
    keys=sorted(data)
    return pd.DataFrame([data[k] for k in keys],columns=['open','high','low','close','volume'],index=pd.to_datetime([k+step for k in keys],unit='ms',utc=True))

def evaluate(m15,h1,sym,t):
    if sym not in COST_CAPS or len(h1)<203 or len(m15)<35:
        return dict(reason='WAIT_WARMUP',bars_h1=len(h1),bars_m15=len(m15)),None
    if m15.index[-1]!=t or h1.index[-1]!=t.floor('h'):
        return dict(reason='STALE_MTF'),None
    if missing_bars(h1.index[-203:],60,sym)<0 or missing_bars(m15.index[-35:],15,sym)<0:
        return dict(reason='WAIT_GAP'),None
    ctx=context(h1,sym)
    s,counts=signals(m15,sym,ctx,COST_CAPS[sym])
    raw=ctx.iloc[-1]
    diag=dict(reason='WAIT_SETUP',regime=str(raw['mode']),adx=round(float(raw['h_adx']),2),bias=int(raw['bias']),cost_cap=COST_CAPS[sym],bars_h1=len(h1),bars_m15=len(m15))
    diag.update(zone_low=float(raw["zlo"]) if np.isfinite(raw["zlo"]) else None,zone_high=float(raw["zhi"]) if np.isfinite(raw["zhi"]) else None)
    if t in s:
        candidate=dict(s[t]);candidate.pop('zoneid',None)
        candidate={k:(v.item() if isinstance(v,np.generic) else v) for k,v in candidate.items()}
        diag.update(reason='CANDIDATE',side='LONG' if candidate['side']==1 else 'SHORT')
        return diag,candidate
    return diag,None


# Standalone price-plan helper (original observer implementation).
from types import SimpleNamespace
RISK=1.50


NOTIONAL_CAP=400.


logic=SimpleNamespace(FEE=FEE,SLIP=SLIP,TARGET_R=TARGET_R,COST_CAPS=COST_CAPS)
def plan(sym,c,entry):
    side=int(c['side']);dist=side*(entry-c['sl']);ref=side*(c['signal']-c['sl'])
    if side not in (-1,1) or not all(math.isfinite(x) and x>0 for x in (entry,dist,ref,c['atr'])):
        return None,'ENTRY_GEOMETRY'
    if dist>5*c['atr'] or side*(entry-c['signal'])>.25*c['atr']:
        return None,'ENTRY_GEOMETRY'
    cost=(2*logic.FEE+2*logic.SLIP)*entry/dist
    if max(cost,(2*logic.FEE+2*logic.SLIP)*c['signal']/ref)>logic.COST_CAPS[sym]:
        return None,'COST'
    if c['mode']=='RANGE' and min(side*(c['room']-entry)/dist,side*(c['room']-c['signal'])/ref)<logic.TARGET_R:
        return None,'ROOM'
    qty=min(NOTIONAL_CAP/entry,RISK/(dist+(2*logic.FEE+2*logic.SLIP)*entry))
    return dict(side=side,entry=entry,sl=c['sl'],tp=entry+side*logic.TARGET_R*dist,qty=qty,risk_cash=qty*dist,mode=c['mode'],costR=cost),'PASS'

