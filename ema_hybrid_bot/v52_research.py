"""Offline V5.2 research. UTC bar OPEN timestamps in, CLOSED decisions out.
No exchange client, orders, credentials, or production state.
"""
import numpy as np
import pandas as pd
from hybrid_regime_v1_1 import feats

NAMES=('EMA','TH','REGIME','FIB','SMC')
FIELDS=['open','high','low','close','volume']

def validate(x):
    if (x.index.tz is None or not x.index.is_unique or not x.index.is_monotonic_increasing
        or not (x.index==x.index.floor('5min')).all() or not np.isfinite(x[FIELDS]).all().all()
        or (x.low<=0).any() or (x.volume<0).any() or
        (x.high<x[['open','close','low']].max(axis=1)).any() or
        (x.low>x[['open','close']].min(axis=1)).any()):
        raise ValueError('invalid M5 bars')

def bars(x,n):
    g=x.resample(f'{n}min',label='right',closed='left')
    y=g.agg(dict(open='first',high='max',low='min',close='last',volume='sum'))
    return feats(y[g.size()==n//5])

def wma(c,n):
    return c.rolling(n).apply(lambda v:v@np.arange(1,n+1)/(n*(n+1)/2),raw=True)

def hma(c,n):
    return wma(2*wma(c,n//2)-wma(c,n),round(n**.5))

def rsi(c):
    delta=c.diff()
    return 50+50*delta.ewm(alpha=1/14,adjust=False).mean()/delta.abs().ewm(alpha=1/14,adjust=False).mean().replace(0,np.nan)

def structure(x,n):
    return x.high.shift().rolling(n).max(),x.low.shift().rolling(n).min()

def direction(up,down):
    return up.astype(int)-down.astype(int)

def align(v,index):
    return v.reindex(index,method='ffill')

def vote(bias,strong,trigger,weak):
    return bias*np.select([trigger,strong & ~weak,weak],[1.,.75,.25],default=.5)

def hunter(b,h):
    c=b.close
    hi,lo=structure(b,6)
    fast=c.ewm(span=20).mean()
    bias=align(np.sign(h.close.ewm(span=21).mean()-h.close.ewm(span=55).mean()),b.index)
    osc=rsi(c)
    up=(c>hi)&(b.low.rolling(5).min()<=fast+.35*b.atr)
    down=(c<lo)&(b.high.rolling(5).max()>=fast-.35*b.atr)
    div=((bias==1)&(c>hi)&(osc<osc.shift().rolling(6).max()-4))|((bias==-1)&(c<lo)&(osc>osc.shift().rolling(6).min()+4))
    strong=(bias*(c-fast)>0)&(b.adx>=20)&~div
    trigger=strong&(direction(up,down)==bias)&(b.rvol>=1)&((c-fast).abs()<2*b.atr)
    return vote(bias,strong,trigger,(b.adx<16)|div)

def features(x,symbol):
    validate(x)
    x=x.tz_convert('UTC')
    f,m,h,k=[bars(x,n) for n in (5,15,60,240)]
    idx=m.index
    c=m.close
    a=m.atr
    e8,e13,e20=[c.ewm(span=n,adjust=False).mean() for n in (8,13,20)]
    osc=rsi(c)
    hi,lo=structure(m,6)
    bos=direction(c>hi,c<lo)
    hfast=wma(h.close,10)
    bias=align(np.sign(hfast-wma(h.close,20)),idx)
    slope=align(hfast.diff(2),idx)
    strong=(bias*(e8-e13)>0)&(bias*(hma(c,16)-hma(c,32))>0)&(bias*slope>0)&(bias*(osc-osc.rolling(9).mean())>0)
    reclaim=direction((m.low<=e13)&(c>e8),(m.high>=e13)&(c<e8))
    ema=vote(bias,strong,strong&((bos==bias)|(reclaim==bias))&(m.adx.diff()>0)&(m.adx>=16)&((c-e13).abs()<=1.6*a),m.adx<16)
    th=hunter(bars(x,30),bars(x,120)) if symbol=='CL' else hunter(m,h)
    th=align(th,idx)
    if symbol=='CL':
        th=th.mask((idx.minute%30!=0)&(th.abs()==1),np.sign(th)*.75)
    # Regime: prioritize abnormal volatility over range and trend.
    width=4*c.rolling(20).std()/c.rolling(20).mean()
    pct=width.rolling(96).rank(pct=True)
    tr=pd.concat([m.high-m.low,(m.high-c.shift()).abs(),(m.low-c.shift()).abs()],axis=1).max(axis=1)
    chop=100*np.log10(tr.rolling(14).sum()/(m.high.rolling(14).max()-m.low.rolling(14).min()))/np.log10(14)
    shock=(tr>2.5*a.shift())&(m.rvol>1.8)
    regime=pd.Series(np.select([shock,pct<.15,(pct>.8)&(width.diff()>0),chop>58,
        (m.adx>=28)&(chop<48),m.adx>=20],['SHOCK','COMPRESSION','EXPANSION','RANGE','STRONG','TREND'],default='TRANSITION'),index=idx)
    trend=regime.isin(['STRONG','TREND'])
    rb=np.sign(e20-m.ema50).where(trend,0)
    rb=rb.mask(regime=='EXPANSION',bos)
    rb=rb.mask(regime=='RANGE',direction((m.low<lo)&(c>lo)&(osc<45),(m.high>hi)&(c<hi)&(osc>55)))
    rg=vote(rb,trend,((rb==reclaim)&trend)|(regime=='RANGE')|((regime=='EXPANSION')&(m.rvol>1.2)),m.adx<16)
    # Confirmed pivots are available only two bars after the extreme.
    def pivots(y):
        high=y.high.shift(2).where(y.high.shift(2)==y.high.rolling(5).max())
        low=y.low.shift(2).where(y.low.shift(2)==y.low.rolling(5).min())
        return high.ffill(limit=48),low.ffill(limit=48)
    top,bot=pivots(m)
    span=top-bot
    fb=align(np.sign(h.close.ewm(span=20).mean()-h.ema50),idx)
    near=pd.concat([(c-v).abs() for v in [e20,m.ema50,m.ema200]],axis=1).min(axis=1)<.65*a
    depth=(top-m.low).where(fb==1,m.high-bot)/span
    reject=(span>2*a)&depth.between(.5,.786)&near&(fb*(c-m.open)>0)&(fb*(c-(m.high+m.low)/2)>0)
    micro=direction(c>m.microhi,c<m.microlo)
    fib=vote(fb,near&(m.adx>=20),reject.astype(float).shift().rolling(3).max().eq(1)&(micro==fb)&(m.adx>=16),m.adx<16)
    # M5 sweep, displacement through structure, then fresh imbalance/OB retest.
    u,l=structure(f,12)
    sweep=direction((f.low<l)&(f.close>l),(f.high>u)&(f.close<u))
    shift=direction(f.close>f.microhi,f.close<f.microlo)
    impulse=(f.close-f.open).abs()>.8*f.atr.shift()
    mss=shift.where(impulse&(shift==sweep.replace(0,np.nan).ffill(limit=5).shift()),0)
    zone=pd.Series(np.where(mss>0,np.where(f.low>f.high.shift(2),f.low,f.high.shift()),
                      np.where(f.high<f.low.shift(2),f.high,f.low.shift())),index=f.index)
    zone=zone.where(mss!=0).shift().ffill(limit=4)
    side=mss.replace(0,np.nan).shift().ffill(limit=4)
    retest=side.where((f.low<=zone)&(f.high>=zone)&(side*(f.close-zone)>0),0)
    sm=align(retest,idx)
    macro=align(np.sign(k.close-k.close.ewm(span=20).mean()),idx)
    smc=(np.sign(c-e20)*.5).where(sm==0,sm.where(sm==macro,sm*.75))
    out=pd.DataFrame(dict(EMA=ema,TH=th,REGIME=rg,FIB=fib,SMC=smc,regime=regime,atr=a,
                          low_stop=m.low.rolling(4).min()-.2*a,high_stop=m.high.rolling(4).max()+.2*a),index=idx)
    # Separate position ballots. Zero means weak / inconclusive.
    fast=f.close.ewm(span=8).mean()
    slow=f.close.ewm(span=21).mean()
    mom=rsi(f.close)
    trend5=direction((fast>slow)&(mom>55),(fast<slow)&(mom<45))
    high5,low5=pivots(f)
    health=pd.DataFrame(dict(EMA=trend5,TH=shift.where(impulse,0),
        REGIME=align(rb,f.index).where(trend5==align(rb,f.index),0),
        FIB=direction(f.close>high5,f.close<low5),SMC=mss),index=f.index)
    valid=(f.index.to_series().diff().eq(pd.Timedelta(minutes=5)).rolling(12).sum()==12)
    health.loc[~valid]=0
    ready=(m.ema200.notna()&align(h.ema50,idx).notna()&align(valid,idx)&(a>0)&
           (idx.to_series().diff().eq(pd.Timedelta(minutes=15)).rolling(8).sum()==8))
    return out.loc[ready].dropna(),health.fillna(0)

def council(row,only=None):
    if row.regime=='SHOCK':return 0
    if only:return int(np.sign(row[only])) if abs(row[only])==1 else 0
    for d in (1,-1):
        scores=[d*row[n] for n in NAMES if d*row[n]>0]
        if len(scores)>=3 and 1 in scores and sum(scores)>=2.25:return d
    return 0

def protection(peak,current,confirmed,cost):
    if not confirmed or current<.7:return -1.
    if peak>=1 and current>cost:return cost
    return -.35 if peak>=.85 else -1.

def health_vote(votes,d):
    return sum(d*x==-1 for x in votes)>=3
