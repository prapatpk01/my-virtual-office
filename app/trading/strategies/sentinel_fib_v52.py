"""Sentinel V5.2 EMA/Fibonacci M15 entry. Pure causal strategy from B2 research.
All inputs are complete candles, timestamps at candle open in milliseconds.
"""
import math
import numpy as np
import pandas as pd
from . import sentinel_momentum_runner_v5 as v5
from .sentinel_quant_strategy import TF,net_rr
from .. import sentinel_v51_config as cfg

def frame(bars,tf):
    return pd.DataFrame([(b.open,b.high,b.low,b.close,b.volume) for b in bars],
        columns=('open','high','low','close','volume'),
        index=pd.to_datetime([b.timestamp+tf for b in bars],unit='ms',utc=True))

def atr_features(d):
    p=d.close.shift();tr=pd.concat([d.high-d.low,(d.high-p).abs(),(d.low-p).abs()],axis=1).max(axis=1)
    a=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    d['atr']=a;d['shock']=tr/a.shift()
    for n in (10,20,50,200):d[f'e{n}']=d.close.ewm(span=n,adjust=False,min_periods=n).mean()
    return d

def confirmed_fib(d,wing=3):
    # A centered pivot is only available exactly wing completed bars later.
    h,l=d.high,d.low;n=2*wing+1
    ph=h.where(h.eq(h.rolling(n,center=True).max())).shift(wing)
    pl=l.where(l.eq(l.rolling(n,center=True).min())).shift(wing)
    out=np.full((len(d),4),np.nan);last_h=last_l=None;last_hi=last_li=-1;long=short=None
    for i,(vh,vl) in enumerate(zip(ph,pl)):
        if np.isfinite(vh):
            if last_l is not None and last_li<i-wing and vh>last_l:long=(vh-.786*(vh-last_l),vh-.618*(vh-last_l))
            last_h=vh;last_hi=i-wing
        if np.isfinite(vl):
            if last_h is not None and last_hi<i-wing and last_h>vl:short=(vl+.618*(last_h-vl),vl+.786*(last_h-vl))
            last_l=vl;last_li=i-wing
        if long:out[i,:2]=long
        if short:out[i,2:]=short
    return pd.DataFrame(out,index=d.index,columns=['fib_ll','fib_lh','fib_sl','fib_sh'])

def entry_at_open(c,price):
    try:
        if c.get('module')!=cfg.FIB_MODULE or c['side'] not in ('long','short'):return None,'INVALID_MODULE'
        sg=int(c['sign']);a=float(c['atr']);ha=float(c['hatr']);e=float(price);signal=float(c['signal_close']);struct=float(c['structural_stop'])
        if sg!=(1 if c['side']=='long' else -1) or not all(math.isfinite(x) and x>0 for x in (a,ha,e,signal,struct)):return None,'INVALID_RISK'
        if abs(e-signal)>.5*a:return None,'ENTRY_GAP'
        risk=max(1.5*a,.75*ha,sg*(e-struct))
        if sg*(e-struct)<=0 or not 0<risk<=v5.RISK_LIMIT*e:return None,'SL_DISTANCE'
        sl=e-sg*risk;tp1=e+sg*1.5*risk;tp2=e+sg*2.5*risk
        rr=net_rr(e,sl,tp2,c['side'],tp1,trim=.5);cost=.0014*e/risk
        if rr<v5.MIN_NET_RR:return None,'NET_RR'
        if cost>cfg.FIB_COST_MAX:return None,'COST_R'
        return dict(c,entry=e,sl=sl,tp1=tp1,tp2=tp2,risk=risk,net_rr_reference=rr,cost_r=cost),'PASS'
    except (KeyError,TypeError,ValueError,OverflowError):return None,'INVALID_PLAN'

def evaluate(m15,h1):
    if len(m15)<202 or len(h1)<201:return dict(reason='WARMUP',regime='WAIT_DATA',bars15=len(m15),bars1h=len(h1)),None
    now=m15[-1].timestamp+TF
    if not 0<=now-(h1[-1].timestamp+v5.HOUR)<v5.HOUR:return dict(reason='STALE_H1',regime='WAIT_DATA'),None
    if not v5.contiguous(m15,TF,202) or not v5.contiguous(h1,v5.HOUR,201):return dict(reason='DATA_GAP',regime='WAIT_DATA'),None
    d=atr_features(frame(m15,TF));hc=atr_features(frame(h1,v5.HOUR))
    H=hc[['atr','shock','e20','e50','e200','close']].reindex(d.index,method='ffill').add_prefix('h_')
    d=d.join(H).join(confirmed_fib(d));c=d.close;a=d.atr
    bias=np.select([(d.h_e20>d.h_e50)&(d.h_close>d.h_e20),(d.h_e20<d.h_e50)&(d.h_close<d.h_e20)],[1,-1],default=0)
    touch=(d.low<=d.e200+.5*a)&(d.high>=d.e200-.5*a)
    fib_l=(d.low<=d.fib_lh)&(d.high>=d.fib_ll)&touch
    fib_s=(d.high>=d.fib_sl)&(d.low<=d.fib_sh)&touch
    recent_l=fib_l.tail(5).any();recent_s=fib_s.tail(5).any()
    up=(c>d.open)&(c>c.shift())&(c>d.e10)&(c.shift()<=d.e10.shift())
    dn=(c<d.open)&(c<c.shift())&(c<d.e10)&(c.shift()>=d.e10.shift())
    r=d.iloc[-1];sg=int(bias[-1]);long=sg==1 and r.e50>=r.e200 and recent_l and bool(up.iloc[-1]) and r.close>r.e200
    short=sg==-1 and r.e50<=r.e200 and recent_s and bool(dn.iloc[-1]) and r.close<r.e200
    def finite(x):return float(x) if math.isfinite(float(x)) else None
    diag=dict(reason='WAIT_SETUP',regime='LONG' if sg==1 else 'SHORT' if sg==-1 else 'NEUTRAL',ts=now,
              ema10=finite(r.e10),ema50=finite(r.e50),ema200=finite(r.e200),atr=finite(r.atr),hatr=finite(r.h_atr),
              shock=finite(r.shock),hshock=finite(r.h_shock),fib_low=finite(r.fib_ll if sg==1 else r.fib_sl),
              fib_high=finite(r.fib_lh if sg==1 else r.fib_sh),retest=bool(recent_l if sg==1 else recent_s),reclaim=bool(up.iloc[-1] if sg==1 else dn.iloc[-1]),bars15=len(m15),bars1h=len(h1))
    valid=(r.volume>0 and r.atr>0 and r.h_atr>0 and r.shock<=3.5 and r.h_shock<=3.5 and np.isfinite(r.e200) and np.isfinite(r.h_e200))
    if not valid:diag['reason']='VOLATILITY_OR_DATA';return diag,None
    if sg==0:diag['reason']='H1_NEUTRAL';return diag,None
    if not (long or short):
        diag['reason']='WAIT_FIB_EMA200_RETEST' if not diag['retest'] else 'WAIT_EMA10_RECLAIM' if not diag['reclaim'] else 'WAIT_ALIGNMENT'
        return diag,None
    side='long' if long else 'short';sg=1 if long else -1
    struct=float(d.low.tail(3).min() if long else d.high.tail(3).max())-sg*.15*float(r.atr)
    candidate=dict(module=cfg.FIB_MODULE,side=side,sign=sg,atr=float(r.atr),hatr=float(r.h_atr),structural_stop=struct,signal_close=float(r.close),level=float(r.close),ts=now)
    p,why=entry_at_open(candidate,r.close)
    diag.update(side=side,reason='CANDIDATE' if p else why)
    if p:diag.update(entry=p['entry'],sl=p['sl'],tp1=p['tp1'],net_rr_reference=p['net_rr_reference'],cost_r=p['cost_r'])
    return diag,candidate if p else None
