"""Adaptive Simple Pullback — offline candidate/plan adapter (no order execution).
BTC research profile frozen before the Oct–Dec test. Other configured assets are PAPER research.
Use fully closed exchange OHLCV and the existing bot's account/position guards.
"""
from __future__ import annotations
import math
import numpy as np
import pandas as pd

BTC_PROFILE = dict(name="SIMPLE_PULLBACK_BTC",gate_adx=0.,rvol=1.1,sl_atr_1h=.9,tp_r=1.8,flip_exit=True)
XAU_RESEARCH_PROFILE = dict(name="SIMPLE_PULLBACK_XAU_RESEARCH",gate_adx=18.,rvol=0.,sl_atr_1h=1.4,tp_r=1.8,flip_exit=False)
FEE=.0006;SLIP=.0001
def profile_for(symbol):
    asset=symbol.split('/')[0].replace('USDT','').upper()
    if asset=='XAU':return XAU_RESEARCH_PROFILE
    if asset=='BTC':return BTC_PROFILE
    return dict(BTC_PROFILE,name='SIMPLE_PULLBACK_'+asset+'_RESEARCH')


def frame(rows,minutes,now):
    parsed=[]
    for r in rows:
        if hasattr(r,'timestamp'):
            q=[r.timestamp,r.open,r.high,r.low,r.close,r.volume]
        elif isinstance(r,dict):
            q=[r['timestamp'],r['open'],r['high'],r['low'],r['close'],r['volume']]
        else:q=r[:6]
        t,o,h,l,c,v=map(float,q)
        if t>1e10:t/=1000
        if not all(math.isfinite(q) for q in (t,o,h,l,c,v)) or min(o,h,l,c)<=0 or h<max(o,c) or l>min(o,c) or v<0:
            raise ValueError('invalid candle geometry')
        if t+minutes*60<=now:parsed.append((int(t),o,h,l,c,v))
    df=pd.DataFrame(parsed,columns=['time','open','high','low','close','volume'])
    if len(df)==0:return df.set_index('time')
    if df.time.duplicated().any() or not df.time.is_monotonic_increasing:raise ValueError('duplicate/nonmonotonic candles')
    return df.set_index('time')

def ema(s,n):return s.ewm(span=n,adjust=False,min_periods=n).mean()
def rma(s,n):
    a=s.to_numpy(float);out=np.full(len(a),np.nan);ix=np.flatnonzero(np.isfinite(a))
    if len(ix)>=n:
        k=ix[n-1];out[k]=a[ix[:n]].mean()
        for j in range(k+1,len(a)):out[j]=(out[j-1]*(n-1)+a[j])/n if np.isfinite(a[j]) else out[j-1]
    return pd.Series(out,index=s.index)
def true_range(d):
    prev=d.close.shift(1);return pd.concat([d.high-d.low,(d.high-prev).abs(),(d.low-prev).abs()],axis=1).max(axis=1)
def atr(d,n=14):return rma(true_range(d),n)
def adx(d,n=14):
    up=d.high.diff();dn=-d.low.diff();p=100*rma(up.where((up>dn)&(up>0),0.),n)/atr(d,n);m=100*rma(dn.where((dn>up)&(dn>0),0.),n)/atr(d,n)
    return rma(100*(p-m).abs()/(p+m).replace(0,np.nan),n)

def diagnose(symbol,bars5,bars15,bars1h,bars4h,now,*,paper_xau_research=True):
    """Return a diagnostic or candidate. Never places orders.
    now is UTC epoch seconds. Supply >=250 closed bars per HTF when available.
    Process each bar_id once. XAU disabled for entry unless explicitly simulating it.
    """
    asset=symbol.split('/')[0].replace('USDT','')
    p=profile_for(symbol)
    try:d5=frame(bars5,5,now);d=frame(bars15,15,now);h=frame(bars1h,60,now);m=frame(bars4h,240,now)
    except (ValueError,KeyError,TypeError):return dict(status='WAIT',reason='INVALID_DATA')
    if min(len(d5),len(d),len(h),len(m))<200:return dict(status='WAIT',reason='WARMUP')
    bar_close=int(d.index[-1])+900
    if not 0<=now-bar_close<=60:return dict(status='WAIT',reason='WAIT_FRESH_CLOSED_15M',bar_id=bar_close)
    # Never look at HTF candles closing after reference entry close.
    h=h[h.index+3600<=bar_close];m=m[m.index+14400<=bar_close];d5=d5[d5.index+300<=bar_close]
    if min(len(h),len(m),len(d5))<200:return dict(status='WAIT',reason='WARMUP')
    if not (0<=bar_close-(int(h.index[-1])+3600)<3600 and 0<=bar_close-(int(m.index[-1])+14400)<14400 and int(d5.index[-1])+300==bar_close):return dict(status='WAIT',reason='STALE_MTF',bar_id=bar_close)
    e20,e50=ema(m.close,20).iloc[-1],ema(m.close,50).iloc[-1];mc=float(m.close.iloc[-1])
    bias=1 if e20>e50 and mc>e20 else -1 if e20<e50 and mc<e20 else 0
    v=d.iloc[-1];prior=d.iloc[-2];a=atr(d);a15=float(a.iloc[-1]);a1=float(atr(h).iloc[-1]);adx1=float(adx(h).iloc[-1])
    e9=ema(d.close,9);e21=ema(d.close,21);e8=ema(d.close,8);e13=ema(d.close,13)
    vr=float(v.volume/d.volume.iloc[-21:-1].mean()) if d.volume.iloc[-21:-1].mean()>0 else 0.
    shock=float(true_range(d5).iloc[-1]/atr(d5).iloc[-1]) if atr(d5).iloc[-1]>0 else float('inf')
    flip=1 if e8.iloc[-1]>e13.iloc[-1] and e8.iloc[-2]<=e13.iloc[-2] else -1 if e8.iloc[-1]<e13.iloc[-1] and e8.iloc[-2]>=e13.iloc[-2] else 0
    diag=dict(status='WAIT',symbol=symbol,profile=p['name'],bar_id=bar_close,reference=float(v.close),bias_4h=bias,adx_1h=adx1,atr_1h=a1,atr_15m=a15,rvol=vr,shock=shock,ema8_13_flip=flip,ema9=float(e9.iloc[-1]),ema21=float(e21.iloc[-1]),body_atr=abs(float(v.close-v.open))/a15 if a15>0 else 0)
    def wait(r):return dict(diag,reason=r)
    if not all(math.isfinite(z) for z in (a15,a1,adx1,vr,shock)) or min(a15,a1)<=0:return wait('WARMUP')
    if bias==0:return wait('4H_NEUTRAL')
    if adx1<p['gate_adx']:return wait('1H_ADX')
    if shock>3.5:return wait('M5_VOLATILITY_SHOCK')
    if bias*(e9.iloc[-1]-e21.iloc[-1])<=0:return wait('15M_EMA_ALIGNMENT')
    touch=bool((d.low.iloc[-4:]<=e21.iloc[-4:]+.1*a.iloc[-4:]).any()) if bias==1 else bool((d.high.iloc[-4:]>=e21.iloc[-4:]-.1*a.iloc[-4:]).any())
    if not touch:return wait('WAIT_PULLBACK_EMA21')
    if not (v.close>prior.high if bias==1 else v.close<prior.low):return wait('WAIT_BREAK_PREVIOUS_CANDLE')
    if bias*float(v.close-v.open)<.2*a15:return wait('WAIT_DISPLACEMENT')
    if bias*float(v.close-e21.iloc[-1])>1.25*a15:return wait('NO_CHASE')
    if vr<p['rvol']:return wait('RVOL')
    if asset=='XAU':
        dt=pd.Timestamp(bar_close,unit='s',tz='UTC')
        ny=dt.tz_convert('America/New_York')
        if not (7<=dt.hour<20 and (ny.weekday()<4 or ny.weekday()==4 and ny.hour<17 or ny.weekday()==6 and ny.hour>=17)):return wait('XAU_RESEARCH_SESSION')
        if not paper_xau_research:return dict(diag,status='WATCH',reason='XAU_NOT_QUALIFIED',side='LONG' if bias==1 else 'SHORT')
    return dict(diag,status='CANDIDATE',reason='PULLBACK_BOS',side='LONG' if bias==1 else 'SHORT')

def build_plan(diag,price,equity,cash,margin=20.,leverage=20.,fee=FEE,slip=SLIP,*,paper=True,min_net_rr=1.10):
    """Pure economic plan, only paper research; no execution or API keys."""
    if not paper:return None,'PAPER_ONLY'
    if diag.get('status')!='CANDIDATE':return None,'WAIT_CANDIDATE'
    p=profile_for(diag['symbol'])
    sg=1 if diag['side']=='LONG' else -1
    if not all(math.isfinite(float(z)) for z in (price,equity,cash,margin,leverage)) or min(price,equity,cash,margin,leverage)<=0:return None,'INVALID_RISK'
    if sg*(price-diag['reference'])>.5*diag['atr_1h']:return None,'OPEN_CHASE'
    risk=max(p['sl_atr_1h']*diag['atr_1h'],price*.0025)
    if risk>price*.03:return None,'SL_WIDE'
    sl=price-sg*risk;tp=price+sg*p['tp_r']*risk
    e=price*(1+sg*slip);s=sl*(1-sg*slip);target=tp*(1-sg*slip)
    netrisk=sg*(e-s)+fee*(e+s);reward=sg*(target-e)-fee*(e+target)
    if netrisk<=0 or reward/netrisk<min_net_rr:return None,'NET_RR'
    qty=min(min(5.,.005*min(equity,cash))/netrisk,min(20.,margin,.95*min(equity,cash))*min(leverage,20.)/price)
    if qty<=0:return None,'SIZE'
    return dict(side=diag['side'],entry=price,sl=sl,tp=tp,size=qty,net_rr=reward/netrisk,estimated_max_risk=qty*netrisk,profile=p['name'],bar_id=diag['bar_id'],cooldown_seconds=1800),'PASS'

def manage(position,price,now,diag):
    """Exit check for paper research; existing risk manager owns hard SL/TP.
    position requires entry, initial_sl, side, opened_at, mfe_price.
    """
    sg=1 if position['side']=='LONG' else -1;hold=now-position['opened_at'];risk=abs(position['entry']-position['initial_sl'])
    if hold>=48*3600 or (hold>=12*3600 and sg*(position['mfe_price']-position['entry'])<.5*risk):return 'TIME_EXIT'
    if position.get('profile')!=XAU_RESEARCH_PROFILE['name'] and hold>=3600:
        if diag.get('bias_4h')==-sg or (diag.get('ema8_13_flip')==-sg and sg*(price-position['entry'])>0):return 'CONTEXT_FLIP_EXIT'
    return 'HOLD'
