# Export from prapatpk01/my-virtual-office, commit 16b11752749883d277338bc0c26466727640a2ad
# Source: app/trading/strategies/sentinel_fib_v52.py
# Source: app/trading/strategies/sentinel_quant_strategy.py
# Source: app/trading/strategies/sentinel_momentum_runner_v5.py
# Source: app/trading/sentinel_v51_config.py
# Entry logic: evaluate(m15,h1), entry_at_open(candidate,price).
# Bar timestamps: candle OPEN, milliseconds; pass only closed bars.
# Exit research helpers: Chandelier 22/3 after TP1 50% at 1.5R, BE+0.15R.
# TP2 2.5R is a reference for cost gate, not a fixed runner TP in Sentinel V5.3.
"""Sentinel V5.2 EMA/Fibonacci M15 entry. Pure causal strategy from B2 research.
All inputs are complete candles, timestamps at candle open in milliseconds.
"""
import math
import numpy as np
import pandas as pd

# Inlined original pure helper functions and constants, for standalone use.
from dataclasses import dataclass
from types import SimpleNamespace
import os

PAPER_TAKER_FEE = float(os.environ.get("PAPER_TAKER_FEE", "0.0005"))
TF = 900_000


FEE = max(.0006, PAPER_TAKER_FEE)


EXPANSION_TRIM = .50


EXEC_RESERVE = .0006  # spread/slippage/funding allowance; not an actual funding rate


@dataclass
class Bar:
    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float


def arr(bars, name):
    return np.array([getattr(x,name) for x in bars],dtype=float)


def true_ranges(bars):
    h,l,c=arr(bars,"high"),arr(bars,"low"),arr(bars,"close")
    return np.maximum(h[1:]-l[1:],np.maximum(abs(h[1:]-c[:-1]),abs(l[1:]-c[:-1])))


def net_rr(entry, sl, tp, side, tp1=None, fee=FEE, trim=EXPANSION_TRIM):
    sign=1 if side=="long" else -1
    loss=sign*(entry-sl)
    gain=sign*(tp-entry)
    if min(entry,sl,tp,loss,gain)<=0:
        return -1.
    if tp1 is not None:
        first=sign*(tp1-entry)
        if not 0<first<gain or not 0<trim<1: return -1.
        gain=trim*first+(1-trim)*gain
        exit_price=trim*tp1+(1-trim)*tp
    else:
        exit_price=tp
    return (gain-fee*(entry+exit_price)-EXEC_RESERVE*entry)/(loss+fee*(entry+sl)+EXEC_RESERVE*entry)

HOUR=4*TF


ATR_PERIOD=14


RISK_LIMIT=.025


MIN_NET_RR=1.15


TP1_R=1.5


TP1_TRIM=.5


LOCK_R=.15


FIXED_TP2_R=2.5


@dataclass(frozen=True)
class ExitProfile:
    name:str
    mode:str


PROFILES=(ExitProfile('fixed_tp2','fixed'),ExitProfile('chandelier_runner','chandelier'),ExitProfile('donchian_runner','donchian'))


def contiguous(b,tf,n):
    return len(b)>=n and all(y.timestamp-x.timestamp==tf for x,y in zip(b[-n:-1],b[-n+1:]))


def trail_levels(hour):
    """Only completed H1 candles. Chandelier 22/3 ATR, Donchian 10-bar stop."""
    if len(hour)<23 or not contiguous(hour,HOUR,23):return None
    a=float(np.mean(true_ranges(hour)[-ATR_PERIOD:]))
    if not math.isfinite(a) or a<=0:return None
    return {'chandelier':{'long':max(x.high for x in hour[-22:])-3*a,
                           'short':min(x.low for x in hour[-22:])+3*a},
            'donchian':{'long':min(x.low for x in hour[-10:]),
                        'short':max(x.high for x in hour[-10:])}}


def ratchet(position,levels,profile):
    """Never loosen existing stop; runner lock not active until TP1 has filled."""
    stop=position['stop']
    if profile.mode=='fixed' or not position['trimmed'] or not levels:return stop
    target=levels[profile.mode][position['side']]
    return max(stop,target) if position['sign']==1 else min(stop,target)


def exit_events(position,bar,profile,ts,entry_bar=False):
    """Conservative 15M OHLC event order, no retroactive gap at new TP1 lock."""
    s=position['sign'];stop=position['stop'];e=position['entry'];risk=position['risk']
    adv=bar.low if s==1 else bar.high;fav=bar.high if s==1 else bar.low
    if not entry_bar and s*(bar.open-stop)<=0:return [('GAP_SL',bar.open,1.)]
    # No-follow-through after 48 closed H1; time exit is at observed open.
    if not entry_bar and not position['trimmed'] and ts-position['ts']>=48*HOUR and s*(bar.open-e)<.5*risk:return [('TIME',bar.open,1.)]
    if s*(adv-stop)<=0:return [('SL',stop,1.)]
    if not position['trimmed'] and s*(fav-position['tp1'])>=0:
        lock=e+s*LOCK_R*risk
        if s*(adv-lock)<=0:return [('TP1',position['tp1'],TP1_TRIM),('LOCK',lock,1.)]
        if profile.mode=='fixed' and s*(fav-position['tp2'])>=0:return [('TP1',position['tp1'],TP1_TRIM),('TP2',position['tp2'],1.)]
        return [('TP1',position['tp1'],TP1_TRIM)]
    if position['trimmed'] and profile.mode=='fixed' and s*(fav-position['tp2'])>=0:return [('TP2',position['tp2'],1.)]
    return []

FIB_MODULE="EMA_FIB_PULLBACK"


FIB_COST_MAX=.20


v5 = SimpleNamespace(HOUR=HOUR, RISK_LIMIT=RISK_LIMIT, MIN_NET_RR=MIN_NET_RR, contiguous=contiguous)
cfg = SimpleNamespace(FIB_MODULE=FIB_MODULE, FIB_COST_MAX=FIB_COST_MAX)
SENTINEL_EXIT_PROFILE = PROFILES[1]  # Chandelier runner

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

def entry_at_open(c,price,*,shared=False):
    try:
        if c.get('module')!=cfg.FIB_MODULE or c['side'] not in ('long','short'):return None,'INVALID_MODULE'
        sg=int(c['sign']);a=float(c['atr']);ha=float(c['hatr']);e=float(price);signal=float(c['signal_close']);struct=float(c['structural_stop'])
        if sg!=(1 if c['side']=='long' else -1) or not all(math.isfinite(x) and x>0 for x in (a,ha,e,signal,struct)):return None,'INVALID_RISK'
        if abs(e-signal)>.5*a:return None,'ENTRY_GAP'
        risk=max(1.5*a,.75*ha,sg*(e-struct))
        if sg*(e-struct)<=0 or not 0<risk<=v5.RISK_LIMIT*e:return None,'SL_DISTANCE'
        sl=e-sg*risk
        if shared:
            # Quote and actual rounded split are checked by the host.
            return dict(c,entry=e,sl=sl,risk=risk),'PASS'
        tp1=e+sg*1.5*risk;tp2=e+sg*2.5*risk
        rr=net_rr(e,sl,tp2,c['side'],tp1,trim=.5);cost=.0014*e/risk
        if rr<v5.MIN_NET_RR:return None,'NET_RR'
        if cost>cfg.FIB_COST_MAX:return None,'COST_R'
        return dict(c,entry=e,sl=sl,tp1=tp1,tp2=tp2,risk=risk,net_rr_reference=rr,cost_r=cost),'PASS'
    except (KeyError,TypeError,ValueError,OverflowError):return None,'INVALID_PLAN'

def evaluate(m15,h1,*,symbol=None,shared=False):
    if len(m15)<202 or len(h1)<201:return dict(reason='WARMUP',regime='WAIT_DATA',bars15=len(m15),bars1h=len(h1)),None
    now=m15[-1].timestamp+TF
    if not 0<=now-(h1[-1].timestamp+v5.HOUR)<v5.HOUR:return dict(reason='STALE_H1',regime='WAIT_DATA'),None
    if not v5.contiguous(m15,TF,202) or not v5.contiguous(h1,v5.HOUR,201):
        from hybrid_regime_v1_1 import missing_bars
        for bars,step,n in ((m15,TF,202),(h1,v5.HOUR,201)):
            idx=pd.to_datetime([b.timestamp+step for b in bars[-n:]],unit='ms',utc=True)
            if missing_bars(idx,step//60000,symbol)<0:
                return dict(reason='DATA_GAP',regime='WAIT_DATA'),None
    d=atr_features(frame(m15,TF));hc=atr_features(frame(h1,v5.HOUR))
    H=hc[['atr','shock','e20','e50','e200','close']].reindex(d.index,method='ffill').add_prefix('h_')
    d=d.join(H).join(confirmed_fib(d));c=d.close;a=d.atr
    bias=np.select([(d.h_e20>d.h_e50)&(d.h_close>d.h_e20),(d.h_e20<d.h_e50)&(d.h_close<d.h_e20)],[1,-1],default=0)
    touch=(d.low<=d.e200+.75*a)&(d.high>=d.e200-.75*a)
    fib_l=(d.low<=d.fib_lh)&(d.high>=d.fib_ll)&touch
    fib_s=(d.high>=d.fib_sl)&(d.low<=d.fib_sh)&touch
    recent_l=fib_l.tail(8).any();recent_s=fib_s.tail(8).any()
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
    p,why=entry_at_open(candidate,r.close,shared=shared)
    diag.update(side=side,reason='CANDIDATE' if p else why)
    if p and not shared:diag.update(entry=p['entry'],sl=p['sl'],tp1=p['tp1'],net_rr_reference=p['net_rr_reference'],cost_r=p['cost_r'])
    return diag,candidate if p else None
