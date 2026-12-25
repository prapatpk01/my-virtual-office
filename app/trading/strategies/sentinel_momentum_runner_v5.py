"""Sentinel V5.0 Momentum Runner. Pure closed-bar research logic, no exchange calls.

One Donchian entry hypothesis, three fixed exit variants. Compare exits on the
same entry rules rather than stacking indicators or fitting a large grid.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .sentinel_quant_strategy import Bar,TF,true_ranges,FEE,EXEC_RESERVE,net_rr

VERSION='MOMENTUM5.0'
HOUR=4*TF
FOUR=4*HOUR
LOOKBACK=24
ATR_PERIOD=14
RISK_LIMIT=.025
TP1_R=1.5
TP1_TRIM=.5
LOCK_R=.15
FIXED_TP2_R=2.5
MIN_NET_RR=1.15
MODULE='DONCHIAN_MOMENTUM'

@dataclass(frozen=True)
class ExitProfile:
    name:str
    mode:str

PROFILES=(ExitProfile('fixed_tp2','fixed'),ExitProfile('chandelier_runner','chandelier'),ExitProfile('donchian_runner','donchian'))

def ema(values,n):
    if not values:return []
    prev=float(values[0]);out=[];a=2/(n+1)
    for v in values:
        prev+=a*(float(v)-prev);out.append(prev)
    return out

def prior_atr(b):
    return float(np.mean(true_ranges(b)[-ATR_PERIOD-1:-1]))

def contiguous(b,tf,n):
    return len(b)>=n and all(y.timestamp-x.timestamp==tf for x,y in zip(b[-n:-1],b[-n+1:]))

def evaluate(hour,four):
    """Return diagnostics + a single next-open candidate, on completed H1 only."""
    if len(hour)<LOOKBACK+2 or len(four)<30:return {'reason':'WARMUP'},None
    if not contiguous(hour,HOUR,LOOKBACK+2) or not contiguous(four,FOUR,8):return {'reason':'SESSION_GAP'},None
    now=hour[-1].timestamp+HOUR
    if not 0<=now-(four[-1].timestamp+FOUR)<FOUR:return {'reason':'STALE_4H'},None
    a=prior_atr(hour);a4=prior_atr(four)
    if not math.isfinite(a) or not math.isfinite(a4) or min(a,a4)<=0:return {'reason':'INVALID_ATR'},None
    z=hour[-1];history=hour[-LOOKBACK-1:-1];prev=hour[-2]
    hi=max(x.high for x in history);lo=min(x.low for x in history)
    e4=ema([float(x.close) for x in four[-100:]],20)
    slope=(e4[-1]-e4[-4])/a4
    ctx=1 if slope>=.15 and four[-1].close>=e4[-1] else -1 if slope<=-.15 and four[-1].close<=e4[-1] else 0
    # Diagnostics only; the actual break/context/risk rules below are unchanged.
    tr_h1=true_ranges(hour)[-1]/a
    tr_h4=true_ranges(four)[-1]/a4
    d=dict(reason='WAIT_BREAKOUT',h1_close=z.close,prev_h1_close=prev.close,channel_high=hi,channel_low=lo,
           atr=a,atr_pct=a/z.close,context='LONG' if ctx==1 else 'SHORT' if ctx==-1 else 'NEUTRAL',
           context_slope=slope,context_close=four[-1].close,context_ema20=e4[-1],
           long_gap_atr=(hi-z.close)/a,short_gap_atr=(z.close-lo)/a,
           shock_h1=tr_h1,shock_h4=tr_h4,trigger_state='NO_BREAK',ts=now)
    # Fresh close across previous 24h extremes; never use current candle in channel.
    if z.close>hi and prev.close<=hi:s=1;level=hi
    elif z.close<lo and prev.close>=lo:s=-1;level=lo
    else:return d,None
    side='long' if s==1 else 'short'
    d.update(side=side,level=level,trigger_state='FRESH_BREAK',extension_atr=s*(z.close-level)/a)
    if true_ranges(hour)[-1]>3.5*a or true_ranges(four)[-1]>3.5*a4:
        d['reason']='VOLATILITY_SHOCK';return d,None
    if ctx==-s:d['reason']='OPPOSITE_4H';return d,None
    if s*(z.close-level)>.75*a:d['reason']='WAIT_NO_CHASE';return d,None
    swing=min(x.low for x in hour[-3:]) if s==1 else max(x.high for x in hour[-3:])
    structural=swing-s*.15*a
    d.update(structural_stop=structural,
             sl_pct=100*max(1.5*a,s*(z.close-structural))/z.close)
    plan=dict(module=MODULE,side=side,sign=s,signal_close=z.close,level=level,atr=a,structural_stop=structural,ts=now)
    indicative,why=entry_at_open(plan,z.close)
    if not indicative:d['reason']=why;return d,None
    d.update(reason='CANDIDATE',entry=indicative['entry'],sl=indicative['sl'],tp1=indicative['tp1'],net_rr_reference=indicative['net_rr_reference'])
    return d,plan

def entry_at_open(candidate,open_price):
    """Revalidate using observed next 15M open, no use of high/low or close."""
    e=float(open_price);s=candidate['sign'];a=candidate['atr']
    if not math.isfinite(e) or e<=0:return None,'INVALID_OPEN'
    if s*(e-candidate['level'])<-.10*a or abs(e-candidate['signal_close'])>.50*a:return None,'ENTRY_GAP'
    struct=s*(e-candidate['structural_stop'])
    risk=max(1.5*a,struct)
    if struct<=0 or not 0<risk<=RISK_LIMIT*e:return None,'SL_DISTANCE'
    sl=e-s*risk;tp1=e+s*TP1_R*risk;tp2=e+s*FIXED_TP2_R*risk
    reference_rr=net_rr(e,sl,tp2,candidate['side'],tp1,trim=TP1_TRIM)
    if reference_rr<MIN_NET_RR:return None,'NET_RR'
    # The same 2.5R reference is a cost gate, not a price target for runner variants.
    return dict(candidate,entry=e,sl=sl,tp1=tp1,tp2=tp2,risk=risk,net_rr_reference=reference_rr),'PASS'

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
