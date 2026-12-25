"""Sentinel V4.1 Adaptive Swing: closed 4H context, closed 1H setup and 15M trigger.

Pure, deterministic research engine. Does not import or call an exchange, broker,
Telegram or router. All prices and deadlines refer to finalized bars.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .sentinel_quant_strategy import TF, true_ranges, net_rr
from .sentinel_structure_strategy import pivots, line_at, volume_profile, vwap
from .sentinel_adaptive_v4 import _ema, _mean_tr, _favorable

VERSION='ADAPTIVE4.1'
HOUR=4*TF
FOUR=4*HOUR
MODULES=('TREND_PULLBACK','VOLATILITY_BREAKOUT','LIQUIDITY_REVERSAL')

@dataclass(frozen=True)
class SwingProfile:
    name:str
    slope:float=.20
    rvol:float=1.20
    compression:float=.50
    fib_low:float=.30
    fib_high:float=.786
    trigger:str='balanced'
    target:float=2.5
    stop_floor:float=.7
    horizon:int=64
    modules:tuple=MODULES

# Fixed before reading the new holdout. No parameter search on Oct data.
PROFILES=(
    SwingProfile('balanced'),
    SwingProfile('flexible',.15,1.05,.65,.23,.82,'balanced',2.5,.65,64),
    SwingProfile('quality',.30,1.40,.35,.382,.70,'break',2.8,.80,72),
    SwingProfile('room_runner',.20,1.20,.50,.30,.786,'balanced',3.0,.7,96),
    SwingProfile('trend_only',modules=(MODULES[0],)),
    SwingProfile('breakout_only',modules=(MODULES[1],)),
    SwingProfile('reversal_only',modules=(MODULES[2],)),
    SwingProfile('trend_breakout',modules=MODULES[:2]),
)
DEFAULT=PROFILES[0]

def _contiguous(b,tf,n):
    return all(y.timestamp-x.timestamp==tf for x,y in zip(b[-n:-1],b[-n+1:]))

def _side(s):return 'long' if s==1 else 'short'
def _ext(x,s):return x.low if s==1 else x.high
def _fav(x,s):return x.high if s==1 else x.low

def context(h,four):
    """Compute once per completed H1; 4H already-closed at that timestamp."""
    if len(h)<80 or len(four)<50:return {'reason':'INSUFFICIENT_DATA'}
    ts=h[-1].timestamp+HOUR
    if not 0<=ts-(four[-1].timestamp+FOUR)<FOUR:return {'reason':'STALE_4H'}
    if not _contiguous(h,HOUR,20) or not _contiguous(four,FOUR,4):return {'reason':'SESSION_GAP_WARMUP'}
    a=_mean_tr(h);a4=_mean_tr(four)
    if not math.isfinite(a) or not math.isfinite(a4) or min(a,a4)<=0:return {'reason':'INVALID_ATR'}
    if true_ranges(h)[-1]>3.5*a or true_ranges(four)[-1]>3.5*a4:return {'reason':'VOLATILITY_SHOCK'}
    hc=np.array([z.close for z in h]);fc=np.array([z.close for z in four]);e4=_ema(fc,20);e1=_ema(hc,20)
    slope=(e4[-1]-e4[-4])/a4
    er=abs(fc[-1]-fc[-13])/max(float(np.sum(np.abs(np.diff(fc[-13:])))),1e-12)
    ph4,pl4=pivots(four[-40:]);struct=0
    if len(ph4)>1 and len(pl4)>1:
        if ph4[-1][1]>ph4[-2][1] and pl4[-1][1]>pl4[-2][1]:struct=1
        elif ph4[-1][1]<ph4[-2][1] and pl4[-1][1]<pl4[-2][1]:struct=-1
    # Relative Band width prior to breakout (current bar excluded).
    win=np.lib.stride_tricks.sliding_window_view(hc[-80:-1],20)
    bw=4*np.std(win,axis=1)/np.maximum(np.mean(win,axis=1),1e-12)
    compression=min(float(np.mean(bw<=v)) for v in bw[-5:])
    prev=h[:-1];x=h[-1];mid=float(np.mean(hc[-21:-1]));sd=float(np.std(hc[-21:-1]))
    fair=vwap(h[-25:-1]);vp=volume_profile(h[-49:-1],bins=24)
    f=dict(reason='OK',hour_open=x.timestamp,hour_close=x.close,atr=a,atr4=a4,slope=float(slope),er=float(er),
           h4_close=float(fc[-1]),ema4=float(e4[-1]),structure=struct,compression=compression,trend={},breakout={},reversal={})
    ph,pl=pivots(prev[-48:]);offset=len(prev)-min(48,len(prev));ph=[(i+offset,v) for i,v in ph];pl=[(i+offset,v) for i,v in pl]
    idx=len(h)-1
    for s in (1,-1):
        side=_side(s);starts,ends=(pl,ph) if s==1 else (ph,pl)
        end=ends[-1] if ends else None
        start=next((z for z in reversed(starts) if end and z[0]<end[0]),None)
        if start and end and 2<=idx-end[0]<=18:
            impulse=s*(end[1]-start[1]);pull=h[end[0]+1:];extreme=min(_ext(z,s) for z in pull) if s==1 else max(_ext(z,s) for z in pull)
            fib=s*(end[1]-extreme)/max(impulse,1e-12)
            tl=line_at(starts,idx,s)
            ob=next((z for z in reversed(h[max(0,start[0]-2):end[0]]) if s*(z.close-z.open)<0),None)
            obnear=_fav(ob,s) if ob else None;obfar=_ext(ob,s) if ob else None
            obtouch=ob is not None and -.25*a<=s*(extreme-obfar) and s*(extreme-obnear)<=.5*a
            mean_touch=abs(extreme-e1[-1])<=1.0*a or (fair is not None and abs(extreme-fair)<=.75*a)
            tl_touch=tl is not None and abs(extreme-tl)<=.75*a
            # Room bounded by observed impulse extension, not an invented minimum.
            objective=end[1]+s*.618*impulse
            f['trend'][side]=dict(side=side,fib=fib,impulse=impulse/a,ob=obtouch,mean=mean_touch,tl=tl_touch,
                stop=extreme,level=end[1],objective=objective,key=h[end[0]].timestamp)
        for age in (0,1,2):
            j=idx-age;z=h[j];hist=h[j-20:j];level=max(t.high for t in hist) if s==1 else min(t.low for t in hist)
            if s*(z.close-level)<=.04*a or s*(z.close-z.open)<.22*a or _favorable(z,s)<.55:continue
            vol=float(np.mean([t.volume for t in hist]));rv=z.volume/vol if vol>0 else 0
            trail=h[j+1:]
            if any(s*(t.close-level)<-.18*a for t in trail) or not 0<s*(x.close-level)<=1.8*a:continue
            # Compression is measured before the original break, not during retest.
            prior=hc[max(0,j-79):j]
            widths=np.lib.stride_tricks.sliding_window_view(prior,20)
            widths=4*np.std(widths,axis=1)/np.maximum(np.mean(widths,axis=1),1e-12)
            comp=min(float(np.mean(widths<=v)) for v in widths[-5:])
            height=max(t.high for t in hist)-min(t.low for t in hist)
            # Level/retest is invalidated if price returns materially into range.
            stop=level-s*.35*a
            f['breakout'][side]=dict(side=side,rv=rv,compression=comp,stop=stop,level=level,
                objective=level+s*height,key=z.timestamp,age=age)
            break
        for age in (0,1,2):
            j=idx-age;z=h[j];hist=h[j-20:j];edge=max(t.high for t in hist) if s==1 else min(t.low for t in hist)
            level=min(t.low for t in hist) if s==1 else max(t.high for t in hist)
            band=mid-s*2*sd;node=vp['val' if s==1 else 'vah'] if vp else None
            context_ok=s*(_ext(z,s)-band)<=.3*a or (node is not None and abs(_ext(z,s)-node)<=.65*a)
            if not context_ok or s*(_ext(z,s)-level)>=-.03*a or s*(z.close-level)<=0:continue
            trail=h[j+1:]
            if any(s*(_ext(t,s)-_ext(z,s))<-.1*a or s*(t.close-level)<-.05*a for t in trail):continue
            if not 0<s*(x.close-level)<=1.6*a:continue
            f['reversal'][side]=dict(side=side,stop=_ext(z,s),level=level,objective=edge,key=z.timestamp,age=age)
            break
    return f

def entry_features(m,f):
    if f.get('reason')!='OK':return f
    if len(m)<30 or not _contiguous(m,TF,20):return {'reason':'SESSION_GAP_WARMUP'}
    t=m[-1].timestamp+TF
    if not 0<=t-(f['hour_open']+HOUR)<HOUR:return {'reason':'STALE_1H'}
    a=_mean_tr(m)
    if not math.isfinite(a) or a<=0:return {'reason':'INVALID_ATR'}
    if true_ranges(m)[-1]>3.5*a:return {'reason':'VOLATILITY_SHOCK'}
    x=m[-1];previous=m[-2];e=_ema([z.close for z in m[-32:]],8)[-1]
    triggers={}
    for s in (1,-1):
        micro=s*(x.close-_fav(previous,s))>0
        momentum=s*(x.close-x.open)>=.10*a and _favorable(x,s)>=.60 and s*(x.close-e)>0
        follow=s*(x.close-previous.close)>=.10*a
        triggers[_side(s)]=dict(micro=micro,momentum=momentum,follow=follow)
    return dict(f,entry_bar=x,entry_atr=a,triggers=triggers)

def risk_plan(f,c,module,p):
    s=1 if c['side']=='long' else -1;x=f['entry_bar'];a=f['atr'];a15=f['entry_atr']
    entry=x.close+s*min(.0004*x.close,.08*a15)
    structural=s*(entry-c['stop'])+.15*a
    if structural<=0:return None,'STRUCTURE_INVALID'
    risk=max(structural,p.stop_floor*a,.75*a15)
    if risk>min(.025*entry,2.5*a):return None,'SL_DISTANCE'
    max_r=s*(c['objective']-entry)/risk
    target_r=min(p.target,max_r)
    if target_r<2.:return None,'TARGET_ROOM'
    sl=entry-s*risk;tp1=entry+s*1.5*risk;tp=entry+s*target_r*risk
    rr=net_rr(entry,sl,tp,c['side'],tp1,trim=.5)
    if rr<1.15:return None,'NET_RR'
    return dict(module=module,side=c['side'],entry=entry,sl=sl,tp1=tp1,tp=tp,stop=c['stop'],atr=a15,
                ts=x.timestamp,kind='limit',score=.8,net_rr=rr,target_r=target_r,target_tier='SWING_ROOM',
                trigger=module+'_15M_CONFIRM',level=c['level'],time_bars=p.horizon,setup_key=(module,c['side'],c['key'])), 'PASS'

def decide(f,p=DEFAULT):
    if f.get('reason')!='OK':return dict(regime='SHOCK' if f.get('reason')=='VOLATILITY_SHOCK' else 'WARMUP',reason=f.get('reason','STALE'),modules={}),None
    s=1 if f['slope']>=p.slope and f['h4_close']>f['ema4'] and f['structure']>=0 else -1 if f['slope']<=-p.slope and f['h4_close']<f['ema4'] and f['structure']<=0 else 0
    side=_side(s) if s else 'neutral'
    d=dict(regime=side.upper(),market_state='TREND' if s else 'RANGE',reason='WAIT_SETUP',modules={m:'INACTIVE' for m in MODULES},slope=f['slope'],h4_structure=f['structure'],h4_er=f['er'],hourly_atr=f['atr'],entry_atr=f['entry_atr'])
    breaks=[c for z,c in f['breakout'].items() if c['rv']>=p.rvol and c['compression']<=p.compression and (not s or z==side)]
    module=MODULES[1] if breaks else MODULES[0] if s else MODULES[2]
    d['active_module']=module
    if module not in p.modules:d['reason']='MODULE_DISABLED';return d,None
    d['modules'][module]='WAIT'
    if module==MODULES[0]:
        c=f['trend'].get(side)
        if not c or c['impulse']<1.5 or not (p.fib_low<=c['fib']<=p.fib_high or c['ob']) or not (c['mean'] or c['tl'] or c['ob']):d['wait']=['H1_PULLBACK_ZONE'];return d,None
    elif module==MODULES[1]:
        if len(breaks)!=1:d['reason']='CONFLICT_VETO';d['wait']=['OPPOSING_BREAKS'];return d,None
        c=breaks[0]
        d['market_state']='COMPRESSION_BREAKOUT'
    else:
        r=list(f['reversal'].values())
        if f['er']>.60 or len(r)!=1:d['wait']=['H1_SWEEP_RECLAIM' if len(r)<2 else 'CONFLICT_VETO'];return d,None
        c=r[0]
    tr=f['triggers'][c['side']]
    d['side']=c['side'];d['zone']=c['level'];d['setup_key']=(module,c['side'],c['key'])
    ok=tr['micro'] if p.trigger=='break' else tr['micro'] or (tr['momentum'] and tr['follow'])
    if not ok:
        d['reason']='WATCH_15M_CONFIRM';d['modules'][module]='WATCH';d['wait']=['M15_DIRECTIONAL_CONFIRM'];return d,None
    # A trigger cannot enter on the wrong side of the H1 zone or past structural stop.
    si=1 if c['side']=='long' else -1
    if si*(f['entry_bar'].close-c['stop'])<=0 or (module!=MODULES[0] and si*(f['entry_bar'].close-c['level'])<0):
        d['reason']='STRUCTURE_INVALID';return d,None
    plan,reason=risk_plan(f,c,module,p)
    d['reason']='LIMIT_ARMED' if plan else reason;d['risk_reason']=reason
    d['modules'][module]=c['side'].upper() if plan else 'RISK_BLOCK'
    if plan:d['selected_plan']=plan
    return d,plan
