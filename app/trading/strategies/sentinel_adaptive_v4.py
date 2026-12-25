"""Sentinel Adaptive Market Engine V4 — closed-bar PAPER research.

One market-state router, one module candidate, one structural/fee risk gate.
No live execution, no future data, no requirement to satisfy all indicators.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
from .sentinel_quant_strategy import TF, true_ranges, net_rr, FEE, EXEC_RESERVE
from .sentinel_structure_strategy import pivots, line_at, volume_profile, vwap, rejection

VERSION='ADAPTIVE4.0'
MODULES=('TREND_PULLBACK','VOLATILITY_BREAKOUT','LIQUIDITY_REVERSAL')
TF1=4*TF
MIN_NET_RR=1.15

@dataclass(frozen=True)
class Profile:
    name:str='balanced'
    slope:float=.25
    rvol:float=1.3
    compression:float=.35
    fib_low:float=.382
    fib_high:float=.786
    stop_hour:float=.75
    target:float=2.5
    strict:bool=False
    enabled:tuple=MODULES
    horizons:tuple=(8,8,8)
    min_rr:float=MIN_NET_RR

# Small, predeclared variants. Do not tune against the final holdout.
PROFILES=(
 Profile('balanced'),
 Profile('flexible',.20,1.15,.45,.30,.786,.65,2.5),
 Profile('quality',.35,1.50,.30,.382,.68,.85,2.5,True),
 Profile('wide_context',.25,1.3,.35,.382,.786,1.10,2.5),
 Profile('runner',.25,1.3,.35,.382,.786,.75,3.0),
 Profile('compact',.25,1.3,.35,.382,.786,.65,2.2),
 Profile('trend_breakout',.25,1.3,.35,.382,.786,.85,2.5,False,MODULES[:2]),
 Profile('trend_only',.25,1.3,.35,.382,.786,.85,2.5,False,(MODULES[0],)),
 Profile('breakout_only',.25,1.3,.35,.382,.786,.85,2.5,False,(MODULES[1],)),
 Profile('reversal_only',.25,1.3,.35,.382,.786,.85,2.5,False,(MODULES[2],)),
 Profile('quality_patience',.35,1.50,.30,.382,.68,1.0,2.5,True,MODULES,(24,12,12),1.30),
 Profile('trend_patience',.25,1.3,.35,.382,.786,1.0,3.0,True,(MODULES[0],),(24,12,12),1.30),
 Profile('breakout_patience',.25,1.5,.30,.382,.786,1.0,3.0,True,(MODULES[1],),(24,16,12),1.30),
 Profile('reversal_quality',.30,1.3,.35,.382,.786,.85,2.5,True,(MODULES[2],),(16,12,12),1.30),
 Profile('reversal_patience',.25,1.3,.35,.382,.786,.85,2.5,False,(MODULES[2],),(16,12,16),1.15),
)
DEFAULT=PROFILES[0]

def _ema(a,period=20):
    y=float(a[0]);o=[];alpha=2/(period+1)
    for x in a:y+=alpha*(float(x)-y);o.append(y)
    return np.array(o)

def _mean_tr(b):
    return float(np.mean(true_ranges(b)[-15:-1]))

def _array(b,k):return np.array([getattr(x,k) for x in b],dtype=float)

def _sign(side):return 1 if side=='long' else -1

def _side(sign):return 'long' if sign==1 else 'short'

def _favorable(bar,sign):return (bar.close-bar.low if sign==1 else bar.high-bar.close)/max(bar.high-bar.low,1e-12)

def features(b,h):
    """Precalculate from finalized market candles, reusable for training profiles."""
    if len(b)<100 or len(h)<50:return {'reason':'INSUFFICIENT_DATA'}
    if any(y.timestamp-x.timestamp!=TF for x,y in zip(b[-20:-1],b[-19:])) or any(y.timestamp-x.timestamp!=TF1 for x,y in zip(h[-4:-1],h[-3:])):return {'reason':'SESSION_GAP_WARMUP'}
    if not 0<=b[-1].timestamp+TF-(h[-1].timestamp+TF1)<TF1:return {'reason':'STALE_OR_MISSING'}
    atr=_mean_tr(b);ha=_mean_tr(h)
    if not all(math.isfinite(z) and z>0 for z in (atr,ha)):return {'reason':'INSUFFICIENT_DATA'}
    tr=true_ranges(b)[-1]/atr;htr=true_ranges(h)[-1]/ha
    if tr>3.5 or htr>3.5:return {'reason':'VOLATILITY_SHOCK','tr':tr,'htr':htr}
    x=b[-1];prev=b[:-1];cl=_array(b,'close');hc=_array(h[-100:],'close');ema=_ema(hc)
    slope=(ema[-1]-ema[-4])/ha
    # A confirmed H1 structure supports trend but is not an additional mandatory indicator stack.
    hh,hl=pivots(h[-48:]);structure=0
    if len(hh)>1 and len(hl)>1:
        if hh[-1][1]>hh[-2][1] and hl[-1][1]>hl[-2][1]:structure=1
        elif hh[-1][1]<hh[-2][1] and hl[-1][1]<hl[-2][1]:structure=-1
    er=abs(hc[-1]-hc[-13])/max(float(np.sum(np.abs(np.diff(hc[-13:])))),1e-12)
    win=np.lib.stride_tricks.sliding_window_view(cl[-100:-1],20)
    bw=4*np.std(win,axis=1)/np.maximum(np.mean(win,axis=1),1e-12)
    compression=min(float(np.mean(bw<=v)) for v in bw[-6:])
    mid=float(np.mean(cl[-21:-1]));sd=float(np.std(cl[-21:-1]));fair=vwap(b[-49:-1]);vp=volume_profile(b[-97:-1],bins=24)
    vols=_array(b[-21:-1],'volume');rvol=x.volume/max(float(np.mean(vols)),1e-12) if sum(vols)>0 else 0
    f={'reason':'OK','x':x,'prev':prev[-1],'atr':atr,'ha':ha,'slope':slope,'ema':float(ema[-1]),'hclose':float(hc[-1]),'structure':structure,'er':er,'compression':compression,'mid':mid,'upper':mid+2*sd,'lower':mid-2*sd,'fair':fair,'profile':vp,'rvol':rvol,'tr':tr,'htr':htr,'trend':{},'breakout':{},'reversal':{}}
    ph,pl=pivots(prev[-60:]);offset=len(prev)-min(60,len(prev));ph=[(i+offset,v) for i,v in ph];pl=[(i+offset,v) for i,v in pl];idx=len(b)-1
    for s in (1,-1):
        side=_side(s); ext=lambda z:z.low if s==1 else z.high
        fav=lambda z:z.high if s==1 else z.low
        # TREND: last impulse before the current pullback, confirmed pivots only.
        starts,ends=(pl,ph) if s==1 else (ph,pl)
        end=ends[-1] if ends else None; start=next((z for z in starts[::-1] if end and z[0]<end[0]),None)
        if start and end and 2<=idx-end[0]<=24:
            impulse=s*(end[1]-start[1]);pull=b[end[0]+1:]; extreme=min(ext(z) for z in pull) if s==1 else max(ext(z) for z in pull)
            fib=s*(end[1]-extreme)/max(impulse,1e-12)
            line=line_at(starts,idx,s);line_gap=abs(extreme-line)/atr if line is not None else None
            # Last opposing candle before the swing impulse, as a possible POI.
            ob=next((z for z in b[max(start[0]-2,0):end[0]][::-1] if s*(z.close-z.open)<0),None)
            obnear=(ob.high if s==1 else ob.low) if ob else None;obfar=(ob.low if s==1 else ob.high) if ob else None
            obtouch=ob is not None and -.25*atr<=s*(extreme-obfar) and s*(extreme-obnear)<=.45*atr
            vw_ok=fair is not None and s*(x.close-fair)>=-.25*atr
            tl_ok=line_gap is not None and line_gap<=.9
            micro=s*(x.close-fav(prev[-1]))>0
            confirmation=rejection(x,s) and (micro or s*(x.close-prev[-1].close)>=.2*atr)
            # Invalidation under 78.6% retracement or actual swing extreme.
            invalid=end[1]-s*.786*impulse
            stop=min(extreme,invalid) if s==1 else max(extreme,invalid)
            f['trend'][side]=dict(side=side,impulse=impulse/atr,fib=fib,ob=obtouch,vw=vw_ok,tl=tl_ok,confirm=confirmation,micro=micro,stop=stop,level=end[1],room=max(s*(end[1]-x.close)+impulse*.75,2.5*ha),stage_key=end[0])
        # BREAKOUT: close beyond prior 20-bar structure with compression, or retest of
        # a breakout during the previous two bars. Freeze the original level.
        for age in (0,1,2):
            j=idx-age;z=b[j];hist=b[j-20:j];level=max(t.high for t in hist) if s==1 else min(t.low for t in hist)
            if s*(z.close-level)<=0 or s*(z.close-z.open)<.25*atr or _favorable(z,s)<.55:continue
            volbase=float(np.mean([t.volume for t in hist]));rv=z.volume/volbase if volbase>0 else 0
            trail=b[j+1:]
            if any(s*(t.close-level)<-.15*atr for t in trail):continue
            retest=age==0 or any(s*(ext(t)-level)<=.4*atr for t in trail)
            cont=age>0 and s*(x.close-z.close)>0
            gap=s*(x.close-level)/atr
            stop=min([level,ext(z)]+[ext(t) for t in trail]) if s==1 else max([level,ext(z)]+[ext(t) for t in trail])
            if (retest or cont) and rejection(x,s) and 0<gap<=1.5:
                height=max(t.high for t in hist)-min(t.low for t in hist)
                f['breakout'][side]=dict(side=side,level=level,stop=stop,rv=rv,age=age,gap=gap,room=max(height*1.1,3*ha),retest=retest)
                break
        # REVERSAL: actual sweep/reclaim of range extremum at BB/volume value area,
        # then a directional close or micro break (not a naked band touch).
        for age in (0,1,2):
            j=idx-age;z=b[j];hist=b[j-20:j];level=min(t.low for t in hist) if s==1 else max(t.high for t in hist)
            edge=max(t.high for t in hist) if s==1 else min(t.low for t in hist)
            band=f['lower'] if s==1 else f['upper'];node=vp['val' if s==1 else 'vah'] if vp else None
            context=s*(ext(z)-band)<=.25*atr or (node is not None and abs(ext(z)-node)<=.7*atr)
            if not context or s*(ext(z)-level)>=-.03*atr or s*(z.close-level)<=0:continue
            trail=b[j+1:]
            if any(s*(ext(t)-ext(z))<-.1*atr or s*(t.close-level)<0 for t in trail):continue
            confirm=rejection(x,s) and (s*(x.close-fav(prev[-1]))>0 or s*(x.close-z.open)>.3*atr)
            if not confirm or s*(x.close-level)>1.5*atr:continue
            stop=ext(z);room=s*(edge-x.close)
            f['reversal'][side]=dict(side=side,level=level,stop=stop,room=room,age=age,micro=s*(x.close-fav(prev[-1]))>0)
            break
    return f

def risk_plan(f,c,module,p):
    s=_sign(c['side']);atr,ha=f['atr'],f['ha'];x=f['x'];entry=x.close+s*min(.0005*x.close,.10*atr)
    distance=s*(entry-c['stop'])+.2*atr
    # H1-based stop buffer follows volatility; never widen solely to pass fees.
    risk=max(distance,.75*atr,min(.0075*entry,p.stop_hour*ha))
    cap=min(.025*entry,max(4*atr,2.5*ha))
    if distance<=0 or risk>cap:return None,'SL_DISTANCE'
    # Target room is bounded by the module's observed swing/range projection.
    max_r=c['room']/risk;tp2_r=min(p.target,max_r)
    if tp2_r<2.:return None,'TARGET_ROOM'
    stop=entry-s*risk;tp1=entry+s*1.5*risk;tp=entry+s*tp2_r*risk
    rr=net_rr(entry,stop,tp,c['side'],tp1,trim=.5)
    if rr<max(MIN_NET_RR,p.min_rr):return None,'NET_RR'
    return dict(module=module,side=c['side'],entry=entry,sl=stop,tp1=tp1,tp=tp,stop=c['stop'],atr=atr,ts=x.timestamp,kind='limit',score=.80,net_rr=rr,target_r=tp2_r,target_tier='ROOM_ADAPTIVE',trigger=module+'_CONFIRMED',level=c['level'],time_bars=p.horizons[MODULES.index(module)]), 'PASS'

def decide(f,p=DEFAULT):
    """Route exactly one market state, then evaluate only its dedicated setup."""
    if f['reason']!='OK':return {'regime':'SHOCK' if f['reason']=='VOLATILITY_SHOCK' else 'WARMUP','reason':f['reason'],'modules':{}},None
    slope=f['slope'];structure=f['structure'];hclose=f['hclose'];ema=f['ema'];s=1 if slope>=p.slope and hclose>ema and structure>=0 else -1 if slope<=-p.slope and hclose<ema and structure<=0 else 0
    side=_side(s) if s else 'neutral';d=dict(regime=side.upper(),market_state='TREND' if s else 'RANGE',reason='WAIT_SETUP',modules={m:'INACTIVE' for m in MODULES},atr=f['atr'],hourly_atr=f['ha'],slope=slope,h1_structure=structure,compression=f['compression'],rvol=f['rvol'])
    # Compression + actual break takes precedence. No competing LONG/SHORT votes.
    breaks=[c for z,c in f['breakout'].items() if c['rv']>=p.rvol and (not s or z==side)]
    module=MODULES[1] if f['compression']<=p.compression and breaks else MODULES[0] if s else MODULES[2]
    d['active_module']=module;d['market_state']='COMPRESSION_BREAKOUT' if module==MODULES[1] else d['market_state']
    if module not in p.enabled:d['reason']='MODULE_DISABLED';return d,None
    d['modules'][module]='WAIT';candidate=None;wait=[]
    if module==MODULES[0]:
        c=f['trend'].get(side)
        if not c:wait=['IMPULSE']
        else:
            if c['impulse']<1.8:wait.append('IMPULSE')
            if not (p.fib_low<=c['fib']<=p.fib_high or c['ob']):wait.append('FIB_OR_OB')
            if not (c['vw'] or c['tl']):wait.append('VWAP_OR_TL')
            if not c['confirm'] or (p.strict and not c['micro']):wait.append('MICRO_CONFIRM')
            if not wait:candidate=c
    elif module==MODULES[1]:
        c=breaks[0] if len(breaks)==1 else None
        if c and (not p.strict or c['retest']):candidate=c
        else:wait=['BREAKOUT_CONFIRM']
    else:
        z=list(f['reversal'].values());c=z[0] if len(z)==1 else None
        if c and (not p.strict or c['micro']) and f['er']<=.55:candidate=c
        else:wait=['SWEEP_RECLAIM' if not c else 'TREND_OR_MICRO']
    d['wait']=wait
    if candidate is None:return d,None
    plan,why=risk_plan(f,candidate,module,p);d['risk_reason']=why
    d['modules'][module]=candidate['side'].upper() if plan else 'RISK_BLOCK';d['reason']='LIMIT_ARMED' if plan else why
    if plan:d['selected_plan']=plan
    return d,plan

def evaluate(b,h,symbol='',profile=DEFAULT):return decide(features(b,h),profile)
