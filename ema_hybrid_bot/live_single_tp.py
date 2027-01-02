"""Live Single TP & structural SL. Pure calculations; no exchange writes."""
from math import isfinite
from adaptive_v22 import LIVE_COST_CAP
LIVE_MIN_NET_RR=.95
EMA_MAX_ATR=2.5
EMA_MAX_PCT=.0125

def risk_ok(entry,stop,atr,side):
    if not all(isfinite(v) and v>0 for v in (entry,stop,atr)):return False
    distance=direction(side)*(entry-stop)
    return .0035*entry-1e-10<=distance<=min(EMA_MAX_PCT*entry,EMA_MAX_ATR*atr)+1e-10

BUFFER=.20
TIERS=(1.15,1.25,1.35)
FEE=.0006

def direction(side):
    if side not in ('long','short'):raise ValueError('invalid side')
    return 1 if side=='long' else -1

def make_stop(entry,side,anchor,atr,*,engine,tf,floor_atr=0.,max_atr=5.,hatr_floor=0.,max_pct=None):
    d=direction(side)
    if not all(isfinite(x) and x>0 for x in (entry,anchor,atr)) or d*(entry-anchor)<=0:
        raise ValueError('INVALID_STRUCTURAL_ANCHOR')
    risk=max(d*(entry-anchor)+BUFFER*atr,floor_atr*atr,hatr_floor)
    stop=entry-d*risk
    meta=dict(anchor=float(anchor),atr=float(atr),buffer_atr=BUFFER,tf=tf,engine=engine,
              floor_atr=float(floor_atr),max_atr=float(max_atr),hatr_floor=float(hatr_floor),max_pct=max_pct)
    if not validate_stop(entry,stop,side,meta):raise ValueError('STRUCTURAL_SL_RANGE')
    return stop,meta

def validate_stop(entry,stop,side,meta):
    try:
        entry,stop=float(entry),float(stop);d=direction(side);a=float(meta['atr'])
        if not all(isfinite(x) and x>0 for x in (entry,stop,a,float(meta['anchor']))):return False
        risk=d*(entry-stop)
        # A tick-rounding tolerance can never place the SL inside the anchor.
        if risk<=0 or d*(meta['anchor']-stop)<=0 or risk>meta['max_atr']*a+1e-9:return False
        if risk+1e-9<max(meta['floor_atr']*a,meta['hatr_floor']):return False
        if meta['max_pct'] is not None and risk/entry>meta['max_pct']+1e-12:return False
        return meta['engine']!='EMA_V31B' or risk_ok(entry,stop,a,side)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False

def quality(quote,entry,stop,side,tp_r):
    """Net reward/full-loss including taker fees and spread reserve."""
    try:
        e,s,b,a=map(float,(entry,stop,quote[1],quote[2]));d=direction(side)
        if tp_r not in TIERS or not all(isfinite(i) and i>0 for i in (e,s,b,a)) or b>a or d*(e-s)<=0:
            return None,'INVALID_PLAN'
        risk=abs(e-s);spread=a-b
        if spread>min(.001*e,.1*risk):return None,'SPREAD_BLOCK'
        reserve=max(spread,.0002*e)
        if (2*FEE*max(e,s)+reserve)/risk>LIVE_COST_CAP:return None,'COST_R'
        tp=e+d*tp_r*risk
        if tp<=0:return None,'INVALID_TARGET'
        gain=tp_r*risk-FEE*(e+tp)-reserve
        loss=risk+FEE*(e+s)+reserve
        rr=gain/loss
        return rr,'PASS' if rr>=LIVE_MIN_NET_RR else 'NET_RR_BLOCK'
    except (ValueError,TypeError,ArithmeticError,IndexError):return None,'INVALID_PLAN'

def preferred(adx,chop):
    return 1.35 if adx>=28 and chop<=48 else 1.15 if adx<20 or chop>=58 else 1.25

def opposing_room(frame,entry,side):
    """Nearest confirmed 3-left/3-right opposing M15 pivot in last 36 closed bars."""
    d=direction(side);a=frame.high if d==1 else frame.low
    levels=[]
    for i in range(max(3,len(a)-36),len(a)-3):
        p=float(a.iloc[i]);w=a.iloc[i-3:i+4]
        if (p==float(w.max()) if d==1 else p==float(w.min())) and d*(p-entry)>0:
            levels.append(p)
    return min(levels,key=lambda p:d*(p-entry)) if levels else None

def fits_room(entry,stop,side,tp_r,room):
    return room is None or direction(side)*(float(room)-float(entry))+1e-9>=tp_r*abs(float(entry)-float(stop))

def choose_target(quote,entry,stop,side,meta):
    if not validate_stop(entry,stop,side,meta):return None,None,'STRUCTURAL_SL_RANGE'
    want=meta['preferred_r'];room=meta.get('room')
    # Choose nearest desired tier that fits structure & net RR. Increase
    # target only if room permits and lower tier fails cost/Net RR.
    choices=sorted(TIERS,key=lambda r:(abs(r-want),-r))
    rr=None;reason='TP_ROOM'
    for r in choices:
        if not fits_room(entry,stop,side,r,room):continue
        rr,reason=quality(quote,entry,stop,side,r)
        if reason=='PASS':return r,rr,reason
    return None,rr,reason

def check_target(quote,entry,stop,side,meta,tp_r):
    if not validate_stop(entry,stop,side,meta):return None,'STRUCTURAL_SL_RANGE'
    if not fits_room(entry,stop,side,tp_r,meta.get('room')):return None,'TP_ROOM'
    return quality(quote,entry,stop,side,tp_r)

def fill_target(entry,stop,side,tp_r):
    e,s=float(entry),float(stop);d=direction(side)
    if tp_r not in TIERS or not all(isfinite(x) and x>0 for x in (e,s)) or d*(e-s)<=0:
        raise ValueError('invalid fill plan')
    tp=e+d*tp_r*abs(e-s)
    if not isfinite(tp) or tp<=0:raise ValueError('invalid target')
    return tp
