"""V5.1: predeclared optional quality gates on the V5 Donchian candidate.

Pure closed-candle indicator logic. No network, orders or router integration.
ADX uses Wilder smoothing, relative volume uses prior 20 H1 bars (excludes
current from denominator). Chandelier exits and all V5 risk guards unchanged.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from . import sentinel_momentum_runner_v5 as v5

VERSION='MOMENTUM5.1'
RVOL_PERIOD=20
RVOL_MIN=1.15
ADX_PERIOD=14
ADX_MIN=20.0

@dataclass(frozen=True)
class QualityProfile:
    name:str
    mode:str

BASELINE=QualityProfile('v5_chandelier','off')
PROFILES=(
    QualityProfile('rvol_only','rvol'),
    QualityProfile('adx_only','adx'),
    QualityProfile('rvol_or_adx','or'),
)

def relative_volume(bars,period=RVOL_PERIOD):
    if len(bars)<period+1:return None
    past=[float(z.volume) for z in bars[-period-1:-1]]
    current=float(bars[-1].volume)
    if any(not math.isfinite(x) or x<0 for x in past+[current]):return None
    mean=sum(past)/period
    return current/mean if mean>0 else None

def wilder_adx(bars,period=ADX_PERIOD):
    """Return ADX, +DI, -DI using sums of TR/DM then Wilder average of DX."""
    if len(bars)<2*period:return None
    tr=[];plus=[];minus=[]
    for prev,x in zip(bars,bars[1:]):
        u=x.high-prev.high;d=prev.low-x.low
        plus.append(u if u>0 and u>d else 0.)
        minus.append(d if d>0 and d>u else 0.)
        tr.append(max(x.high-x.low,abs(x.high-prev.close),abs(x.low-prev.close)))
    if not all(math.isfinite(v) and v>=0 for v in tr+plus+minus):return None
    t=sum(tr[:period]);p=sum(plus[:period]);m=sum(minus[:period]);dx=[]
    pd=md=0.
    for i in range(period-1,len(tr)):
        if i>=period:
            t=t-t/period+tr[i];p=p-p/period+plus[i];m=m-m/period+minus[i]
        pd,md=(100*p/t,100*m/t) if t>0 else (0.,0.)
        dx.append(100*abs(pd-md)/(pd+md) if pd+md>0 else 0.)
    if len(dx)<period:return None
    adx=sum(dx[:period])/period
    for v in dx[period:]:adx=(adx*(period-1)+v)/period
    return {'adx':adx,'plus_di':pd,'minus_di':md}

def features(hour):
    # No indicator can use an incomplete or missing H1 bar sequence.
    if not v5.contiguous(hour,v5.HOUR,max(2*ADX_PERIOD,RVOL_PERIOD+1)):
        return dict(rvol=None,adx=None,plus_di=None,minus_di=None)
    a=wilder_adx(hour)
    return dict(rvol=relative_volume(hour),adx=a['adx'] if a else None,
                plus_di=a['plus_di'] if a else None,minus_di=a['minus_di'] if a else None)

def gate(d,c,values,profile):
    """Gate only a real V5 candidate. Never generate a new/contrary signal."""
    diag=dict(d,**values,quality_profile=profile.name)
    r,a=values.get('rvol'),values.get('adx')
    rp=r is not None and math.isfinite(r) and r>=RVOL_MIN
    ap=a is not None and math.isfinite(a) and a>=ADX_MIN
    diag.update(rvol_pass=rp,adx_pass=ap)
    if not c or profile.mode=='off':return diag,c
    modes={'rvol':rp,'adx':ap,'or':rp or ap}
    if profile.mode not in modes:raise ValueError('Unknown quality mode')
    if not modes[profile.mode]:
        diag['reason']={'rvol':'QUALITY_WAIT_RVOL','adx':'QUALITY_WAIT_ADX','or':'QUALITY_WAIT_RVOL_OR_ADX'}[profile.mode]
        diag['quality_state']='WAIT'
        return diag,None
    diag['quality_state']='PASS'
    return diag,dict(c,quality_profile=profile.name,rvol=r,adx=a)

def evaluate(hour,four,profile=PROFILES[-1]):
    d,c=v5.evaluate(hour,four)
    return gate(d,c,features(hour),profile)
