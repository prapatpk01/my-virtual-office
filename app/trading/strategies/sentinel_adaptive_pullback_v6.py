"""V6 Adaptive Trend Pullback, pure closed-candle research.

One direction from H1 EMA9/21 + confirmed HH/HL or LH/LL. M15 EMA-zone
touch, rejection, micro break, ADX1H OR RVOL15M quality. No order router.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from . import sentinel_momentum_runner_v5 as v5
from .sentinel_momentum_runner_v51 import relative_volume,wilder_adx
from .sentinel_structure_strategy import pivots
from .sentinel_quant_strategy import TF,true_ranges,net_rr
VERSION='ADAPTIVE_PULLBACK6.0'
HOUR=v5.HOUR
MODULE='EMA_STRUCTURE_PULLBACK'

@dataclass(frozen=True)
class PullbackProfile:
    name:str
    touch_bars:int
    strict_rejection:bool=True
    quality_gate:bool=True
PROFILES=(
    PullbackProfile('direct_rejection',1),
    PullbackProfile('staged_pullback',4,False),
)
# Diagnostic comparator only; not eligible for selection/promoting.
NO_QUALITY=PullbackProfile('staged_no_quality',4,False,False)

def context(hour):
    if len(hour)<60 or not v5.contiguous(hour,HOUR,30):return dict(reason='H1_WARMUP')
    z=hour[-1];a=v5.prior_atr(hour)
    if not math.isfinite(a) or a<=0:return dict(reason='INVALID_ATR')
    e9=v5.ema([x.close for x in hour],9)[-1];e21=v5.ema([x.close for x in hour],21)[-1]
    # Pivot right wing consists of already finalized H1 bars; no repaint.
    recent=hour[-60:];hi,lo=pivots(recent,wing=2)
    trend=0;structure='MIXED'
    if len(hi)>=2 and len(lo)>=2 and len(recent)-1-max(hi[-1][0],lo[-1][0])<=24:
        if hi[-1][1]>hi[-2][1] and lo[-1][1]>lo[-2][1] and z.close>lo[-1][1]:
            structure='HH_HL'
            if e9>e21:trend=1
        elif hi[-1][1]<hi[-2][1] and lo[-1][1]<lo[-2][1] and z.close<hi[-1][1]:
            structure='LH_LL'
            if e9<e21:trend=-1
    adx=wilder_adx(hour)
    d=dict(reason='OK' if trend else 'H1_WAIT_EMA_STRUCTURE',context='LONG' if trend==1 else 'SHORT' if trend==-1 else 'NEUTRAL',
           trend=trend,structure=structure,ema9_1h=e9,ema21_1h=e21,adx=adx['adx'] if adx else None,
           h1_atr=a,h1_close_ts=z.timestamp+HOUR,last_hl=lo[-1][1] if lo else None,last_lh=hi[-1][1] if hi else None)
    if true_ranges(hour)[-1]>3.5*a:d['reason']='VOLATILITY_SHOCK'
    return d

def features(m,ctx):
    if ctx['reason']!='OK':return dict(ctx)
    if len(m)<35 or not v5.contiguous(m,TF,25):return dict(ctx,reason='M15_WARMUP')
    x=m[-1];now=x.timestamp+TF
    if not 0<=now-ctx['h1_close_ts']<HOUR:return dict(ctx,reason='STALE_H1')
    a=v5.prior_atr(m);s=ctx['trend']
    if not math.isfinite(a) or a<=0:return dict(ctx,reason='INVALID_ATR')
    if true_ranges(m)[-1]>3.5*a:return dict(ctx,reason='VOLATILITY_SHOCK')
    e9=v5.ema([z.close for z in m],9);e21=v5.ema([z.close for z in m],21)
    # EMA zone from the preceding finalized candle, not adjusted by the
    # current candle before its high/low is tested.
    def zone(i):return min(e9[i-1],e21[i-1]),max(e9[i-1],e21[i-1])
    def rejection(z):
        loc=(z.close-z.low if s==1 else z.high-z.close)/max(z.high-z.low,1e-12)
        return s*(z.close-z.open)>=.10*a and loc>=.60
    def valid_touch(i):
        z=m[i];lo,hi=zone(i)
        if s==1:return lo-.60*a<=z.low<=hi+.15*a and z.close>=lo-.10*a
        return lo-.15*a<=z.high<=hi+.60*a and z.close<=hi+.10*a
    touches=[]
    for age in range(4):
        i=len(m)-1-age
        if not valid_touch(i):continue
        segment=m[i:]
        extreme=min(z.low for z in segment) if s==1 else max(z.high for z in segment)
        lo,hi=zone(i)
        # Don't retain a touch after a material close through the zone or
        # a break of the H1 invalidation pivot before the current trigger.
        if any((z.close<lo-.6*a if s==1 else z.close>hi+.6*a) for z in segment):continue
        invalid=ctx['last_hl'] if s==1 else ctx['last_lh']
        if invalid is not None and s*(extreme-invalid)<0:continue
        touches.append(dict(age=age,extreme=extreme,any_rejection=any(rejection(z) for z in segment),
                            current_rejection=rejection(x),touch_ts=m[i].timestamp))
    level=max(z.high for z in m[-3:-1]) if s==1 else min(z.low for z in m[-3:-1])
    micro=s*(x.close-level)>0 and s*(x.close-x.open)>0
    lo,hi=zone(len(m)-1);boundary=hi if s==1 else lo
    chase=s*(x.close-boundary)/a
    d=dict(ctx,reason='OK',ts=now,side='long' if s==1 else 'short',m15_atr=a,rvol=relative_volume(m),
           ema9_15m=e9[-1],ema21_15m=e21[-1],zone_low=lo,zone_high=hi,micro_bos=bool(micro),
           micro_level=level,chase_atr=chase,touches=touches,signal_close=x.close)
    return d

def entry_at_open(candidate,open_price):
    e=float(open_price);s=candidate['sign'];a=candidate['m15_atr'];ha=candidate['h1_atr']
    if not math.isfinite(e) or e<=0:return None,'INVALID_OPEN'
    if abs(e-candidate['signal_close'])>.50*a or s*(e-candidate['level'])<-.25*a:return None,'ENTRY_GAP'
    structural=s*(e-candidate['structural_stop'])
    risk=max(structural,1.2*a,.65*ha)
    if structural<=0 or not 0<risk<=.025*e:return None,'SL_DISTANCE'
    sl=e-s*risk;tp1=e+s*1.5*risk;tp2=e+s*2.5*risk
    rr=net_rr(e,sl,tp2,candidate['side'],tp1,trim=.5)
    if rr<1.15:return None,'NET_RR'
    return dict(candidate,entry=e,sl=sl,tp1=tp1,tp2=tp2,risk=risk,net_rr_reference=rr),'PASS'

def decide(f,p=PROFILES[1]):
    d=dict(f)
    if f['reason']!='OK':return d,None
    s=f['trend']
    eligible=[t for t in f['touches'] if t['age']<p.touch_bars and (t['current_rejection'] if p.strict_rejection else t['any_rejection'])]
    # Most recent qualifying touch defines structural risk; no lookahead.
    if not eligible:
        d['reason']='WATCH_PULLBACK' if not f['touches'] else 'WATCH_REJECTION';return d,None
    if not f['micro_bos']:d['reason']='WATCH_MICRO_BOS';return d,None
    if f['chase_atr']>1.35:d['reason']='NO_CHASE';return d,None
    adx=f.get('adx');rvol=f.get('rvol')
    ap=adx is not None and math.isfinite(adx) and adx>=20.
    rp=rvol is not None and math.isfinite(rvol) and rvol>=1.15
    d.update(adx_pass=ap,rvol_pass=rp)
    if p.quality_gate and not (ap or rp):d['reason']='WATCH_QUALITY';return d,None
    t=eligible[0]
    plan=dict(module=MODULE,side=f['side'],sign=s,signal_close=f['signal_close'],level=f['micro_level'],
              atr=f['m15_atr'],m15_atr=f['m15_atr'],h1_atr=f['h1_atr'],structural_stop=t['extreme']-s*.15*f['m15_atr'],
              ts=f['ts'],touch_ts=t['touch_ts'],quality_profile=p.name,adx=adx,rvol=rvol)
    indicative,why=entry_at_open(plan,plan['signal_close'])
    if not indicative:d['reason']=why;return d,None
    d.update(reason='CANDIDATE',entry=indicative['entry'],sl=indicative['sl'],tp1=indicative['tp1'],net_rr_reference=indicative['net_rr_reference'])
    return d,plan
