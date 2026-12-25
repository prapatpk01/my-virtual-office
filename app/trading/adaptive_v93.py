"""V9.3 Market Regime & Liquidity, pure closed-candle research engine.
No exchange, orders, or access to the V9.2 account.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import math,statistics
from . import indicator_engine as ind
from . import aegis
from .adaptive_v92 import net_rr_and_risk,runner_lock

@dataclass(frozen=True)
class Profile:
    name: str
    trend_adx: float=21.
    trend_chop: float=55.
    range_adx: float=22.
    range_chop: float=55.
    compression_ratio: float=.85
    min_rr: float=1.10
    chase: float=.70
    require_zone: bool=False
    enabled: tuple=('TREND','RANGE','COMPRESSION')

PROFILES=(Profile('balanced'),Profile('selective',24,53,19,59,.80,1.20,.55,True),
          Profile('trend_only',enabled=('TREND',)),Profile('range_only',enabled=('RANGE',)),
          Profile('compression_only',enabled=('COMPRESSION',)))
ACTIVE=PROFILES[1]  # development-locked selective profile, shadow only
FEE=.0006;SLIP=.0001
FUNDING_EST={'BTC':(.0001,28800),'SOL':(.0001,28800),'XAU':(.0001711,14400),'CL':(.000406,14400)}

def normalized(rows):
    return [aegis.candle(r) for r in rows]
def _valid(rows,tf,minimum):
    return len(rows)>=minimum and all(abs(b[0]-a[0]-tf)<1 for a,b in zip(rows,rows[1:])) and all(
        all(math.isfinite(v) for v in r) and 0<r[3]<=min(r[1],r[4])<=max(r[1],r[4])<=r[2] and r[5]>=0 for r in rows)
def _stats(rows):
    c=[r[4] for r in rows];h=[r[2] for r in rows];l=[r[3] for r in rows]
    e9=ind.ema(c,9);e21=ind.ema(c,21);e55=ind.ema(c,55);a,atr=ind._atr(rows,14);adx=ind._adx(rows,14)
    tr=[h[0]-l[0]]+[max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1])) for i in range(1,len(c))]
    def chop(i):
        if i<13:return 100.
        spread=max(h[i-13:i+1])-min(l[i-13:i+1])
        return min(100.,max(0.,100*math.log10(sum(tr[i-13:i+1])/spread)/math.log10(14))) if spread>0 else 100.
    def atr_ratio(i):
        history=a[max(0,i-40):i]
        return a[i]/max(statistics.median(history),1e-12) if history else 1.
    return dict(c=c,h=h,l=l,e9=e9,e21=e21,e55=e55,atr=a,adx=adx,tr=tr,chop=chop,atr_ratio=atr_ratio)

def context(m15,h1):
    if not (_valid(m15,900,60) and _valid(h1,3600,70)):return None
    H=_stats(h1);M=_stats(m15);j=len(h1)-1
    def hour(i):
        a=H['atr'][i];e9=H['e9'][i];e21=H['e21'][i];e55=H['e55'][i]
        side='LONG' if e9>e21>e55 and H['c'][i]>e21 and e55>H['e55'][i-3] else 'SHORT' if e9<e21<e55 and H['c'][i]<e21 and e55<H['e55'][i-3] else 'NEUTRAL'
        return dict(side=side,adx=H['adx'][i],chop=H['chop'](i),ratio=H['atr_ratio'](i),spread=abs(e9-e55)/max(a,1e-12),ema9=e9,ema21=e21,ema55=e55,atr=a,shock=H['tr'][i]>2.5*max(statistics.median(H['tr'][i-24:i]),1e-12))
    hs=[hour(i) for i in range(j-3,j+1)]
    # confirmed past pivots: no right-side future beyond this closed bar.
    ph=ind._pivots(M['h'],'high');pl=ind._pivots(M['l'],'low')
    hp=ind._pivots(H['h'],'high');lp=ind._pivots(H['l'],'low')
    mstructure='LONG' if len(ph)>=2 and len(pl)>=2 and ph[-1][1]>ph[-2][1] and pl[-1][1]>pl[-2][1] else 'SHORT' if len(ph)>=2 and len(pl)>=2 and ph[-1][1]<ph[-2][1] and pl[-1][1]<pl[-2][1] else 'NEUTRAL'
    bos={}
    for sg,side in ((1,'LONG'),(-1,'SHORT')):
        C=[sg*x for x in M['c']];A=M['h'] if sg==1 else [-x for x in M['l']]
        for i in range(len(m15)-1,max(16,len(m15)-9),-1):
            prev=A[i-16:i];level=max(prev);other=min(M['l'][i-16:i]) if sg==1 else -max(M['h'][i-16:i])
            vol=statistics.mean(r[5] for r in m15[i-20:i]) if i>=20 else 0
            rvol=m15[i][5]/vol if vol>0 else 0
            if C[i]>level and C[i-1]<=level and C[i]-sg*m15[i][1]>.15*M['atr'][i]:
                # no stale broken level; any subsequent close deep through breaks it.
                if any(x<level-.4*M['atr'][i] for x in C[i+1:]):continue
                bos[side]=dict(level=sg*level,width=level-other,age=len(m15)-1-i,stamp=int(m15[i][0]+900),rvol=rvol)
                break
    return dict(hours=hs,stamp=int(m15[-1][0]+900),mstructure=mstructure,
                m9=M['e9'][-1],m21=M['e21'][-1],m55=M['e55'][-1],matr=M['atr'][-1],bos=bos,
                range_low=min(M['l'][-25:-1]),range_high=max(M['h'][-25:-1]),
                highs=[x[1] for x in ph[-10:]]+[x[1] for x in hp[-8:]],lows=[x[1] for x in pl[-10:]]+[x[1] for x in lp[-8:]])

def regime(ctx,p):
    h=ctx['hours'][-1]
    if h['shock']:return 'SHOCK'
    compressed=lambda x:x['ratio']<=p.compression_ratio and (x['chop']>=53 or x['spread']<.55)
    # Keep a prior compression actionable briefly after expansion.
    if compressed(h) or any(compressed(x) for x in ctx['hours'][:-1]):return 'COMPRESSION'
    if h['side']!='NEUTRAL' and h['adx']>=p.trend_adx and h['chop']<=p.trend_chop:return 'TREND'
    if h['adx']<=p.range_adx and h['chop']>=p.range_chop and h['spread']<1.5:return 'RANGE'
    return 'TRANSITION'

def diagnose(five,ctx,p=ACTIVE,shock=None):
    """Input normalized UTC OPEN timestamps, with bars already CLOSED."""
    if not ctx or not _valid(five,300,40):return dict(regime='WARMUP',status='WAIT',reason='DATA_WARMUP')
    h=ctx['hours'][-1];kind=regime(ctx,p)
    d=dict(regime=kind,status='WAIT',reason='NO_SETUP',side=h['side'],adx=h['adx'],chop=h['chop'],atr_ratio=h['ratio'],ema9=h['ema9'],ema21=h['ema21'],ema55=h['ema55'],m15=ctx['mstructure'],rvol=0.)
    if shock is not None and shock.block: return dict(d,regime='SHOCK',reason='AEGIS_BLOCK')
    if kind not in p.enabled:return dict(d,reason='REGIME_DISABLED' if kind in ('TREND','RANGE','COMPRESSION') else 'REGIME_WAIT')
    _,atr=ind._atr(five,14);last=five[-1];price=last[4];rv=last[5]/max(statistics.mean(r[5] for r in five[-21:-1]),1e-12)
    d['rvol']=rv
    candidates=[];blockers={}
    for sg,side in ((1,'LONG'),(-1,'SHORT')):
        H=[r[2] if sg==1 else -r[3] for r in five]
        L=[r[3] if sg==1 else -r[2] for r in five]
        C=sg*price;O=sg*last[1];micro=C>max(H[-3:-1]) and C>O
        # An actual fresh OB/FVG/IFVG rejection is an alternative to micro-BOS.
        zone=ind._entry_zone_5m(five,side,ind._ifvg_5m(five,side))
        z_ok=bool(zone.get('valid') and zone.get('v92_fresh') and zone.get('v92_age',99)<=12)
        if p.require_zone and not z_ok:blockers[side]="ZONE_REQUIRED";continue
        if not (micro or z_ok):blockers[side]="MICRO_BOS_OR_ZONE";continue
        ref=None;source=None;scope=None
        if kind=='TREND':
            if h['side']!=side or sg*(ctx['m9']-ctx['m21'])<=0:blockers[side]='EMA_ALIGNMENT';continue
            bos=ctx['bos'].get(side)
            if ctx['mstructure']!=side and not bos:blockers[side]='M15_STRUCTURE';continue
            refs=[('EMA21',ctx['m21'])]
            if bos:refs.append(('BOS',bos['level']))
            # Recent pullback to EMA or confirmed structure; only execute on reclaim.
            valid=[(label,sg*x) for label,x in refs if min(L[-5:])<=sg*x+.35*atr and C>sg*x and C-sg*x<=1.5*ctx['matr']]
            if not valid:blockers[side]='PULLBACK_LOCATION';continue
            source,ref=min(valid,key=lambda q:C-q[1]);stop=min(L[-5:])-.15*atr
            scope=ctx['matr']*3
        elif kind=='RANGE':
            lo,hi=(ctx['range_low'],ctx['range_high']) if sg==1 else (-ctx['range_high'],-ctx['range_low'])
            if hi-lo<2.8*ctx['matr']:blockers[side]='RANGE_WIDTH';continue
            if min(L[-4:])>=lo or C<=lo or C>lo+.35*(hi-lo):blockers[side]='RANGE_SWEEP_RECLAIM';continue
            ref=lo;source='RANGE_SWEEP';stop=min(L[-4:])-.15*atr;scope=hi-lo
        else:
            bos=ctx['bos'].get(side)
            if not bos or bos['age']>5 or bos['rvol']<1.15:blockers[side]='BOX_BOS_RVOL';continue
            ref=sg*bos['level']
            if not (min(L[-5:])<=ref+.25*atr and C>ref and C-ref<=1.2*ctx['matr']):blockers[side]='BOX_RETEST';continue
            if min(L[-5:])<ref-.8*ctx['matr']:blockers[side]='BOX_INVALIDATION';continue
            source='BOX_RETEST';stop=min(L[-5:])-.15*atr;scope=bos['width']
        risk=C-stop
        if risk<=0:blockers[side]='SL_INVALID';continue
        # Stop has a structural basis; do not widen it to pass costs.
        if risk/price<.0025 or risk/price>.03:blockers[side]='SL_DISTANCE';continue
        if kind=='RANGE':
            lo,hi=(ctx['range_low'],ctx['range_high']) if sg==1 else (-ctx['range_high'],-ctx['range_low'])
            t1=(lo+hi)/2;t2=hi-.10*atr
            if (t1-C)/risk<.85 or (t2-C)/risk<1.6:blockers[side]='RANGE_TARGET_DISTANCE';continue
            t1=min(t1,C+1.6*risk);t2=min(t2,C+2.8*risk)
            target='RANGE_MID_EDGE'
        else:
            levels=sorted(sg*x for x in (ctx['highs'] if sg==1 else ctx['lows']) if sg*x>C)
            near=[x for x in levels if C+1.0*risk<=x<=C+1.8*risk]
            far=[x for x in levels if C+1.8*risk<=x<=C+3.4*risk]
            projection=ref+scope
            t1=near[0] if near else min(C+1.35*risk,projection)
            t2=far[0] if far else min(C+2.5*risk,projection)
            if (t1-C)/risk<1.0 or (t2-C)/risk<1.8 or t2<=t1:blockers[side]='LIQUIDITY_TARGET';continue
            target='LIQUIDITY' if near and far else 'LIQUIDITY_OR_MEASURED_MOVE'
        rr,_=net_rr_and_risk(price,sg*stop,sg*t1,sg*t2,side,FEE,SLIP)
        if rr<p.min_rr:blockers[side]=f'NET_RR_{rr:.2f}<{p.min_rr:.2f}';continue
        candidates.append(dict(d,status='CANDIDATE',reason='PASS',side=side,entry_ref=price,sl=sg*stop,tp1=sg*t1,tp2=sg*t2,rr=rr,atr5=atr,source=source,trigger='ZONE_'+zone.get('type','') if z_ok else 'MICRO_BOS',target=target,stamp=int(last[0]+300),profile=p.name,ref=sg*ref))
    if len(candidates)!=1:return dict(d,reason='CONFLICT' if candidates else ' | '.join(f'{k}={val}' for k,val in blockers.items()) or 'NO_SETUP',blockers=blockers)
    return candidates[0]

def plan(candidate,quote,p=ACTIVE,fee=FEE,slip=SLIP,risk_budget=5.,margin=20.):
    if candidate.get('status')!='CANDIDATE':return None
    side=candidate['side'];sg=1 if side=='LONG' else -1
    if not math.isfinite(quote) or quote<=0 or abs(quote-candidate['entry_ref'])>p.chase*candidate['atr5']:return None
    sl,t1,t2=(candidate[x] for x in ('sl','tp1','tp2'))
    dist=sg*(quote-sl)
    if not .0025<=dist/quote<=.03 or not sg*(t2-t1)>0 or sg*(t1-quote)<=0:return None
    rr,unit=net_rr_and_risk(quote,sl,t1,t2,side,fee,slip)
    if rr<p.min_rr or unit<=0:return None
    qty=min(risk_budget/unit,margin*20/quote)
    if qty<=0:return None
    return dict(candidate,entry=quote,rr=rr,qty=qty,risk=qty*unit,stop=sl)
