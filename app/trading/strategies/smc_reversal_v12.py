"""SMC Reversal Hunter V1.2 offline research. No execution or council wiring."""
from dataclasses import dataclass
from bisect import bisect_left,bisect_right
from functools import lru_cache
from math import isfinite
from .smc_reversal_v11 import Bar, _atr, _tr, _pivots, _bias, _zones, _pattern, _quality, _closed

MODE="OFFLINE_RESEARCH_ONLY"

@dataclass(frozen=True)
class SetupConfig:
    name:str="BALANCED"
    context:str="support" # support = >=1 H1/M15 Dow aligned, no dual opposition
    fib_min:float=.382
    fib_max:float=.786
    displacement:float=.50
    micro:bool=True
    break_bars:int=9
    retest_bars:int=16
    micro_bars:int=3

@dataclass(frozen=True)
class RiskConfig:
    name:str="BALANCED"
    floor_atr:float=3.0
    max_atr:float=5.0
    cost_cap:float=.25
    rr:float=1.35
    min_quality:int=0
    buffer_atr:float=.15
    risk_fraction:float=.0025
    room_mode:str="all" # all, structural, macro

def _prefix_atr(bars,n=14):
    out=[None]*len(bars); tr=_tr(bars)
    if len(tr)<n:return out
    a=sum(tr[:n])/n
    out[n]=a or None
    for j,v in enumerate(tr[n:],n+1):
        a=((n-1)*a+v)/n
        out[j]=a or None
    return out

def _reversal(prev,b,side,atr):
    # Body/reclaim alternate to pin/engulf; directional close near candle edge.
    span=b.h-b.l
    sign=1 if side=="LONG" else -1
    edge=(b.c-b.l)/span if side=="LONG" and span else (b.h-b.c)/span if span else 0
    return _pattern(prev,b,side) or (atr and sign*(b.c-b.o)>=.30*atr and edge>=.65)

def _bias_ok(h1,m15,side,mode):
    opposite="SHORT" if side=="LONG" else "LONG"
    if h1==m15==opposite:return False
    if mode=="support":return side in (h1,m15)
    if mode=="no_dual_opposition":return True
    raise ValueError("unknown context mode")

def scan(m5,m15,h1,h4,*,start,asof,config=SetupConfig()):
    """Emit structural plans only on confirmed M5 closes. All HTF/pivot reads
    are causal. History arrays contain UTC close times (not open times).
    Inputs and output never hit an exchange or runtime. start/asof are UTC seconds.
    """
    if not (0<config.fib_min<config.fib_max<1 and config.displacement>=0
         and config.break_bars>0 and config.retest_bars>0 and config.micro_bars>0
         and config.context in ("support","no_dual_opposition")):
        raise ValueError("bad setup config")
    m5,m15,h1,h4=(_closed(x,asof) for x in (m5,m15,h1,h4))
    if min(len(m5),len(m15),len(h1),len(h4))<40:return []
    t5=[b.t for b in m5]; ts=[[b.t for b in x] for x in (m15,h1,h4)]
    ph,pl=_pivots(m5); hc=[x[2] for x in ph];lc=[x[2] for x in pl]
    atr=_prefix_atr(m5)
    # Exact 50-bar gap guard computed incrementally; no synthetic bars.
    gaps=[0]*len(m5)
    for i in range(1,len(m5)):gaps[i]=gaps[i-1]+int(m5[i].t-m5[i-1].t!=300)
    @lru_cache(maxsize=None)
    def ht(which,n):
        seq=(m15,h1,h4)[which][:n]
        if not seq:return "NEUTRAL",[]
        return _bias(seq),_zones(seq) if which>0 else []
    @lru_cache(maxsize=None)
    def context(s,side):
        b=m5[s]; idx=[bisect_right(t,b.t) for t in ts]
        if min(idx)<40:return None
        # Only a recently closed HTF input; H4 is zone, not directional gate.
        if any(b.t-ts[k][n-1]>=2*d for k,(n,d) in enumerate(zip(idx,(900,3600,14400)))):return None
        b15,_=ht(0,idx[0]);b1,z1=ht(1,idx[1]);b4,z4=ht(2,idx[2])
        if not _bias_ok(b1,b15,side,config.context):return None
        # actual overlap or proximity within 0.20 M5 ATR; no unbounded search.
        tol=.20*(atr[s-1] or 0)
        hits=[z for z in z1+z4 if z.side==side and b.l<=z.high+tol and b.h>=z.low-tol]
        if not hits:return None
        zone=max(hits,key=lambda z:(z.kind in ("FVG","OB"),z.born))
        return zone,b1,b15,b4
    plans=[]
    for s in range(max(50,bisect_left(t5,start)-config.break_bars-config.retest_bars),len(m5)-2):
        if not atr[s-1] or gaps[s]-gaps[s-49]>0:continue
        a=bisect_left(hc,s)-1;b=bisect_left(lc,s)-1
        if min(a,b)<0:continue
        sweep=m5[s]
        for side in ("LONG","SHORT"):
            long=side=="LONG";sign=1 if long else -1
            lev,opp=(pl[b],ph[a]) if long else (ph[a],pl[b])
            if max(s-lev[0],s-opp[0])>45:continue
            p,neck=lev[1],opp[1]
            if not (sweep.l<p<sweep.c if long else sweep.h>p>sweep.c):continue
            ext=sweep.l if long else sweep.h
            initial=abs(ext-p)<=.35*atr[s-1] or _reversal(m5[s-1],sweep,side,atr[s-1])
            br=None
            for j in range(s+1,min(len(m5),s+config.break_bars+1)):
                x=m5[j]
                if gaps[j]!=gaps[s] or (x.l<ext if long else x.h>ext):break
                if j<=s+3:initial=initial or _reversal(m5[j-1],x,side,atr[j-1])
                cross=m5[j-1].c<=neck<x.c if long else m5[j-1].c>=neck>x.c
                if cross:
                    if initial and atr[j-1] and sign*(x.c-x.o)>=config.displacement*atr[j-1]:br=j
                    break
            if br is None:continue
            ctx=context(s,side)
            if ctx is None:continue
            zone,b1,b15,b4=ctx
            imp=m5[br].h if long else m5[br].l
            rejection=None; fib=None; frozen=False
            for j in range(br+1,min(len(m5),br+config.retest_bars+1)):
                x=m5[j]
                if gaps[j]!=gaps[s] or (x.l<=ext if long else x.h>=ext):break
                # Extend impulse before first touch only. If both extension and
                # retrace possible in one candle, conservatively wait; no order.
                if not frozen and (x.h>imp if long else x.l<imp):
                    imp=x.h if long else x.l
                    continue
                span=abs(imp-ext)
                if span<=0:break
                fs=[imp-sign*span*f for f in (config.fib_min,config.fib_max)]
                lo,hi=min(fs),max(fs)
                if x.c<lo if long else x.c>hi:break
                if x.l<=hi and x.h>=lo:frozen=True
                if rejection is None:
                    if x.l<=hi and x.h>=lo and _reversal(m5[j-1],x,side,atr[j-1]):
                        rejection=j;fib=(lo,hi)
                        if config.micro:continue
                        trigger="RETEST_CLOSE"
                    else:continue
                else:
                    if j-rejection>config.micro_bars:break
                    if not (x.c>m5[rejection].h if long else x.c<m5[rejection].l):continue
                    trigger="MICRO_BOS"
                # Never chase beyond impulse + a small ATR tolerance.
                if sign*(x.c-imp)>.15*(atr[j] or 0):break
                if x.t<start or not atr[j]:break
                idx=[bisect_right(t,x.t) for t in ts]
                if any(x.t-ts[k][n-1]>=2*d for k,(n,d) in enumerate(zip(idx,(900,3600,14400)))):break
                lb15,_=ht(0,idx[0]);lb1,z1=ht(1,idx[1]);_,z4=ht(2,idx[2])
                if not _bias_ok(lb1,lb15,side,config.context):break
                # Verify sweep zone hasn't closed through outer edge on its
                # originating higher TF. Since zone identity may age out, check
                # actual higher closes from birth through decision.
                # Zone chosen from one HTF; conservatively check either current
                # matching active interval, or if no match block.
                if not any(z.side==side and z.kind==zone.kind and z.born==zone.born for z in z1+z4):break
                q=_quality(m15[:idx[0]],m5[max(0,j-50):j+1])
                shock=any(atr[k-1] and max(m5[k].h-m5[k].l,abs(m5[k].h-m5[k-1].c),abs(m5[k].l-m5[k-1].c))>3*atr[k-1]
                          for k in range(max(1,j-2),j+1))
                opposing=[(z.low,z.high) for z in z1+z4 if z.side!=side]
                h1major=[(z.low,z.high) for z in z1 if z.side!=side and z.kind in ("SWING","OB")]
                h4major=[(z.low,z.high) for z in z4 if z.side!=side and z.kind in ("SWING","OB")]
                plans.append(dict(mode=MODE,side=side,asof=x.t,setup_id=f"{side}:{sweep.t}",entry=x.c,
                    extreme=ext,atr=atr[j],fib=fib,zone=zone.kind,zone_bounds=(zone.low,zone.high),
                    h1=b1,m15=b15,h4=b4,trigger=trigger,quality=q,shock=shock,opposing=opposing,h1major=h1major,h4major=h4major))
                break
    # Multiple sweeps on identical close: latest same-direction; opposing setups abstain.
    by={}
    for p in plans:by.setdefault(p["asof"],[]).append(p)
    return [max(ps,key=lambda x:int(x["setup_id"].split(":")[1])) for _,ps in sorted(by.items()) if len({p["side"] for p in ps})==1]

def price_plan(p,c,*,entry,cost_price,market_shock=False):
    """Hypothetical risk plan, not a fill. At actual simulated open recalc."""
    if not (0<c.floor_atr<=c.max_atr<=6 and 0<c.rr and 0<c.cost_cap<1
            and 0<=c.min_quality<=3 and 0<c.risk_fraction<=.01 and c.room_mode in ("all","structural","macro")):
        raise ValueError("bad risk config")
    if market_shock is not False or p["shock"]:return "SHOCK",None
    if p["quality"]["score"]<c.min_quality:return "QUALITY",None
    if cost_price is None or not isfinite(cost_price) or cost_price<0:return "COST_UNKNOWN",None
    a=p["atr"];sgn=1 if p["side"]=="LONG" else -1
    if sgn*(entry-p["extreme"])<=0:return "SWEEP_INVALIDATED",None
    structural=sgn*(entry-p["extreme"])+c.buffer_atr*a
    if structural<=0:return "INVALID_STOP",None
    risk=max(structural,c.floor_atr*a)
    if risk>c.max_atr*a:return "STOP_TOO_WIDE",None
    sl=entry-sgn*risk;tp=entry+sgn*c.rr*risk
    if min(sl,tp)<=0:return "PRICE_INVALID",None
    if cost_price/risk>c.cost_cap:return "COST",None
    def obstruct(levels,target):
        return any((entry<lo<target or lo<=entry<=hi) if sgn==1 else (target<hi<entry or lo<=entry<=hi) for lo,hi in levels)
    if c.room_mode=="all":
        blocked=obstruct(p["opposing"],tp)
    elif c.room_mode=="structural":
        blocked=obstruct(p["h1major"]+p["h4major"],tp)
    else:
        # Full target room for H4 structure; H1 structure is an immediate
        # (<0.5R) veto, not a veto for the entire target. FVG is soft context.
        blocked=obstruct(p["h4major"],tp) or obstruct(p["h1major"],entry+sgn*.5*risk)
    if blocked:return "ROOM",None
    return "PASS",dict(entry=entry,sl=sl,tp=tp,risk=risk,cost_r=cost_price/risk,rr=c.rr)

