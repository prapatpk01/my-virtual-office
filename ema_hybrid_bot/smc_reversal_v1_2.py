# Export from prapatpk01/my-virtual-office, commit 16b11752749883d277338bc0c26466727640a2ad
# Source: app/trading/strategies/smc_reversal_v12.py
# Source: app/trading/strategies/smc_reversal_v11.py
# Sentinel V5.3 profile values also sourced from sentinel_v53_runtime.py.
# Use scan_sentinel and price_plan_sentinel for those specific settings.
"""SMC Reversal Hunter V1.2 offline research. No execution or council wiring."""
from dataclasses import dataclass
from bisect import bisect_left,bisect_right
from functools import lru_cache
from math import isfinite
# Inlined original V1.1 candle/structure helpers.
from math import log10
@dataclass(frozen=True)
class Bar:
    t: int
    o: float
    h: float
    l: float
    c: float
    v: float | None = None


@dataclass(frozen=True)
class Zone:
    side: str
    low: float
    high: float
    born: int
    kind: str


def _closed(bars, asof):
    """Reject malformed/unsorted history; drop bars closing after cutoff."""
    out = [b for b in bars if b.t <= asof]
    last = None
    for b in out:
        if (last is not None and b.t <= last) or not all(
            isfinite(x) and x > 0 for x in (b.o,b.h,b.l,b.c)
        ) or b.l > min(b.o,b.c) or b.h < max(b.o,b.c):
            raise ValueError("invalid candle history")
        if b.v is not None and (not isfinite(b.v) or b.v < 0):
            raise ValueError("invalid volume")
        last = b.t
    return out


def _tr(bars):
    return [max(b.h-b.l,abs(b.h-a.c),abs(b.l-a.c)) for a,b in zip(bars,bars[1:])]


def _atr(bars,n=14):
    tr = _tr(bars)
    if len(tr)<n:
        return None
    a=sum(tr[:n])/n
    for x in tr[n:]:
        a=(a*(n-1)+x)/n
    return a if a>0 else None


def _pivots(bars, k=2):
    """A pivot first becomes visible k bars AFTER its center."""
    highs, lows = [], []
    for i in range(k,len(bars)-k):
        b=bars[i]
        neighbours=bars[i-k:i]+bars[i+1:i+k+1]
        if all(b.h>x.h for x in neighbours):
            highs.append((i,b.h,i+k))
        if all(b.l<x.l for x in neighbours):
            lows.append((i,b.l,i+k))
    return highs,lows


def _bias(bars):
    h,l=_pivots(bars)
    if len(h)<2 or len(l)<2:
        return "NEUTRAL"
    if h[-1][1]>h[-2][1] and l[-1][1]>l[-2][1]:
        return "LONG"
    if h[-1][1]<h[-2][1] and l[-1][1]<l[-2][1]:
        return "SHORT"
    return "NEUTRAL"


def _zones(bars):
    """Mechanical SMC proxies: confirmed swing zones, FVG, BOS order block.
    No zone is visible before its confirming bar closes. Invalidate by close.
    """
    bars=bars[-150:]
    a=_atr(bars)
    if a is None:
        return []
    highs,lows=_pivots(bars)
    zones=[]
    for i,p,confirmed in highs:
        width=_atr(bars[:confirmed+1])
        if width: zones.append(Zone("SHORT",p-.20*width,p+.05*width,bars[confirmed].t,"SWING"))
    for i,p,confirmed in lows:
        width=_atr(bars[:confirmed+1])
        if width: zones.append(Zone("LONG",p-.05*width,p+.20*width,bars[confirmed].t,"SWING"))
    for i in range(2,len(bars)):
        b=bars[i]; pre=bars[i-2]
        if b.l>pre.h:
            zones.append(Zone("LONG",pre.h,b.l,b.t,"FVG"))
        if b.h<pre.l:
            zones.append(Zone("SHORT",b.h,pre.l,b.t,"FVG"))
        h=[p for _,p,j in highs if j<i]
        l=[p for _,p,j in lows if j<i]
        side=("LONG" if h and bars[i-1].c<=h[-1]<b.c else
              "SHORT" if l and bars[i-1].c>=l[-1]>b.c else None)
        prior_atr=_atr(bars[:i])
        if not side or prior_atr is None or abs(b.c-b.o)<.8*prior_atr:
            continue
        for x in reversed(bars[max(0,i-5):i]):
            if (side=="LONG" and x.c<x.o) or (side=="SHORT" and x.c>x.o):
                zones.append(Zone(side,x.l,x.h,b.t,"OB"))
                break
    return [z for z in zones if not any(
        (b.c<z.low if z.side=="LONG" else b.c>z.high)
        for b in bars if b.t>z.born)]


def _pattern(prev, b, side):
    body=abs(b.c-b.o)
    span=b.h-b.l
    if span<=0: return False
    if side=="LONG":
        pin=(min(b.c,b.o)-b.l)>=max(2*body,.45*span) and b.c>=b.l+.60*span
        engulf=prev.c<prev.o and b.c>b.o and b.o<=prev.c and b.c>=prev.o
    else:
        pin=(b.h-max(b.c,b.o))>=max(2*body,.45*span) and b.c<=b.h-.60*span
        engulf=prev.c>prev.o and b.c<b.o and b.o>=prev.c and b.c<=prev.o
    return pin or engulf


def _quality(m15, m5):
    """Soft quality only; unavailable volume does not invent a reading."""
    tr=_tr(m15); adx=chop=rvol=None
    if len(tr)>=27:
        pos=[]; neg=[]
        for a,b in zip(m15,m15[1:]):
            up=b.h-a.h; dn=a.l-b.l
            pos.append(up if up>max(dn,0) else 0)
            neg.append(dn if dn>max(up,0) else 0)
        st=sum(tr[:14]); sp=sum(pos[:14]); sn=sum(neg[:14]); dx=[]
        for i in range(13,len(tr)):
            if i>13:
                st=st-st/14+tr[i]; sp=sp-sp/14+pos[i]; sn=sn-sn/14+neg[i]
            dx.append(100*abs(sp-sn)/(sp+sn) if sp+sn>0 and st>0 else 0)
        adx=sum(dx[:14])/14
        for x in dx[14:]: adx=(13*adx+x)/14
    if len(tr)>=14:
        span=max(x.h for x in m15[-14:])-min(x.l for x in m15[-14:])
        if span>0 and sum(tr[-14:])>0:
            chop=100*log10(sum(tr[-14:])/span)/log10(14)
    if len(m5)>=21 and all(b.v is not None for b in m5[-21:]):
        avg=sum(b.v for b in m5[-21:-1])/20
        if avg>0: rvol=m5[-1].v/avg
    return {"adx":adx,"chop":chop,"rvol":rvol,
            "score":int(adx is not None and adx>=18)+int(chop is not None and chop<=60)+int(rvol is not None and rvol>=1.2)}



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

def scan(m5,m15,h1,h4,*,start,asof,config=SetupConfig(),trace=None):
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
    def mark(stage,side):
        if trace is not None:
            trace[stage]=side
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
            mark("sweep",side)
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
            mark("displaced_break",side)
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
                        mark("retest",side)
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



# Frozen profiles used by Sentinel V5.3, copied from sentinel_v53_runtime.py.
HSET = SetupConfig("BALANCED_RETEST","support",.382,.786,.50,False,9,16,3)
HRISK = RiskConfig("MACRO_BAL",3.,5.,.25,1.35,0,room_mode="macro")

def scan_sentinel(m5, m15, h1, h4, *, start, asof, trace=None):
    """Use the deployed Sentinel V5.3 setup profile; times are UTC close seconds."""
    return scan(m5,m15,h1,h4,start=start,asof=asof,config=HSET,trace=trace)

def price_plan_sentinel(p, *, entry, cost_price, market_shock=False):
    """Use the deployed Sentinel V5.3 risk profile."""
    return price_plan(p,HRISK,entry=entry,cost_price=cost_price,market_shock=market_shock)
