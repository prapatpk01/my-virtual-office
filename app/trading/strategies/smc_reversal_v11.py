"""SMC Reversal Hunter 1.1: offline research only; no orders, alerts or votes.
Candle timestamps are UTC close times in integer seconds, not CCXT open times.
"""
from dataclasses import dataclass
from math import isfinite, log10

VERSION = "1.1"
MODE = "OFFLINE_RESEARCH_ONLY"

@dataclass(frozen=True)
class Bar:
    t: int
    o: float
    h: float
    l: float
    c: float
    v: float | None = None

@dataclass(frozen=True)
class Config:
    fib_min: float = .50
    fib_max: float = .786
    reward: float = 1.35
    displacement_atr: float = .80
    stop_buffer_atr: float = .15
    max_cost_r: float = .15
    risk_fraction: float = .0025  # sizing metadata only
    retest_bars: int = 12
    break_bars: int = 6
    micro_bars: int = 3
    min_quality: int = 0
    require_micro_bos: bool = True
    # Optional baseline V1.0 ablation: disable displacement and micro-BOS,
    # leaving the remaining rules and execution assumptions identical.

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

def _context(h1,h4,at,side,bar):
    h1=[x for x in h1 if x.t<=at]; h4=[x for x in h4 if x.t<=at]
    if _bias(h4)!=side:
        return None
    zh=_zones(h1)+_zones(h4)
    hi,lo=_pivots(h4)
    if not hi or not lo: return None
    midpoint=(hi[-1][1]+lo[-1][1])/2
    if (side=="LONG" and bar.l>midpoint) or (side=="SHORT" and bar.h<midpoint):
        return None
    hits=[z for z in zh if z.side==side and bar.l<=z.high and bar.h>=z.low]
    return max(hits,key=lambda z:(z.kind in ("FVG","OB"),z.born)) if hits else None

def evaluate(m5,m15,h1,h4,*,asof,round_trip_cost_price,market_shock,config=Config()):
    """Returns a hypothetical plan on a NEW closed-bar confirmation only.
    Caller must supply cost per unit of instrument price (fees+spread+slippage)
    and explicit market shock state; never places a trade. For historical tests,
    call on each close and simulate fills no earlier than the next bar.
    """
    if (not 0<config.fib_min<config.fib_max<1 or config.reward<=0
        or not 0<=config.max_cost_r<1 or config.displacement_atr<0
        or config.stop_buffer_atr<0 or config.retest_bars<1
        or config.break_bars<1 or config.micro_bars<1 or not 0<=config.min_quality<=3
        or not 0<config.risk_fraction<=.01):
        raise ValueError("invalid config")
    def wait(reason,**extra):
        return {"mode":MODE,"status":"WAIT","reason":reason,**extra}
    if market_shock is not False:
        return wait("MARKET_SHOCK_OR_UNKNOWN")
    if round_trip_cost_price is None or not isfinite(round_trip_cost_price) or round_trip_cost_price<0:
        return wait("COST_UNKNOWN")
    m5=_closed(m5,asof)
    if not m5: return wait("WARMUP")
    m15,h1,h4=(_closed(x,m5[-1].t) for x in (m15,h1,h4))
    if len(m5)<50 or len(h1)<40 or len(h4)<40 or len(m15)<28:
        return wait("WARMUP")
    if asof-m5[-1].t>=300 or any(asof-x[-1].t>=2*d for x,d in ((m15,900),(h1,3600),(h4,14400))):
        return wait("STALE_FEED")
    if any(b.t-a.t!=300 for a,b in zip(m5[-50:],m5[-49:])):
        return wait("M5_GAP")
    end=len(m5)-1
    q=_quality(m15,m5)
    if q["score"]<config.min_quality:
        return wait("QUALITY",quality=q)
    candidates=[]
    for s in range(max(15,end-config.break_bars-config.retest_bars),end-2):
        sweep=m5[s]; ph,pl=_pivots(m5[:s])
        for side in ("LONG","SHORT"):
            levels=pl if side=="LONG" else ph
            oppos=ph if side=="LONG" else pl
            if not levels or not oppos: continue
            p=levels[-1][1]; neckline=oppos[-1][1]
            if s-levels[-1][0]>40 or s-oppos[-1][0]>40: continue
            if not (sweep.l<p<sweep.c if side=="LONG" else sweep.h>p>sweep.c): continue
            zone=_context(h1,h4,sweep.t,side,sweep)
            if not zone: continue
            extreme=sweep.l if side=="LONG" else sweep.h
            atr=_atr(m5[:s])
            if atr is None: continue
            # Pattern: pin/engulf around sweep, or nearly equal swept double bottom/top.
            double=abs(extreme-p)<=.25*atr
            broke=None; pattern=double or _pattern(m5[s-1],sweep,side)
            for j in range(s+1,min(end,s+config.break_bars)+1):
                b=m5[j]
                if (b.l<extreme if side=="LONG" else b.h>extreme): break
                if j<=s+2: pattern=pattern or _pattern(m5[j-1],b,side)
                crossed=(m5[j-1].c<=neckline<b.c if side=="LONG" else m5[j-1].c>=neckline>b.c)
                if crossed:
                    preatr=_atr(m5[:j])
                    if pattern and preatr and (b.c-b.o if side=="LONG" else b.o-b.c)>=config.displacement_atr*preatr:
                        broke=j
                    break
            if broke is None or end-broke>config.retest_bars: continue
            impulse=m5[broke].h if side=="LONG" else m5[broke].l
            span=abs(impulse-extreme)
            if span<=0: continue
            f=[impulse-span*x if side=="LONG" else impulse+span*x for x in (config.fib_min,config.fib_max)]
            fiblo,fibhi=min(f),max(f)
            rejection=None
            for j in range(broke+1,end+1):
                b=m5[j]
                if (b.l<=extreme or b.c<fiblo if side=="LONG" else b.h>=extreme or b.c>fibhi):
                    break
                if rejection is None and (b.h>impulse if side=="LONG" else b.l<impulse):
                    break  # freeze impulse; don't chase a new extension
                if rejection is None:
                    if b.l<=fibhi and b.h>=fiblo and _pattern(m5[j-1],b,side):
                        rejection=j
                        if not config.require_micro_bos:
                            if j==end and (b.c<=impulse if side=="LONG" else b.c>=impulse):
                                candidates.append((s,side,zone,extreme,fiblo,fibhi,q))
                            break
                elif j-rejection>config.micro_bars:
                    break
                elif (b.c>m5[rejection].h if side=="LONG" else b.c<m5[rejection].l):
                    if j==end and (b.c<=impulse if side=="LONG" else b.c>=impulse):
                        candidates.append((s,side,zone,extreme,fiblo,fibhi,q))
                    break
    if not candidates: return wait("NO_FRESH_SETUP",quality=q)
    if len({x[1] for x in candidates})!=1: return wait("OPPOSING_SETUPS",quality=q)
    s,side,zone,extreme,flo,fhi,q=max(candidates,key=lambda x:x[0])
    entry=m5[-1].c
    atr=_atr(m5)
    if atr is None: return wait("ATR_INVALID")
    sign=1 if side=="LONG" else -1
    sl=extreme-sign*config.stop_buffer_atr*atr
    risk=sign*(entry-sl)
    if risk<=0 or sl<=0: return wait("INVALID_STOP")
    cost_r=round_trip_cost_price/risk
    if cost_r>config.max_cost_r: return wait("COST_BLOCK",cost_r=cost_r)
    tp=entry+sign*config.reward*risk
    if tp<=0:return wait("INVALID_TARGET")
    opposing=[z for z in _zones(h1)+_zones(h4) if z.side!=side]
    if any((entry<z.low<tp or z.low<=entry<=z.high) if side=="LONG" else
           (tp<z.high<entry or z.low<=entry<=z.high) for z in opposing):
        return wait("ROOM_BLOCK")
    return {"mode":MODE,"status":"RESEARCH_CANDIDATE","side":side,
            "asof":m5[-1].t,"setup_id":f"{side}:{m5[s].t}",
            "reference_entry":entry,"sl":sl,"tp":tp,"gross_rr":config.reward,
            "cost_r":cost_r,"risk_fraction_metadata":config.risk_fraction,
            "fib_low":flo,"fib_high":fhi,"zone":zone.kind,
            "smc_confluence":zone.kind in ("FVG","OB"),"quality":q}

