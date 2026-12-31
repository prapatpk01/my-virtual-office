"""Emergency Council on closed candles only. V2 hard gates remain authoritative.
No exchange access, no new voters, no order methods. Reconstruct mode after restart.
"""
from dataclasses import dataclass, replace
from statistics import median
import math
from . import aegis, aegis_v21, adaptive_council as council

@dataclass(frozen=True)
class Emergency:
    mode: str = "NORMAL"
    reason: str = "STABLE"
    score: int = 0
    direction: str = "NONE"
    until: int = 0

    @property
    def elevated(self):
        return self.mode != "NORMAL"

def aggregate(rows, period, bar):
    """Only complete contiguous groups; reject gaps and unfinished groups."""
    groups={}
    for r in rows:
        t=int(r[0]); start=t//period*period
        if start+period<=bar:groups.setdefault(start,[]).append(r)
    out=[]
    for start,g in groups.items():
        if len(g)!=period//300 or any(int(r[0])!=start+300*i for i,r in enumerate(g)):continue
        out.append((start,g[0][1],max(r[2] for r in g),min(r[3] for r in g),g[-1][4],sum(r[5] for r in g)))
    return out

def reversal(rows,bar,shock):
    if bar%900 or not shock.fresh or shock.score<40 or shock.displacement_ratio<1.25:return "NONE"
    m=aggregate(rows[-60:],900,bar)
    if len(m)<13 or any(b[0]-a[0]!=900 for a,b in zip(m[-13:-1],m[-12:])):return "NONE"
    prior=m[-7:-1];old=m[-13:-7];last=m[-1]
    if last[4]>max(r[2] for r in prior) and prior[-1][4]<old[0][4] and shock.direction=="LONG":return "LONG"
    if last[4]<min(r[3] for r in prior) and prior[-1][4]>old[0][4] and shock.direction=="SHORT":return "SHORT"
    return "NONE"

def detect(closed, now, *, preview=None, previous=None):
    """Critical 15m, then two stable M5 bars; elevated holds for two stable bars.
    Five prior bars are sufficient to reconstruct maximal remaining cooldown.
    Invalid data cannot create a false recovery.
    """
    try:
        rows=[aegis.candle(r) for r in closed[-420:]]
        if not rows:return Emergency("ELEVATED","DATA_UNAVAILABLE")
        bar=int(rows[-1][0]+300)
        if not 0<=now-bar<300:return Emergency("ELEVATED","STALE_M5")
        signals=[]
        for k in range(5,-1,-1):
            seq=rows[:-k] if k else rows
            if not seq:continue
            t=int(seq[-1][0]+300)
            sh=aegis.inspect_m5(seq,t)
            p=preview if k==0 and preview is not None else (previous(k) if previous else aegis_v21.inspect_adaptive(seq,t))
            if not sh.fresh:
                signals.append((t,"ELEVATED","DATA_UNAVAILABLE",0,"NONE",t+600));continue
            rv=reversal(seq,t,sh)
            if sh.critical:
                signals.append((t,"CRITICAL","MARKET_SHOCK",sh.score,sh.direction,t+900))
            elif sh.score>=60 or p.wick_watch or rv!="NONE":
                why="WICK_SPIKE" if p.wick_watch else "M15_REVERSAL" if rv!="NONE" else "ELEVATED_SHOCK"
                signals.append((t,"ELEVATED",why,sh.score,rv if rv!="NONE" else sh.direction,t+600))
        # Maintain heightened watch for two stable bars after hard critical cooldown.
        critical=[x for x in signals if x[1]=="CRITICAL" and bar<x[5]]
        if critical:
            t,mode,why,score,direction,until=max(critical,key=lambda x:x[0])
            return Emergency(mode,why,score,direction,until)
        active=[x for x in signals if bar < x[5]+(600 if x[1]=="CRITICAL" else 0)]
        if active:
            t,mode,why,score,direction,until=max(active,key=lambda x:x[0])
            return Emergency("ELEVATED","SHOCK_RECOVERY" if mode=="CRITICAL" else why,score,direction,until+(600 if mode=="CRITICAL" else 0))
        return Emergency()
    except (ValueError,TypeError,IndexError,KeyError,AttributeError,OverflowError):
        return Emergency("ELEVATED","INVALID_DATA")

def ema(vals,n):
    v=sum(vals[:n])/n
    for x in vals[n:]:v+=(x-v)*2/(n+1)
    return v

def evidence(closed,bar):
    """Independent extra tests evaluated from completed M15/H1/M5 candles.
    Shared raw data, distinct family-specific rule; no future bars.
    """
    try:
        rows=[aegis.candle(r) for r in closed[-420:]]
        if not rows or rows[-1][0]+300!=bar or any(not all(math.isfinite(x) for x in r) or not 0<r[3]<=min(r[1],r[4])<=max(r[1],r[4])<=r[2] or r[5]<0 for r in rows):return {}
        m=aggregate(rows,900,bar);h=aggregate(rows,3600,bar)
        if len(m)<40 or len(h)<22 or m[-1][0]+900!=bar//900*900 or h[-1][0]+3600!=bar//3600*3600:return {}
        if any(b[0]-a[0]!=900 for a,b in zip(m[-40:],m[-39:])) or any(b[0]-a[0]!=3600 for a,b in zip(h[-22:],h[-21:])) or any(b[0]-a[0]!=300 for a,b in zip(rows[-21:],rows[-20:])):return {}
        mc=[x[4] for x in m[-25:]];hc=[x[4] for x in h[-22:]]
        prev=rows[-21:-1];vl=median(x[5] for x in prev)
        rvol=rows[-1][5]/vl if vl>0 else 0.
        mroc=mc[-1]/mc[-4]-1
        micro=rows[-1][4]-rows[-4][4]
        # 14-period directional movement / true range, Wilder-style smoothing.
        tr=[];plus=[];minus=[]
        for a,b in zip(m[-40:-1],m[-39:]):
            tr.append(max(b[2]-b[3],abs(b[2]-a[4]),abs(b[3]-a[4])))
            u=b[2]-a[2];d=a[3]-b[3]
            plus.append(u if u>max(d,0) else 0.)
            minus.append(d if d>max(u,0) else 0.)
        at=sum(tr[:14]);dp=sum(plus[:14]);dm=sum(minus[:14]);dxs=[]
        for j in range(13,len(tr)):
            if j>13:
                at=at-at/14+tr[j];dp=dp-dp/14+plus[j];dm=dm-dm/14+minus[j]
            dxs.append(100*abs(dp-dm)/(dp+dm) if at>0 and dp+dm>0 else 0.)
        adx=sum(dxs[:14])/14
        for x in dxs[14:]:adx=(13*adx+x)/14
        out={}
        for side,sg in (("LONG",1),("SHORT",-1)):
            h_bias=sg*(hc[-1]-ema(hc,21))>0
            h_slope=sg*(ema(hc,9)-ema(hc[:-1],9))>0
            structure=(m[-1][4]>max(x[2] for x in m[-7:-1]) or (m[-1][3]>min(x[3] for x in m[-7:-1]) and mc[-1]>mc[-3])) if sg==1 else (m[-1][4]<min(x[3] for x in m[-7:-1]) or (m[-1][2]<max(x[2] for x in m[-7:-1]) and mc[-1]<mc[-3]))
            mom=sg*mroc>0; aligned=sg*micro>0
            out[side]={"SIMPLE":h_bias and sg*(ema(mc,9)-ema(mc,21))>0 and mom,
                       "SK":h_bias and h_slope and mom and (rvol>=1.10 or adx>=25),
                       "SMC92":h_bias and structure and aligned,
                       "SMC84":h_bias and structure and mom and (adx>=20 or rvol>=1.20)}
        return out
    except (ValueError,TypeError,IndexError,KeyError,AttributeError,OverflowError,ZeroDivisionError):return {}

def entry(opinions,emergency,checks,*,aegis_block=False):
    normal=council.entry(opinions,require_independent=False,aegis_block=aegis_block)
    if normal.action!="PASS" or not emergency.elevated:return normal
    if emergency.mode=="CRITICAL":return replace(normal,action="VETO",reason="EMERGENCY_CRITICAL")
    supported=[o for o in opinions if o.fresh and o.side==normal.side and checks.get(o.side,{}).get(o.family,False)]
    n=len(supported);ind=len({o.family for o in supported})
    required=3 if len(opinions)==5 else 2
    if n<required or ind<required or normal.origin not in {o.version for o in supported}:
        return replace(normal,action="WATCH",reason="EMERGENCY_WAIT_CONFIRMATION",support=n,independent=ind)
    return replace(normal,reason="EMERGENCY_CONFIRMED_3_OF_5" if required==3 else "EMERGENCY_CONFIRMED_2_OF_3",support=n,independent=ind)

def review_opinions(opinions,emergency,checks):
    """Normal votes remain original. In emergency weak votes may strengthen only
    on fresh extra evidence; strong opposite votes need corroboration.
    Candidate flag must not bypass emergency verification.
    """
    if not emergency.elevated or not checks:return opinions
    return [replace(o,strong=bool(o.fresh and checks.get(o.side,{}).get(o.family,False)),candidate=False) for o in council.validated(opinions)]
