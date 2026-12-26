"""Data quality and Adaptive Shield primitives. No order or API credential access."""
from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
from datetime import datetime,timezone
import math
from statistics import median
import time
from urllib.error import HTTPError
from trading import aegis

@dataclass(frozen=True)
class AdaptiveShock:
    shock: aegis.Shock
    available: bool = False
    short_tr: float = 0.
    day_tr: float = 0.
    floor_tr: float = 0.
    wick_watch: bool = False
    reason: str = "WARMUP_24H"

def inspect_adaptive(closed, now):
    """V2 score with a causal floor from 288 prior M5 true ranges.
    Missing 24h data => shadow unavailable, V2 remains authoritative.
    Wick watch is independent of direction and never an automatic exit.
    """
    old = aegis.inspect_m5(closed, now)
    if not old.fresh:
        return AdaptiveShock(old, reason=old.reason)
    try:
        rows = [aegis.candle(c) for c in closed[-290:]]
        if len(rows) != 290:
            return AdaptiveShock(old)
        if any(not all(math.isfinite(v) for v in r) or not (0 < r[3] <= min(r[1],r[4]) <= max(r[1],r[4]) <= r[2]) or r[5]<0 for r in rows):
            return AdaptiveShock(old,reason="INVALID_24H")
        if any(abs(b[0]-a[0]-aegis.BAR)>1 for a,b in zip(rows,rows[1:])):
            return AdaptiveShock(old,reason="GAP_24H")
        base=rows[:-1]
        tr=[max(r[2]-r[3],abs(r[2]-p[4]),abs(r[3]-p[4])) for p,r in zip(base,base[1:])]
        short=median(tr[-23:])
        day=median(tr)
        floor=max(short,.5*day)
        if short<=0 or floor<=0:
            return AdaptiveShock(old,reason="FLAT_24H")
        t,o,h,l,c,v=rows[-1];prev=base[-1][4]
        vol=median(r[5] for r in base[-24:])
        span=max(h-l,abs(h-prev),abs(l-prev))
        wick=vol>0 and span/floor>=4 and v/vol>=2 and abs(c-prev)/short<=.5
        return AdaptiveShock(aegis.inspect_m5(closed,now,baseline_floor=floor),True,short,day,floor,wick,"READY")
    except (ValueError,TypeError,IndexError,KeyError,AttributeError,OverflowError):
        return AdaptiveShock(old,reason="INVALID_24H")

def adaptive_cooldown(closed,now):
    until=0.
    for k in range(3):
        rows=closed if k==0 else closed[:-k]
        if not rows:continue
        try:end=aegis.candle(rows[-1])[0]+aegis.BAR
        except (ValueError,TypeError,IndexError,KeyError,AttributeError,OverflowError):continue
        if 0<=now-end<aegis.SHOCK_COOLDOWN_SECONDS:
            value=inspect_adaptive(rows,end)
            if value.shock.critical:
                until=max(until,end+aegis.SHOCK_COOLDOWN_SECONDS)
    return until

def adaptive_shield(value,events,side,now,until,*,wick_block=False):
    result=aegis.directional_shield(value.shock,events,side,now,until)
    if not result.blocked and wick_block and value.available and value.wick_watch:
        return aegis.ShieldDecision(True,"WICK_SHOCK_WATCH",until)
    return result

@dataclass
class FeedState:
    name: str
    url: str
    interval: int
    events: list = field(default_factory=list)
    provenance: str = "NONE"
    last_success: float = 0.
    last_attempt: float = 0.
    next_attempt: float = 0.
    failures: int = 0
    method: str = ""
    error: str = ""

    def active_count(self,now):
        if self.name in {"BLS","EIA_CALENDAR"}:
            return sum(e.at>=now-1800 for e in self.events)
        return sum(e.at<=now<=e.at+1800 for e in self.events)

    def status(self,now):
        if not self.url:return "DISABLED"
        count=self.active_count(now)
        if self.name=="BLS":
            coverage=("45d OK" if aegis.calendar_has_coverage(self.events,now) else "45d INCOMPLETE")+f" ({count} upcoming)"
        elif self.name=="EIA_CALENDAR":
            from . import eia_calendar
            coverage=eia_calendar.status(self.events,now)
        else:coverage=f"{count} relevant active"
        age=f"last OK {datetime.fromtimestamp(self.last_success,timezone.utc):%m-%d %H:%M} UTC" if self.last_success else "last OK unknown"
        retry=f"next {max(0,math.ceil((self.next_attempt-now)/60))}m"
        stale=self.last_success and now-self.last_success>2*self.interval
        if self.error or stale or not self.last_success:
            label=f"DEGRADED ({self.error or 'STALE'})" if self.error or stale else "CACHE" if self.events else "NOT LOADED"
            if self.name=="EIA_CALENDAR" and eia_calendar.has_coverage(self.events,now):
                label=f"VERIFIED SCHEDULE ACTIVE (refresh {self.error or 'not current'})"
            return f"{label} | {self.provenance} | {coverage} | {age} | {retry}"
        return f"LIVE FEED {self.method} | {coverage} | {age} | {retry}"

    def success(self,events,method,now):
        self.events=list(events);self.provenance="OFFICIAL FETCH"
        self.last_success=now;self.failures=0;self.error="";self.method=method
        self.next_attempt=now+self.interval

    def failure(self,exc,now):
        self.failures+=1
        self.error=f"HTTP {exc.code}" if isinstance(exc,HTTPError) else type(exc).__name__
        wait=min(86400 if self.name=="EIA_CALENDAR" else 21600,(21600 if self.name=="EIA_CALENDAR" else 1800 if self.name=="BLS" else 900)*2**min(self.failures-1,5))
        self.next_attempt=now+wait
        if self.name not in {"BLS","EIA_CALENDAR"}:
            self.events=[e for e in self.events if e.at<=now<=e.at+1800]
        if self.provenance=="OFFICIAL FETCH":self.provenance="LAST GOOD CACHE"

def fetch_source(state,now):
    if state.name=="BLS":return aegis.load_bls_calendar(state.url,now)
    if state.name=="EIA_CALENDAR":
        from . import eia_calendar
        return eia_calendar.fetch_calendar(now)
    raw=aegis.get_text(state.url)
    return (aegis.parse_news(raw,time.time()) if state.name=="NEWS" else aegis.parse_scoped_news(raw,time.time(),state.name)),"RSS/ATOM"

async def feed_worker(state,on_update,*,fetch=fetch_source,clock=None):
    """One task per source. An outage never serializes the other feeds."""
    clock=clock or time.time
    if not state.url:
        state.events=[];state.provenance="NONE";on_update(state,False);return
    while True:
        now=clock()
        if now<state.next_attempt:
            await asyncio.sleep(min(60,max(1,state.next_attempt-now)));continue
        state.last_attempt=now
        try:
            events,method=await asyncio.to_thread(fetch,state,now)
            state.success(events,method,clock())
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            state.failure(exc,clock())
            on_update(state,False)
        else:
            on_update(state,True)

def confirmed_adverse(value,position,price):
    """For shadow Council acceleration only: no standalone exit permission."""
    sh=value.shock
    if not value.available or not sh.critical or not position or position.direction not in ("LONG","SHORT") or position.direction==sh.direction:
        return False
    if not math.isfinite(price) or price<=0 or position.opened_at>sh.start:
        return False
    risk=abs(position.entry-position.initial_sl)
    if risk<=0 or abs(sh.close-sh.previous_close)<.25*risk:
        return False
    midpoint=(sh.close+sh.previous_close)/2
    if position.direction=="LONG":
        return sh.low>position.sl and position.sl<price<=midpoint
    return sh.high<position.sl and position.sl>price>=midpoint
