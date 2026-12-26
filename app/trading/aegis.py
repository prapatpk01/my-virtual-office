"""AEGIS Protocol: deterministic closed-M5 risk overlay; no execution or API keys."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from statistics import median
from zoneinfo import ZoneInfo
import json
import math
import re
import urllib.request
import xml.etree.ElementTree as ET

BAR = 300
CALENDAR_URL = "https://www.bls.gov/schedule/news_release/bls.ics"
FED_NEWS_URL = "https://www.federalreserve.gov/feeds/press_monetary.xml"

def epoch(value):
    if isinstance(value, datetime):
        return value.timestamp() if value.tzinfo else float("nan")
    value = float(value)
    return value / 1000 if value > 1e11 else value

def field(c, name, idx):
    if isinstance(c, (list, tuple)):
        return float(c[idx])
    if isinstance(c, dict):
        return float(c[name])
    return float(getattr(c, name))

def candle(c):
    ts = c[0] if isinstance(c, (list, tuple)) else c["timestamp"] if isinstance(c, dict) else c.timestamp
    return (epoch(ts), *(field(c, k, i) for i, k in enumerate(("open", "high", "low", "close", "volume"), 1)))

@dataclass(frozen=True)
class Shock:
    score: int = 0
    direction: str = "NONE"
    range_ratio: float = 0.0
    volume_ratio: float = 0.0
    displacement_ratio: float = 0.0
    structure_break: bool = False
    fresh: bool = False
    start: float = 0.0
    reason: str = "WARMUP"
    close: float = 0.0
    previous_close: float = 0.0
    high: float = 0.0
    low: float = 0.0

    @property
    def critical(self):
        return self.fresh and self.score >= 80 and self.structure_break and self.range_ratio >= 2 and self.displacement_ratio >= 2

    @property
    def block(self):
        return not self.fresh or self.score >= 60

    def status(self):
        return f"{self.score}/100 {self.direction} | range {self.range_ratio:.1f}x | vol {self.volume_ratio:.1f}x | displacement {self.displacement_ratio:.1f}x | break={int(self.structure_break)} | {self.reason}"

def inspect_m5(closed, now, *, baseline_floor=0.0):
    """Use 24 prior closed M5 bars, excluding the candidate. No future or 1M data."""
    try:
        rows = [candle(c) for c in closed[-25:]]
        if len(rows) != 25:
            return Shock()
        if any(not all(math.isfinite(v) for v in r) or not (0 < r[3] <= min(r[1], r[4]) <= max(r[1], r[4]) <= r[2]) or r[5] < 0 for r in rows):
            return Shock(reason="INVALID_OHLCV")
        if any(abs(b[0]-a[0]-BAR) > 1 for a,b in zip(rows, rows[1:])):
            return Shock(reason="BAR_GAP")
        t,o,h,l,c,v = rows[-1]
        if not (0 <= now-(t+BAR) < BAR):
            return Shock(reason="STALE_OR_UNCLOSED")
        base = rows[:-1]
        tr = median(max(r[2]-r[3], abs(r[2]-p[4]), abs(r[3]-p[4])) for p,r in zip(base,base[1:]))
        vol = median(r[5] for r in base)
        if tr <= 0:
            return Shock(reason="FLAT_BASELINE")
        tr = max(tr, baseline_floor)
        prev = base[-1][4]
        change = c-prev
        direction = "LONG" if change > 0 else "SHORT" if change < 0 else "NONE"
        if direction == "NONE":
            return Shock(fresh=True,start=t,reason="NORMAL")
        rng = max(h-l,abs(h-prev),abs(l-prev))/tr
        disp = abs(change)/tr
        vr = v/vol if vol > 0 else 0
        body = abs(c-o)/max(h-l,1e-12)
        close_edge = (c-l)/max(h-l,1e-12) if direction == "LONG" else (h-c)/max(h-l,1e-12)
        broken = c > max(r[2] for r in base[-6:]) if direction == "LONG" else c < min(r[3] for r in base[-6:])
        # Volume is optional confirmation, never fabricated order flow.
        score = (35 if disp >= 2 else 20 if disp >= 1.25 else 0)
        score += 25 if rng >= 2.5 else 15 if rng >= 2 else 0
        score += 15 if vr >= 2 else 8 if vr >= 1.5 else 0
        score += 15 if broken else 0
        score += 10 if body >= .65 and close_edge >= .8 and (c-o)*change > 0 else 0
        return Shock(score,direction,rng,vr,disp,broken,True,t,"CLOSED_M5",c,prev,h,l)
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, OverflowError):
        return Shock(reason="INVALID_OHLCV")

def should_exit(shock, position, price):
    """Only a fully post-entry, adverse critical candle with continuing adverse price."""
    if not position or not shock.critical or position.direction not in {"LONG","SHORT"} or position.direction == shock.direction:
        return False
    if not math.isfinite(price) or price <= 0 or position.opened_at > shock.start:
        return False
    # Hard SL/TP management gets priority in the runner; never pretend to escape a hit SL.
    risk = abs(position.entry-position.initial_sl)
    if risk <= 0 or abs(shock.close-shock.previous_close) < .25*risk:
        return False
    if (position.direction == "LONG" and shock.low <= position.sl) or (position.direction == "SHORT" and shock.high >= position.sl):
        return False  # candle already touched stop: cannot claim an early exit
    midpoint = (shock.close+shock.previous_close)/2
    if (position.direction == "LONG" and price > midpoint) or (position.direction == "SHORT" and price < midpoint):
        return False
    return (position.sl < price < position.tp1 if not position.tp1_hit else position.sl < price < position.tp2) if position.direction == "LONG" else (position.tp1 < price < position.sl if not position.tp1_hit else position.tp2 < price < position.sl)

@dataclass(frozen=True)
class Event:
    title: str
    at: float
    scope: str = "ALL"
    kind: str = "CALENDAR"

    def applies(self,symbol):
        base = symbol.split("/")[0].upper()
        return self.scope == "ALL" or self.scope == "OIL" and base in {"CL","WTI","BRENT"} or self.scope == "METALS" and base in {"XAU","XAG"} or self.scope == "CRYPTO" and base not in {"CL","WTI","BRENT","XAU","XAG"} or self.scope == base

def parse_events(raw):
    rows = json.loads(raw or "[]")
    if not isinstance(rows,list):
        raise ValueError("calendar must be an array")
    result = []
    for r in rows:
        dt = datetime.fromisoformat(r["at"].replace("Z","+00:00"))
        if dt.tzinfo is None:
            raise ValueError("calendar timestamp requires timezone")
        result.append(Event(str(r["title"])[:160],dt.timestamp(),str(r.get("scope","ALL")).upper()))
    return result

def parse_bls_ics(raw):
    raw = re.sub(r"\r?\n[ \t]", "", raw)
    result = []
    if "BEGIN:VCALENDAR" not in raw:
        raise ValueError("not a calendar")
    for part in raw.split("BEGIN:VEVENT")[1:]:
        title = re.search(r"(?m)^SUMMARY[^:]*:([^\r\n]+)",part)
        start = re.search(r"(?m)^DTSTART([^:]*):([^\r\n]+)",part)
        if not title or not start:
            continue
        name = title[1].strip()
        if not re.search(r"consumer price index|employment situation|producer price index",name,re.I):
            continue
        value = start[2].strip()
        if "T" not in value:
            continue
        try:
            utc = value.endswith("Z")
            dt = datetime.strptime(value.rstrip("Z"),"%Y%m%dT%H%M%S")
            tzid = re.search(r"TZID=([^;:]+)",start[1])
            zone = tzid[1].strip('"') if tzid else "America/New_York"
            zone = {"US-Eastern": "America/New_York"}.get(zone, zone)
            tz = timezone.utc if utc else ZoneInfo(zone)
            result.append(Event(name[:160],dt.replace(tzinfo=tz).timestamp()))
        except (ValueError, KeyError):
            continue
    if not result:
        raise ValueError("no recognized timed BLS events")
    return result

def _local_tag(tag):
    return tag.rsplit("}", 1)[-1].lower()

def _feed_entries(raw):
    """Recognize RSS 2, RDF/RSS 1, and namespaced Atom; reject malformed feeds."""
    root = ET.fromstring(raw)
    kind = _local_tag(root.tag)
    if kind not in {"rss", "rdf", "feed"}:
        raise ValueError("not a supported feed")
    if kind == "rss" and not any(_local_tag(e.tag) == "channel" for e in root):
        raise ValueError("RSS channel missing")
    items = [e for e in root.iter() if _local_tag(e.tag) in {"item", "entry"}]
    usable = []
    for item in items:
        fields = {_local_tag(e.tag): (e.text or "").strip() for e in item}
        title = fields.get("title", "")
        stamp = fields.get("pubdate") or fields.get("published") or fields.get("date") or fields.get("updated")
        if not title or not stamp:
            continue
        try:
            try:
                dt = parsedate_to_datetime(stamp)
            except (ValueError, TypeError, OverflowError):
                dt = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
            if dt is None or dt.tzinfo is None:
                continue
            at = dt.timestamp()
            if math.isfinite(at):
                usable.append((title, at))
        except (ValueError, TypeError, OverflowError):
            continue
    if items and not usable:
        raise ValueError("feed entries have no usable timestamp/title")
    return usable

def parse_news(raw, now):
    output = []
    for name, at in _feed_entries(raw):
        if not re.search(r"FOMC|monetary policy|interest rate|emergency|rate decision|rate cut|rate hike|OPEC|oil supply|crude oil|ETF approval|exchange hack|liquidation|sanction|ceasefire",name,re.I):
            continue
        if 0 <= now-at <= 1800:
            scope = "OIL" if re.search(r"OPEC|oil supply|crude oil",name,re.I) else "CRYPTO" if re.search(r"ETF approval|exchange hack|liquidation",name,re.I) else "ALL"
            output.append(Event(name[:160],at,scope,"NEWS"))
    return list(dict.fromkeys(output))

def get_text(url):
    if not url.startswith("https://"):
        raise ValueError("HTTPS source required")
    req = urllib.request.Request(url,headers={"User-Agent":"Adaptive-AEGIS/1.0"})
    with urllib.request.urlopen(req,timeout=8) as response:
        data = response.read(2_000_001)
    if len(data)>2_000_000:
        raise ValueError("source too large")
    return data.decode("utf-8-sig")

def active_events(events,symbol,now):
    return [e for e in events if e.applies(symbol) and (e.at-600 <= now <= e.at+1800 if e.kind=="CALENDAR" else e.at <= now <= e.at+1800)]

def entry_block(shock, events):
    """Scheduled releases block entry; news alone never triggers an order."""
    return shock.block or any(e.kind == "CALENDAR" for e in events) or (shock.score >= 40 and any(e.kind == "NEWS" for e in events))

def effective_mode(requested, paper):
    mode = requested.strip().lower()
    if mode not in {"off","shadow","paper_active"}:
        mode = "shadow"
    return "shadow" if not paper and mode == "paper_active" else mode

# Macro snapshot checked 2026-12-26; 2027 dates are tentative, check official updates.
# BLS: https://www.bls.gov/schedule/news_release/{cpi,empSit,ppi}.htm
# Fed: https://www.federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm
# BEA: https://www.bea.gov/news/schedule/next-year
# EIA: https://www.eia.gov/petroleum/supply/weekly/schedule.php
def official_snapshot():
    from datetime import date, timedelta
    ny = ZoneInfo("America/New_York")
    def event(title, day, hour, minute, scope="ALL"):
        return Event(title+" [schedule snapshot]", datetime.fromisoformat(day).replace(hour=hour,minute=minute,tzinfo=ny).timestamp(),scope)
    bls = []
    for title,days in {
        "CPI": ["2027-01-13","2027-02-11","2027-03-10"],
        "NFP / Employment Situation": ["2027-01-08","2027-02-05","2027-03-05"],
        "PPI": ["2027-01-14","2027-02-12","2027-03-12"],
    }.items():
        bls.extend(event(title,day,8,30) for day in days)
    other = []
    for day in ("2027-01-27","2027-03-17","2027-04-28","2027-06-09","2027-07-28","2027-09-15","2027-11-17"):
        other.extend([event("FOMC decision (scheduled)",day,14,0),event("Fed press conference (scheduled)",day,14,30)])
    for day in ("2027-01-28","2027-02-25","2027-03-31","2027-04-29","2027-05-27","2027-06-25","2027-07-29","2027-08-25","2027-09-30","2027-10-28","2027-11-24","2027-12-22"):
        other.append(event("PCE / GDP",day,8,30))
    day = date(2026,12,23)
    exceptions = {date(2027,1,20):date(2027,1,21),date(2027,2,17):date(2027,2,18),date(2027,6,2):date(2027,6,3),date(2027,7,7):date(2027,7,8),date(2027,9,8):date(2027,9,9),date(2027,10,13):date(2027,10,14)}
    while day <= date(2027,12,31):
        if day in exceptions:
            other.append(event("EIA crude oil inventories",exceptions[day].isoformat(),12,0,"OIL"))
        else:
            other.append(event("EIA crude oil inventories",day.isoformat(),10,30,"OIL"))
        day += timedelta(days=7)
    return bls,other

# V2 Directional Shield. V1 helpers retained for reproducible historical tests.
SHOCK_COOLDOWN_SECONDS = 15*60
WHIPSAW_COOLDOWN_SECONDS = 30*60
EIA_NEWS_URL = "https://www.eia.gov/rss/press_rss.xml"
SEC_NEWS_URL = "https://www.sec.gov/news/pressreleases.rss"
BLS_HTML_SOURCES = (
    ("CPI", "https://www.bls.gov/schedule/news_release/cpi.htm"),
    ("NFP / Employment Situation", "https://www.bls.gov/schedule/news_release/empsit.htm"),
    ("PPI", "https://www.bls.gov/schedule/news_release/ppi.htm"),
)
@dataclass(frozen=True)
class ShieldDecision:
    blocked: bool
    reason: str
    cooldown_until: float = 0.0

def shock_cooldown(closed, now):
    """Reconstruct 15m from actual closed critical candle end, survives restarts."""
    result=0.
    for k in range(3):
        rows=closed if k==0 else closed[:-k]
        if not rows:continue
        try:
            end=epoch(field(rows[-1],"timestamp",0))+BAR
        except (TypeError,ValueError,OverflowError,AttributeError):continue
        if not 0<=now-end<SHOCK_COOLDOWN_SECONDS:continue
        if inspect_m5(rows,end).critical:result=max(result,end+SHOCK_COOLDOWN_SECONDS)
    return result

def directional_shield(shock,events,side,now,cooldown_until=0.):
    """Only real candidate directions are vetoed; no execution or order I/O."""
    if not shock.fresh:return ShieldDecision(True,"DATA_NOT_FRESH",cooldown_until)
    if any(e.kind=="CALENDAR" for e in events):return ShieldDecision(True,"CALENDAR",cooldown_until)
    if now<cooldown_until:return ShieldDecision(True,"CRITICAL_COOLDOWN",cooldown_until)
    if shock.score>=80:return ShieldDecision(True,"SEVERE_SHOCK",cooldown_until)
    if shock.score>=60 and side in {"LONG","SHORT"} and shock.direction in {"LONG","SHORT"} and shock.direction!=side:
        return ShieldDecision(True,"OPPOSING_SHOCK",cooldown_until)
    if shock.score>=40 and any(e.kind=="NEWS" for e in events):return ShieldDecision(True,"NEWS_PLUS_SHOCK",cooldown_until)
    return ShieldDecision(False,"PASS",cooldown_until)

def parse_bls_release_html(raw,title,now):
    """Official release-table fallback; no date guessing, Eastern local times."""
    from html.parser import HTMLParser
    class Table(HTMLParser):
        def __init__(self):super().__init__();self.rows=[];self.row=None;self.cell=None
        def handle_starttag(self,tag,attrs):
            if tag=="tr":self.row=[]
            elif tag in {"td","th"} and self.row is not None:self.cell=[]
        def handle_data(self,data):
            if self.cell is not None:self.cell.append(data)
        def handle_endtag(self,tag):
            if tag in {"td","th"} and self.cell is not None and self.row is not None:
                self.row.append(" ".join("".join(self.cell).split()));self.cell=None
            elif tag=="tr" and self.row is not None:
                self.rows.append(self.row);self.row=None;self.cell=None
    parser=Table();parser.feed(raw);result=[]
    for row in parser.rows:
        if len(row)<3:continue
        date_str=row[-2].replace(".","").strip();time_str=row[-1].strip().upper()
        if not re.fullmatch(r"[A-Za-z]+\s+\d{1,2},\s+\d{4}",date_str) or not re.fullmatch(r"\d{1,2}:\d{2}\s+(AM|PM)",time_str):continue
        for fmt in ("%b %d, %Y %I:%M %p","%B %d, %Y %I:%M %p"):
            try:
                dt=datetime.strptime(date_str+" "+time_str,fmt).replace(tzinfo=ZoneInfo("America/New_York"))
                if dt.timestamp()>=now-1800:result.append(Event(title+" [BLS release table]",dt.timestamp()))
                break
            except ValueError:continue
    if not result:raise ValueError("no future BLS timed rows")
    return result

def calendar_has_coverage(events,now):
    upcoming=[e.title.lower() for e in events if now-1800<=e.at<=now+45*86400]
    return all(any(re.search(pattern,t) for t in upcoming) for pattern in
        (r"consumer price index|\bcpi\b",r"employment situation|\bnfp\b",r"producer price index|\bppi\b"))

def load_bls_calendar(ics_url,now,fetch=None):
    """Prefer official ICS; use verified release tables if unavailable or incomplete."""
    fetch=fetch or get_text
    try:
        events=parse_bls_ics(fetch(ics_url))
        if not calendar_has_coverage(events,now):raise ValueError("incomplete BLS ICS")
        return events,"ICS"
    except Exception:
        events=[]
        for title,url in BLS_HTML_SOURCES:
            events.extend(parse_bls_release_html(fetch(url),title,now))
        if not calendar_has_coverage(events,now):raise ValueError("incomplete BLS fallback")
        return events,"HTML FALLBACK"

def parse_scoped_news(raw,now,source):
    """Official source-specific news; only fresh relevant headlines qualify."""
    out=[]
    for name,at in _feed_entries(raw):
        if source=="EIA":
            if not re.search(r"crude oil|petroleum inventor|oil supply|\bOPEC\b|oil production",name,re.I):continue
            scope="OIL"
        elif source=="SEC":
            if not re.search(r"bitcoin|crypto|digital asset|ether\b",name,re.I) or not re.search(r"approv|halt|enforcement|fraud|exchange|custod|rule",name,re.I):continue
            scope="CRYPTO"
        else:continue
        if 0<=now-at<=1800:out.append(Event(name[:160],at,scope,"NEWS"))
    return list(dict.fromkeys(out))

def verified_bls_snapshot_v2():
    """Official scheduled release dates checked Dec 25 2026. Fallback only.
    https://www.bls.gov/schedule/news_release/cpi.htm
    https://www.bls.gov/schedule/news_release/empsit.htm
    https://www.bls.gov/schedule/news_release/ppi.htm
    """
    bls,_=official_snapshot()
    ny=ZoneInfo("America/New_York")
    later={
        "CPI":["2027-04-13","2027-05-12","2027-06-10","2027-07-14","2027-08-11","2027-09-14","2027-10-14","2027-11-10","2027-12-10"],
        "NFP / Employment Situation":["2027-04-02","2027-05-07","2027-06-04","2027-07-02","2027-08-06","2027-09-03","2027-10-08","2027-11-05","2027-12-03"],
        "PPI":["2027-04-14","2027-05-13","2027-06-11","2027-07-15","2027-08-10","2027-09-10","2027-10-15","2027-11-12","2027-12-15"],
    }
    for name,dates in later.items():
        bls.extend(Event(name+" [BLS verified snapshot]",datetime.fromisoformat(d).replace(hour=8,minute=30,tzinfo=ny).timestamp()) for d in dates)
    return sorted(bls,key=lambda e:e.at)
