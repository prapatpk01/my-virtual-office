"""Official EIA release calendar. This is scheduled risk, not a live news feed.

Verified 2026-12-26. WPSR regular Wednesday 10:30 ET; exceptions and
STEO dates from the two official release schedules below. Years are bounded
to the published 2027 schedule; unexpected rescheduling remains possible.
"""
from datetime import date, datetime, timedelta, timezone
from html.parser import HTMLParser
from zoneinfo import ZoneInfo
import re

from . import aegis

WPSR_URL = "https://www.eia.gov/petroleum/supply/weekly/schedule.php"
STEO_URL = "https://www.eia.gov/outlooks/steo/release_schedule.php"
VERIFIED = "2026-12-26"
START = date(2026, 12, 23)
END = date(2027, 12, 31)
NY = ZoneInfo("America/New_York")
WPSR = "EIA crude oil inventories (WPSR)"
STEO = "EIA Short-Term Energy Outlook (STEO)"


def event(title, day, hour, minute):
    return aegis.Event(title, datetime.combine(day, datetime.min.time(), NY).replace(hour=hour, minute=minute).timestamp(), "OIL")


def build_wpsr(exceptions):
    output = []
    day = START
    while day <= END:
        release, hour, minute = exceptions.get(day, (day,10,30))
        if release <= END:
            output.append(event(WPSR,release,hour,minute))
        day += timedelta(days=7)
    return output


def snapshot():
    # Week-ending Friday -> published holiday release Thursday at noon Eastern.
    exceptions = {date.fromisoformat(original):(date.fromisoformat(alternate),12,0) for original,alternate in (
        ("2027-01-20","2027-01-21"),("2027-02-17","2027-02-18"),
        ("2027-06-02","2027-06-03"),("2027-07-07","2027-07-08"),
        ("2027-09-08","2027-09-09"),("2027-10-13","2027-10-14"),
    )}
    dates = ("2027-01-12","2027-02-09","2027-03-09","2027-04-06",
             "2027-05-11","2027-06-08","2027-07-07","2027-08-10",
             "2027-09-08","2027-10-13","2027-11-09","2027-12-07")
    return sorted(build_wpsr(exceptions)+[event(STEO,date.fromisoformat(d),12,0) for d in dates],key=lambda e:e.at)


class Table(HTMLParser):
    def __init__(self):
        super().__init__();self.rows=[];self.row=None;self.cell=None;self.text=[]
    def handle_starttag(self, tag, attrs):
        if tag=="tr":self.row=[]
        elif tag in ("td","th") and self.row is not None:self.cell=[]
    def handle_data(self,data):
        self.text.append(data)
        if self.cell is not None:self.cell.append(data)
    def handle_endtag(self,tag):
        if tag in ("td","th") and self.cell is not None and self.row is not None:
            self.row.append(" ".join("".join(self.cell).split()));self.cell=None
        elif tag=="tr" and self.row is not None:
            self.rows.append(self.row);self.row=None


def parse_date(value):
    for fmt in ("%B %d, %Y","%b %d, %Y","%m/%d/%Y"):
        try:return datetime.strptime(value,fmt).date()
        except ValueError:pass
    raise ValueError("unrecognized EIA date")


def parse_wpsr(raw):
    p=Table();p.feed(raw)
    plain=" ".join(" ".join(p.text).lower().split())
    # Fail closed on an unexpected format / change of the regular release rule.
    if "weekly petroleum status report schedule" not in plain or not re.search(r"10:30\s*a\.?m\.?.{0,60}wednesday",plain):
        raise ValueError("missing WPSR standard rule")
    exceptions={}
    for row in p.rows:
        if len(row)<5:continue
        try:period=parse_date(row[0]);release=parse_date(row[1])
        except ValueError:continue
        original=period+timedelta(days=5)
        if period.weekday()!=4 or release<original or release>original+timedelta(days=2):
            raise ValueError("unexpected WPSR exception")
        if not START<=original<=END:continue
        time_str=re.sub(r"[.\s]","",row[3]).upper()
        tm=datetime.strptime(time_str,"%I:%M%p")
        if original in exceptions:raise ValueError("duplicate WPSR exception")
        exceptions[original]=(release,tm.hour,tm.minute)
    # The dated official table must contain all known 2027 holiday rows.
    expected={date(2027,1,20),date(2027,2,17),date(2027,6,2),date(2027,7,7),date(2027,9,8),date(2027,10,13)}
    if not expected.issubset(exceptions):raise ValueError("incomplete WPSR exception table")
    return build_wpsr(exceptions)


def parse_steo(raw):
    p=Table();p.feed(raw)
    plain=" ".join(" ".join(p.text).lower().split())
    if "short-term energy outlook" not in plain or "release date" not in plain or "12:00 pm" not in plain:
        raise ValueError("missing STEO release time")
    dates={}
    for row in p.rows:
        if len(row)<2 or not re.fullmatch(r"[A-Za-z]+ 2027",row[0]):continue
        issue=datetime.strptime(row[0],"%B %Y")
        match=re.match(r"(\d{1,2}/\d{1,2}/2027)\b",row[1])
        if not match:raise ValueError("invalid STEO release")
        d=parse_date(match.group(1))
        if issue.month!=d.month or d.month in dates:raise ValueError("duplicate/mismatched STEO issue")
        dates[d.month]=d
    if set(dates)!=set(range(1,13)):raise ValueError("incomplete STEO calendar")
    return [event(STEO,d,12,0) for d in dates.values()]


def has_coverage(events, now):
    upcoming=[e for e in events if e.scope=="OIL" and e.kind=="CALENDAR" and now-1800<=e.at<=now+45*86400]
    return sum(e.title==WPSR for e in upcoming)>=6 and any(e.title==STEO for e in upcoming)


def status(events,now):
    upcoming=sorted((e for e in events if e.at>=now-1800),key=lambda e:e.at)
    coverage="45d OK" if has_coverage(events,now) else "45d INCOMPLETE"
    next_event=datetime.fromtimestamp(upcoming[0].at,timezone.utc).strftime("%m-%d %H:%M UTC") if upcoming else "NONE"
    return f"{coverage} ({len(upcoming)} upcoming) | next release {next_event}"


def fetch_calendar(now, fetch=None):
    fetch=fetch or aegis.get_text
    events=sorted(parse_wpsr(fetch(WPSR_URL))+parse_steo(fetch(STEO_URL)),key=lambda e:e.at)
    if not has_coverage(events,now):raise ValueError("incomplete EIA coverage")
    return events,"OFFICIAL WPSR/STEO TABLES"
