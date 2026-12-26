from datetime import datetime, timezone
from urllib.error import HTTPError
import pytest
from trading import aegis, aegis_v21, eia_calendar as ec


def utc(day,hour,minute=0):
    return datetime.fromisoformat(day).replace(hour=hour,minute=minute,tzinfo=timezone.utc).timestamp()


def test_snapshot_preserves_all_existing_wpsr_and_adds_steo():
    old={e.at for e in aegis.official_snapshot()[1] if e.scope=="OIL"}
    events=ec.snapshot()
    wpsr={e.at for e in events if e.title==ec.WPSR}
    assert old==wpsr
    assert sum(e.title==ec.STEO for e in events)==12
    assert len(events)==len(set(events))
    assert all(e.scope=="OIL" and e.kind=="CALENDAR" for e in events)
    assert ec.has_coverage(events,utc("2026-12-26",12))
    assert not ec.has_coverage(events,utc("2028-01-01",0))


def test_holiday_dst_scope_and_original_window():
    events=ec.snapshot()
    # 2027 MLK exception Thursday at 12 ET; no Wednesday event.
    assert not aegis.active_events(events,"CL/USDT",utc("2027-01-20",15,30))
    at=utc("2027-01-21",17)
    assert aegis.active_events(events,"CL/USDT",at-600)
    assert not aegis.active_events(events,"CL/USDT",at-601)
    assert aegis.active_events(events,"CL/USDT",at+1800)
    assert not aegis.active_events(events,"CL/USDT",at+1801)
    for symbol in ("BTC/USDT","XAU/USDT","SOL/USDT"):
        assert not aegis.active_events(events,symbol,at)
    assert aegis.active_events(events,"CL/USDT",utc("2027-07-14",14,30))
    sh=aegis.Shock(fresh=True,score=0)
    for side in ("LONG","SHORT"):
        assert aegis.directional_shield(sh,aegis.active_events(events,"CL/USDT",at),side,at).reason=="CALENDAR"
    assert aegis.directional_shield(sh,[], "LONG",at).reason=="PASS"
    assert any(e.title==ec.STEO and e.at==utc("2027-01-12",17) for e in events)


def mock_pages():
    ex=[("January 15, 2027","January 21, 2027"),("February 12, 2027","February 18, 2027"),
        ("May 28, 2027","June 3, 2027"),("July 2, 2027","July 8, 2027"),
        ("September 3, 2027","September 9, 2027"),("October 8, 2027","October 14, 2027")]
    rows="".join(f"<tr><td>{a}</td><td>{b}</td><td>Thursday</td><td>12:00 p.m.</td><td>Holiday</td></tr>" for a,b in ex)
    wpsr=f"<h1>Weekly Petroleum Status Report Schedule</h1><p>10:30 a.m. eastern time on Wednesday</p><table>{rows}</table>"
    steo_dates=[e.at for e in ec.snapshot() if e.title==ec.STEO]
    rows="".join(f"<tr><td>{datetime.fromtimestamp(t,ec.NY):%B %Y}</td><td>{datetime.fromtimestamp(t,ec.NY):%m/%d/%Y}</td><td></td></tr>" for t in steo_dates)
    return {ec.WPSR_URL:wpsr,ec.STEO_URL:f"<h1>Short-Term Energy Outlook</h1><p>Release Date, 12:00 pm</p><table>{rows}</table>"}


def test_valid_official_parse_and_reject_incomplete():
    pages=mock_pages()
    events,method=ec.fetch_calendar(utc("2026-12-26",12),fetch=pages.__getitem__)
    assert events==ec.snapshot()
    assert "OFFICIAL" in method
    with pytest.raises(ValueError):ec.parse_wpsr("<html>403 Forbidden</html>")
    with pytest.raises(ValueError):ec.parse_steo("<html>Short-Term Energy Outlook Release Date 12:00 pm</html>")
    with pytest.raises(ValueError):ec.parse_wpsr(pages[ec.WPSR_URL].replace("January 21, 2027","INVALID"))


def test_403_keeps_calendar_not_fake_live_data():
    now=utc("2026-12-26",12)
    state=aegis_v21.FeedState("EIA_CALENDAR",ec.WPSR_URL,86400,ec.snapshot(),"VERIFIED SNAPSHOT")
    def denied(url):
        raise HTTPError(url,403,"Forbidden",{},None)
    with pytest.raises(HTTPError) as error:
        ec.fetch_calendar(now,fetch=denied)
    state.failure(error.value,now)
    assert state.events==ec.snapshot() and not state.last_success
    assert "VERIFIED SCHEDULE ACTIVE" in state.status(now) and "HTTP 403" in state.status(now)
    assert "45d OK" in state.status(now) and not state.status(now).startswith("LIVE FEED")
    assert state.next_attempt-now==21600
    news=aegis_v21.FeedState("EIA",aegis.EIA_NEWS_URL,300)
    news.failure(error.value,now)
    assert "DEGRADED (HTTP 403)" in news.status(now) and not news.events
    state.success(ec.snapshot(),"OFFICIAL WPSR/STEO TABLES",now)
    assert state.status(now).startswith("LIVE FEED") and state.next_attempt-now==86400
