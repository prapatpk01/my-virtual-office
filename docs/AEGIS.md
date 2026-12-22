# Adaptive SMC MTF V9.1 — AEGIS Protocol

AEGIS is a separate closed-M5 risk overlay, not an entry strategy.
It uses existing Bitget M5 OHLCV only. No WebSocket, 1m, or sub-M5
risk calculation. Existing TP/SL polling and strategy/position sizing remain
unchanged. At most one assessment per new closed M5 bar per symbol.
It cannot react before a candle closes, guarantee fills or prevent flash-crash losses.

## Modes
- `paper_active` (default): blocks new entries on high-risk/stale candles
  or applicable calendar windows; closes an existing PAPER position only after
  a fully post-entry, adverse critical shock, valid price, and no stop touch
  on the candidate candle. Existing TP/SL has priority. No widening SL.
- `shadow`: identical assessment without order or entry changes.
- `off`: existing logic only, no feed worker.
- Independently, LIVE mode coerces paper_active to shadow; the exit method
  also rejects LIVE. No change to live arming, account mode or credentials.

## Risk score
Prior 24 closed bars (~2 hours), excluding candidate. Score from normalized
close displacement (35), true range expansion (25), relative volume (15),
prior-six-bar structure break (15), aligned candle body/close at edge (10).
High risk >=60 blocks entries in active PAPER. Critical >=80 also requires
structure break, displacement >=2x median true range, range >=2x median.
Adverse shock must exceed 0.25 original R; skip if price recovered more
than halfway or already touched stop/target. AEGIS exits use existing
paper accounting, slippage, fee and ledger pipeline and a persisted
minimum 15-minute symbol pause.

## Calendar / news
- Verified official schedule snapshot through March 2027 covers CPI, PPI, NFP, FOMC, PCE/GDP, and EIA inventories including holiday exceptions. It is a bounded fallback, not a live feed; refresh it if release dates change.
- BLS ICS (CPI, PPI, Employment Situation/NFP) refreshes every 6h; retries
  failed fetch next 5m. Times use timezone-aware parsing.
- Federal Reserve monetary press RSS default, checked every 5m; headline
  keyword classification only, 30-min expiry. Configure another trusted
  RSS feed with AEGIS_NEWS_RSS_URL. Not a comprehensive breaking-news feed.
- AEGIS_CALENDAR_JSON accepts verified dates for FOMC, EIA, PCE, OPEC,
  etc. Example format (example only, not a real release):
  `[{"title":"Example","at":"2030-01-01T15:30:00Z","scope":"OIL"}]`.
  scope: ALL, OIL, METALS, CRYPTO, or symbol base. Calendar entry block
  from 10m before to 30m after scheduled release, checked at M5.
- News alone never closes a position; news plus score >=40 can block entries.
  Source outages are shown as unavailable; no inference that the calendar
  is clear. Previously fetched events remain in memory until naturally expired.
  AEGIS still scores price during feed outages. No paid provider required.
- `/aegis`, `/risk`, `/calendar`, `/aegisstats`: read-only reports.
  Session counters reset on restart; exits remain in existing trade ledger.
  No synthetic avoided-loss or false-exit result is presented.
- Tests: `python -m unittest discover -s tests -p test_aegis.py -v`.
  Fixtures are synthetic; real feed/runtime and out-of-sample shadow comparison
  are required before considering LIVE use.
