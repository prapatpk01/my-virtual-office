# Sentinel V4.1 Adaptive Swing — research candidate

The production router remains Sentinel **V3.2 PAPER** until a candidate passes
chronological qualification. No exchange credentials or private endpoints are used by
the research scripts; no real or simulated orders are submitted by them to Bitget.

## One adaptive engine, three mutually exclusive modules

**4H context:** EMA20 slope normalized by 4H ATR, price vs EMA20, confirmed
swing structure (two left/right closed bars), 12-bar efficiency ratio. No
trend if evidence is weak/conflicting. Reject volatility shock (current
true range >3.5x prior ATR) and missing/stale candle context.

**1H setup:**

- TREND_PULLBACK: 4H trend aligned; confirmed 1H impulse >=1.5 ATR, Fibonacci
  retracement or order-block touch, one nearby EMA20/VWAP/trendline/OB
  location. Invalidation is the observed pullback extreme; target room is
  bounded by the impulse's 0.618 extension (not a forced minimum).
- VOLATILITY_BREAKOUT: recent H1 Bollinger-band width percentile, close
  beyond prior 20-bar structure, directional displacement, relative volume,
  breakout no more than two completed H1 bars old. No strongly opposite
  4H trend. Target bounded by the measured range projection; stop beyond
  original breakout level. A material return into the range invalidates.
- LIQUIDITY_REVERSAL: neutral/ranging 4H with efficiency <=0.60, H1 sweep
  of previous 20-bar range extreme at Bollinger outer band or approximate
  volume value area, close reclaim. Target capped at opposite range edge.
  Both directions = conflict wait. No naked band touch or trend-fighting.

**15M closed trigger:** previous-bar micro break OR directional body with
relative ATR, close location, EMA8 support and follow-through. The quality
profile requires micro break. WATCH if a valid H1 setup is present but the
M15 trigger is incomplete. Invalidated structural levels cannot send a
candidate. Router selects at most one module; no opposing engine vote.

**Shared risk:** structural 1H stop plus 0.15 hourly ATR buffer, minimum
0.65–0.80 hourly ATR according to profile, maximum min(2.5% price, 2.5 H1 ATR).
TP1 1.5R, trim 50%, move runner stop to BE+0.15R, TP2 up to 2.5–3R based on
actual target room. Reject target room below 2R or net reward/risk below
1.15 after costs. 16–24 hours before no-follow-through time exit; runner may
trail using closed 15M ATR. Limit pending freezes original plan for the
three-bar window; same H1 setup cannot be chased/repeated after expiry or
fill. Same historical portfolio controls ($1,000, <=$20 margin, <=20x,
<=0.5% equity risk, max 2 positions, same-direction BTC/SOL block, 2% daily
loss guard).

## Replay corrections

The replay now evaluates old stop/open gap before TP1, never applies a new
TP1 lock retroactively to the bar open, uses adverse-first ordering where
intrabar chronology is unknown, and reserves portfolio capacity until the
next 5M bar. A simultaneous exit cannot free a slot or margin for an
ambiguous same-bar entry. Tests include mirrored short, initial stop,
active gap, TP1-only, new lock, and simultaneous exit/entry. These are
research corrections, not production execution changes. V4.0 locked
Reversal Patience results on the original 55,700 OHLCV rows did not change;
V3.2 historical latest proxy revised from -$56.13/63 to -$69.11/62.

The new 4.1 experiment additionally uses actual public historical funding
settlement timestamps/rates (5M bar-open price proxy; positions carried
into settlement only), crypto 24/7 and the default commodity FX-week
entry gate. Historical holidays, historical bid/ask and exchange mark
price remain unavailable; this is not exchange-exact execution. Actual
funding coverage and candle hashes are validated before a result is
reported. Cost model: taker fee 0.06% each side plus 0.06% reserve, and
1.5x cost stress.

## Validation protocol

Eight predeclared profiles evaluated on Nov 6–Dec 1 calibration and Dec
1–15 chronological validation. To qualify: at least 15 calibration and 8
validation closes, positive net in both, PF >1.1 in both and positive net
under 1.5x costs in both. Select before looking at Oct 11–Nov 6 fresh
independent period; Dec 15–25 is an observed/recheck window, **not** a fresh
holdout. Independent promotion additionally requires >=15 closes, positive
net, PF >1.1 and positive stressed net; recent recheck must also be
positive normally and under stress. All timestamps UTC.

## Actual results — 2026-12-25

**97,920 genuine 5M bars** (24,480 per symbol, Oct 1 05:45–Dec 25 05:45 UTC,
exclusive end); zero gaps after correcting the history endpoint's exclusive
endTime pagination and requesting exact missing candles. No interpolation.
1,620 actual funding rate records covering the study (BTC/SOL 8-hour;
XAU/CL 4-hour): funding amounts use a bar-open settlement-price proxy.
The pre-repair all-zero trial was invalid and is excluded.

| Profile | Calibration trades / net | Validation trades / net |
|---|---:|---:|
| balanced | 90 / -76.67 | 52 / -0.25 |
| flexible | 101 / -60.06 | 57 / -24.59 |
| quality | 73 / -94.37 | 51 / -45.53 |
| room_runner | 99 / -74.38 | 55 / -14.34 |
| trend_only | 55 / -23.74 | 14 / +3.00 |
| breakout_only | 28 / -8.21 | 20 / +19.21 |
| reversal_only | 28 / -64.83 | 30 / -42.08 |
| trend_breakout | 76 / -39.52 | 32 / +19.36 |


All eight fail qualification. The exploratory best worst-window score was
`breakout_only` (not promoted; locked before fresh Oct–Nov evaluation).
The selected profile disables trend/reversal order candidates; it does NOT
represent an active production configuration.

| Window | Closes | Win rate | Net USD | PF | Max DD | 1.5x cost net |
|---|---:|---:|---:|---:|---:|---:|
| Calibration | 28 | 50.0% | -8.21 | 0.848 | 1.625% | -18.62 |
| Validation | 20 | 60.0% | +19.21 | 1.547 | 1.654% | +12.13 |
| Observed recent | 6 | 16.7% | -10.01 | 0.389 | 2.109% | -11.40 |
| Fresh independent | 16 | 37.5% | -11.08 | 0.677 | 3.033% | -16.97 |


Independent SOL -$14.30 (6 trades, 1 win), CL -$3.94 (8, 3 wins);
BTC and XAU positive but only one trade each. Do not optimize by removing
losing symbols after reading holdout. The validation profit does not
generalize. Funding was not the main loss driver. No profile is suitable
for an automatic promotion, even to a forward trial without a separate
explicit choice. This is not a guarantee of future results.

**Older V4 correction:** the same historical request reproduced the four
recent original hashes. However, the older V4 candle file had 24 missing
5M rows per symbol due to the pagination behavior. After adding exact
rows and keeping the original V4 reversal-patience profile, fee and
session model, older independent 14 closes, net -$13.83, PF 0.528,
DD 2.328%. The result remains negative; the no-promotion decision is
unchanged. This is a separate correction, not a V4.1 retune.

**Production:** retain Sentinel V3.2 PAPER. Runtime chart patch explicitly
uses DejaVu Sans bold for figure titles (nightclouds defaults to unsupported
semibold) and filters only font-manager INFO cache creation while retaining
warnings/errors. WATCH and ENTRY PNG render tests pass. No changes to
order router, risk, state, existing positions or Telegram execution behavior.

Exact results, symbol breakdowns, funding costs and source hashes in
`docs/sentinel_v41_backtest_2026-12-25.json`.

## Reproduce

```sh
python scripts/sentinel_v4_fetch_bitget.py --end 2026-12-25T05:45:00Z --days 85 --history --out /tmp/v41-data
python scripts/sentinel_v41_fetch_funding.py --out /tmp/v41-funding
PYTHONPATH=app python scripts/sentinel_v41_backtest.py --data-dir /tmp/v41-data --funding-dir /tmp/v41-funding --report /tmp/v41-report.json
```

Funding history is rolling; fetch time matters. Compare recorded hashes and
coverage. Use a trusted local cache only and discard it after any source or
strategy change.
