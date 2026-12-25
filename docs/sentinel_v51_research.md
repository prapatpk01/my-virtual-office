# Sentinel V5.1 Momentum Runner — RVOL/ADX quality ablation

**Production remains V3.2 PAPER.** V5.1 is pure research logic, no router
integration and no private Bitget access/orders. V5 entry, ATR/structure
stop, portfolio guard, fee/reference-RR gate, 1.5R TP1 trim 50%, BE+0.15R,
and Chandelier 22/3 H1 runner remain unchanged. Only a single quality
filter is tested, independently of entry trigger and exit management.

## Three fixed variants

- **RVOL 1H:** last closed H1 volume / mean of the *previous* 20 closed H1
  volumes. Require >=1.15. Missing or zero denominator = unavailable.
  Bitget contract volume, not consolidated global/underlying market volume.
- **ADX(14) 1H:** standard Wilder true range and directional movement
  smoothing, average DX and recursive smoothing. Require >=20 (strength,
  not direction); retain V5's light 4H EMA20 direction veto. +DI/-DI are
  diagnostic only. No extra ROC/CHOP filter.
- **OR:** candidate can enter if RVOL >=1.15 **or** ADX >=20, not both.
  Missing metrics cannot pass their own gate; a valid other metric may
  pass the OR gate. Both fail => quality WAIT, not a fake signal.
- **Baseline:** unchanged V5 Chandelier Runner. No quality gate.

All indicators use completed H1 candles, no future data. A filter never
creates, reverses, or modifies a V5 candidate's levels. Unit tests verify
RVOL excludes current bar from denominator; ADX trend/flat and exact
small Wilder example; OR not AND, missing data, closed prefix and
non-mutation.

## Data, selection, and limitations

103,024 genuine Bitget historical 15M rows: 25,756 per BTC/SOL/XAU/CL from
Apr 1 00:00 to Dec 25 07:00 UTC (exclusive end), strict zero gaps. All
four prior V5 candle hashes matched on the original Jul–Dec subset, all
four funding histories matched, and unfiltered V5 nominal trade counts
and PnL reproduced exactly. 1,620 available historical funding records.

All three variants fixed before results; same observed train Oct 11–Nov
20 and validation Nov 20–Dec 15, same qualification rule as V5
(positive both normal and stressed, PF>1.1, sample >=30/20, DD<8%).
These already-observed periods, the Sep 27–Oct 11 actual-funded recheck,
and Jul–Sep older proxy recheck are not truly fresh. A new Apr 10–Jul 1
price holdout was locked before measuring it. Real historical funding
unavailable before Sep 26 API coverage; both V5 and V5.1 older-price
simulations use explicit 0.03% funding debit per observed settlement
cadence (regardless of side; 1.5x stress), not truly historical funding
or a guaranteed worst-case bound. A new actual-funded holdout or forward
PAPER observation is still required; no promotion. All fills are
conservative 15M OHLC proxies; no orderbook, exact latency or holiday
calendar. No orders submitted.

## Results — 2026-12-25

| Filter | Calibration trades / net | Validation trades / net | 1.5x cost cal / val |
|---|---:|---:|---:|
| rvol_only | 47 / -4.66 | 29 / +26.50 | -17.60 / +16.85 |
| adx_only | 41 / +9.15 | 28 / -17.31 | -3.77 / -24.84 |
| rvol_or_adx | 51 / +3.06 | 34 / +30.21 | -12.02 / +19.37 |


No variant meets even observed-window qualification. Exploratory
`rvol_or_adx` selected by V5 worst-window expectancy/DD score before the
new price holdout, not after selecting a winner from it.

| Window | V5 unfiltered trades / net | V5.1 OR trades / net | OR PF |
|---|---:|---:|---:|
| train | 52 / +3.13 | 51 / +3.06 | 1.0248 |
| validation | 34 / +38.34 | 34 / +30.21 | 1.4165 |
| observed_recent | 14 / -12.26 | 13 / -7.97 | 0.6964 |
| fresh_actual | 19 / -9.69 | 17 / -2.31 | 0.9299 |
| fresh_older_proxy | 85 / -39.24 | 85 / -60.61 | 0.6987 |
| new_price_holdout | 97 / -87.48 | 93 / -74.25 | 0.6892 |


OR retained 17/19 closes in the actual-funded Sep–Oct recheck, net
improved -$9.69 -> -$2.31, but this period had already been observed.
On the genuinely new earlier price holdout, OR net -$74.25/93 vs
unfiltered V5 -$87.48/97; 1.5x stress -$110.41 vs -$123.33.
OR win rate 40.9%, PF 0.6892, drawdown 7.99%. Gross price return +$1.97,
modeled fee/reserve -$53.97, assumed funding -$22.26; no meaningful
price edge in this holdout. Actual funding is unknown for that period,
but net remains negative even if the funding proxy is removed.
No filter selected on the new holdout; no symbols removed post hoc.

**Decision:** V5.1 OR is less restrictive and modestly reduces some
historical losses but does not establish profitable expectancy. ADX-only
had the best nominal training net but failed validation; RVOL-only failed
training. Do not activate V5.1. All prior research versions remain
available, existing V3.2 PAPER preserved. No evidence for adding more
indicators on these observed data.

Full numeric results, hashes, quality gate counts and per-symbol values:
`docs/sentinel_v51_backtest_2026-12-25.json`.

## Reproduce

```sh
python scripts/sentinel_v5_fetch_bitget.py --start 2026-04-01T00:00:00Z --end 2026-12-25T07:00:00Z --out /tmp/v51-data
python scripts/sentinel_v41_fetch_funding.py --out /tmp/v51-funding
PYTHONPATH=app python scripts/sentinel_v51_backtest.py --data-dir /tmp/v51-data --funding-dir /tmp/v51-funding --report /tmp/v51-report.json
PYTHONPATH=app:. python -m unittest discover -s tests -p test_sentinel_momentum_runner_v51.py -v
```

Funding data is rolling; script explicitly verifies the prior V5 funding
hash, so archive the same source data for exact historical reproduction.
