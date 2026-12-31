# V5.2 chief council — offline prototype evaluation (2026-12-31 UTC)

This is a research branch, **not** the live trading implementation. Production
at time of review was commit 3425b4ebbf693c122f5a88270076f7a625cd5c4d.
No execution settings, live positions, or production branch were modified.

## Policy under evaluation

EMA Momentum V3.2 is the chief; Trend Hunter V2.3, Hybrid Regime V2.0,
Fibonacci V5.3 and SMC Reversal V1.3 are peer engines. A valid entry setup
(the origin's score must be +/-1) needs 3/5 directional ballots for EMA,
or 4/5 for a peer. Bias-only ballots cannot originate orders. EMA gets
precedence when eligible; otherwise the first eligible peer is selected.
Directional ballots are equal-weight, with weak bias below absolute 0.5
abstaining. SHOCK veto applies to entry. Exit vote threshold is 3/5 opposing
for every origin; no chief privilege. These are research prototypes in
v52_research.py, not upgrades of the complete production engine implementations.

## Data and settings

Bitget public historical candles and funding, BTC/SOL/CL/XAU; evaluation
2026-12-15 00:00 to 2026-12-31 00:00 UTC; pre-window warm-up data available.
M15 closed signals and M5 execution candles; production session helper.
Approximate 0.06% fee + 0.01% slippage per side; risk target $3 including
estimated cost with $400 notional ceiling; max two positions and no same-side
BTC/SOL pair. Cost screen 0.25R and modeled net-RR screen 1.05. TP1 1.22R
60%, TP2 2R, BE+0.15R after TP1; stop checked before targets in same bar.
Additional profit-lock guard disabled for these comparisons. In the chief+
health variant, 3/5 opposing directional votes on completed M15 are used
without M5 fast exit. This simplified health replay is not production
position-health or shock confirmation. All amounts below are modeled
USDT, not actual account history.

| Prototype replay | Trades | Win rate | Net | Max realized DD | PF |
|---|---:|---:|---:|---:|---:|
| Any origin 3/5 directional, no extra health exit | 57 | 52.6% | +7.33 | 20.41 | 1.09 |
| Weighted prototype, no extra health exit | 52 | 50.0% | -4.07 | 20.96 | 0.95 |
| Chief 3/5, peers 4/5, no extra health exit | 48 | 41.7% | -23.27 | 32.03 | 0.72 |
| Chief 3/5, peers 4/5, M15 health 3/5 | 56 | 37.5% | -31.82 | 38.03 | 0.66 |

Allowing weaker 0.25 bias ballots produced the same chief/no-health result
in this window. Breakdown for chief+health (not statistically robust):

| Origin | Trades | Win rate | Net |
|---|---:|---:|---:|
| EMA | 8 | 62.5% | +8.73 |
| TH | 9 | 44.4% | +1.16 |
| REGIME | 37 | 32.4% | -35.81 |
| FIB | 2 | 0.0% | -5.90 |
| SMC | 0 | N/A | N/A |

| Symbol | Trades | Win rate | Net |
|---|---:|---:|---:|
| BTC | 16 | 37.5% | -8.24 |
| SOL | 22 | 27.3% | -29.22 |
| CL | 12 | 66.7% | +14.97 |
| XAU | 6 | 16.7% | -9.32 |

## Validation and disposition

Run `python -m unittest test_v52_chief_research test_v52_research`:
6 tests passed, including exhaustive 9^5 vote configurations in the chief
policy test. The replay compares the same prototype feature set across
council policies; **the first row is not an exact production V3.1B baseline**.
Candle resolution, synthetic fills, short evaluation history, funding
history, approximate stops and costs, and absence of real exchange order
lifecycle, min size, tick, exchange API and production safeguards limit
conclusions. There is no out-of-sample proof of profitability. Do not
deploy these prototypes live on the strength of this test. The main
research priority is the high loss concentration in the REGIME origin and
SOL, not merely increasing the vote threshold.
