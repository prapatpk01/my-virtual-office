# Sentinel V6.0 Adaptive Trend Pullback — research candidate

**Production remains V3.2 PAPER.** This pure engine is not wired to order
router; the public-data scripts submit no orders and use no private keys.

## Rules

1. Closed **1H EMA9 vs EMA21 + confirmed Market Structure** (two wing bars
   each side, all finalized). LONG needs EMA9>EMA21 and higher highs plus
   higher lows, SHORT inverse. Latest swing age <=24 hours and close
   must not break the last structure pivot. Mixed alignment waits.
   ADX14 (Wilder) on closed H1 is calculated for quality, not a duplicate
   mandatory direction gate. H1 true-range shock >3.5 times prior ATR
   blocks. No separate 4H EMA stack.
2. Closed **15M pullback to EMA9/21 zone** from preceding closed candle,
   zone evaluated with 0.15 ATR tolerance and <=0.60 ATR penetration.
   Invalidation if materially closes through zone or breaks H1 structural
   low/high. Rejection: directional body >=0.10 ATR and close in
   favorable 40% of candle. Micro BOS: directional close past previous
   two closed 15M highs/lows. No chase >1.35 ATR beyond zone boundary.
3. **Quality:** H1 ADX14 >=20 **or** M15 relative volume >=1.15
   (current closed volume vs mean previous 20). No AND requirement or
   extra ROC/CHOP. A filter cannot produce a new signal.
4. Predeclared entry variants (same direction/quality/risk/exits):
   - direct_rejection: current 15M bar touches, rejects and breaks.
   - staged_pullback: touch within last four closed 15M bars, valid
     rejection somewhere since touch and micro break on current bar.
   - staged_no_quality diagnostic: same staged setup without volume/ADX,
     not eligible for model selection.
5. Candidate priced at next 15M opening quote (market-fill proxy),
   reject gap >0.5 M15 ATR from signal close or >0.25 ATR back through
   micro level. Stop beyond pullback extreme plus 0.15 M15 ATR, with
   floor max(1.2 M15 ATR, 0.65 H1 ATR), cap 2.5% price, reference net RR
   >=1.15 using 2.5R hypothetical runner target. No risk widening just to
   pass fees. TP1 1.5R trim 50% then ratchet stop to BE+0.15R and trail
   Chandelier22/3 ATR14 on *closed H1* only. No fixed TP2. Existing V5
   48h no-follow-through rule and 4h cooldown retained.

Shared V5 portfolio simulator: $1,000 equity, <=$20 margin/position,
<=20x leverage, <=0.5% risk/trade including modeled costs, max2,
BTC/SOL same direction block, daily 2% entry gate. Conservative intrabar
adverse-first and no retroactive TP1-lock gap. 15M OHLC market-open proxy
cannot reproduce historical orderbook, exact spread/slippage/latency,
mark price or liquidation. Fee 0.06% each side +0.06% roundtrip reserve;
cost stress 1.5x; actual recent funding at settlement timestamp using
15M open as mark proxy. Crypto 24/7; commodities weekly FX session
approximation, no historical holiday calendar. No real orders.

## Data and validation protocol

71,699 genuine 15M Bitget price rows, no gaps *within available coverage*:
44,272 known rows Sep1–Dec25 07:00 UTC (11,068 per asset), and 27,427
new Jan–Mar rows (8,640 each BTC/SOL/XAU plus 1,507 CL). The endpoint did
not provide CL before Mar16 07:15 UTC within the new window; earliest
available returned bar verified by pagination. CL allowed only after
data and indicator warmup, no interpolated candles and no assumed earlier
CL market. V6 actual-funded known windows use 1,620 recent actual funding
records. January–March actual funding is beyond API availability;
modeled 0.03% debit per observed recent settlement cadence, 1.5x in stress,
not true historic funding nor guaranteed worst-case bound.

Lock variants before observing Jan–Mar price-holdout metrics. Calibration
Oct11–Nov20 and validation Nov20–Dec15 use the already-observed windows
for exploratory comparison. Same V5 observed qualification:
>=30/20 trades, both net and 1.5x stress positive, both PF>1.1, max DD<8%.
Select by worst-window expectancy R score less drawdown penalty.
Sep27–Oct11 and Dec15–25 known rechecks are not fresh. Jan10–Apr1 is new
price-only holdout; earlier dates warm up indicators. No model can be
promoted absent a fresh actual-funded sample and adequate forward PAPER
observations.

## Actual results — 2026-12-25

| Entry | Calibration trades/net | Validation trades/net | 1.5x cost cal/val |
|---|---:|---:|---:|
| direct_rejection | 54 / -32.09 | 40 / -54.22 | -50.95 / -66.98 |
| staged_pullback | 63 / -25.71 | 47 / -33.65 | -47.52 / -47.91 |


Both failed observed qualification. No-quality diagnostic staged:
75/-$42.26 calibration, 51/-$29.52 validation. ADX/RVOL OR improved
calibration but did not create consistent profit.

Exploratory `staged_pullback` locked before preparing the Jan–Mar data.

| Window | Trades | Wins | Net USD | PF | Max DD | 1.5x net |
|---|---:|---:|---:|---:|---:|---:|
| Calibration | 63 | 28 | -25.71 | 0.7800 | 4.04% | -47.52 |
| Validation | 47 | 19 | -33.65 | 0.6851 | 4.91% | -47.91 |
| Recent observed | 24 | 13 | -12.78 | 0.6863 | 2.48% | -20.57 |
| Actual-funded observed Sep–Oct | 13 | 5 | -3.71 | 0.8481 | 1.97% | -8.38 |
| New Jan–Mar price holdout | 139 | 58 | -70.27 | 0.7756 | 12.72% | -122.78 |


Jan–Mar model gross price PnL +$38.19, fee/reserve -$96.62, assumed
funding debit -$11.84, net -$70.27. Even discarding the assumed funding
debit gives -$58.43. Average position duration 6.42 hours, avg win $4.19,
avg loss $3.87, win rate 41.7%, 58 TP1 hits. More trades but insufficient
price edge relative to costs, not a risk/indicator count solution.
By symbol BTC 49/-$57.55; SOL 58/+$1.56; XAU 25/-$3.90; CL 7/-$10.38.
The CL comparison is limited by its short available history, do not
remove assets retrospectively based on holdout losses.

**Decision:** no qualification, no activation. Existing Sentinel V3.2
PAPER remains untouched. Do not continue parameter changes to fit these
already-observed windows; genuinely new data and a cost-aware independent
hypothesis would be necessary. Results not a promise of profitability.

Full report `docs/sentinel_v6_backtest_2026-12-25.json`, including all
data hashes, actual funding hashes, price gross, modeled costs, reasons,
symbol results and profile metrics.

## Reproduce

```sh
python scripts/sentinel_v6_fetch_bitget.py --out /tmp/v6-data
python scripts/sentinel_v41_fetch_funding.py --out /tmp/v6-funding
PYTHONPATH=app python scripts/sentinel_v6_backtest.py --known-dir /tmp/v6-data/known --fresh-dir /tmp/v6-data/independent --funding-dir /tmp/v6-funding --report /tmp/v6-report.json
PYTHONPATH=app:. python -m unittest discover -s tests -p test_sentinel_adaptive_pullback_v6.py -v
```

Funding API is rolling; archive matched source data for exact replay.

## Follow-up exit study

See [V6 exit ablation](sentinel_v6_exit_research.md) for fixed single 1.8R and two-target 1.25R/2R comparison. Neither qualifies, all windows are observed and no live/PAPER router changes.
