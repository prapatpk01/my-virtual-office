# Sentinel V5.0 Momentum Runner — research candidate

**Production is Sentinel V3.2 PAPER.** No V5 code is wired to the live/PAPER
order router. The pure engine and public-data research scripts do not call
private APIs, Telegram, or execute orders.

## Hypothesis and rules (frozen prior to independent results)

One Donchian momentum trigger for all three exit variants. Price action
rather than voting between overlapping indicators.

- Entry: H1 closed price beyond the **previous** 24 closed-hour high or low.
  Current bar is excluded from the channel. Closed 4H EMA20 slope normalized
  by ATR and price relative to EMA form a light context veto; a strong
  opposite context blocks the candidate, neutral is permitted. Current
  H1/4H true-range shock >3.5 times prior ATR and a close >0.75 ATR beyond
  breakout level are blocked.
- Market-entry proxy at the first subsequent 15M bar's observed open,
  rejected if deviation from signal close >0.5 H1 ATR or price has fallen
  back >0.1 ATR through breakout level; recheck structure, risk and cost.
  No delayed chasing.
- Initial SL: farther of 1.5 prior H1 ATR or the adverse extreme of last
  three H1 candles with 0.15 ATR buffer. Risk distance <=2.5% price. Reference
  net RR >=1.15 using TP1 1.5R (50%) plus hypothetical 2.5R runner, fees and
  reserve; reference is not a target guarantee.
- All exit variants: TP1 1.5R, 50% trim, lock remaining stop at BE+0.15R.
  If 48h pass without TP1 and progress <0.5R, exit at observed opening price.
  Four-hour cooldown after full close. Only one open position per symbol.
- **Fixed TP2:** exit runner at 2.5R.
- **Chandelier Runner:** after TP1, ratchet stop based on completed 22 H1
  highs/lows and 3 ATR14; no fixed TP2.
- **Donchian Runner:** after TP1, ratchet stop to adverse extreme of last
  ten completed H1 bars; no fixed TP2.
- Stop ratchets one way; only finalized hours. Existing stop first on
  ambiguous 15M bars, then TP1 and conservative new-lock ordering. A new
  lock cannot execute at the earlier opening quote. An already-active gap
  stop fills at the next bar open. Slots/margin are reserved through the
  bar; no uncertain intrabar capital recycling. No look-ahead.

Paper assumptions: $1,000 portfolio, <=$20 margin/position, <=20x leverage,
risk <=0.5% equity including expected stop transaction costs, max two
positions, BTC/SOL same-direction block, 2% daily-loss entry gate. Actual
funding timestamps and rates for covered windows; 15M open approximates
settlement mark. Crypto 24/7; commodity weekly FX session approximation
(Fri 17:00–Sun 13:00 New York blocked), no historical holiday calendar. Fee
0.06% each side + execution reserve 0.06% round trip; 1.5x combined cost
stress. Older historical rates beyond provider coverage are unavailable:
explicit 0.03% cost debit at the observed settlement cadence regardless of
side, stressed 1.5x. This is a scenario, NOT actual funding or a proven
upper bound. 15M OHLC cannot identify exact intrabar sequence, bid/ask,
mark/liquidation/latency, or orderbook fills. Results are simulations, not
exchange account PnL.

## Evidence

68,080 real Bitget public 15M candles: 17,020 each BTC/SOL/XAU/CL,
2026-07-01 00:00 UTC to 2026-12-25 07:00 UTC exclusive, strict 0 gaps, no
interpolation. 1,620 historical funding settlements (coverage Sep 26 to
Dec 25; 8h BTC/SOL, 4h XAU/CL). Source manifest and all metrics in
`docs/sentinel_v5_backtest_2026-12-25.json`.

Predeclared selection: Oct 11–Nov 20 calibration and Nov 20–Dec 15
validation; require >=30/20 closes, both net positive, both PF >1.10,
positive net under 1.5x cost stress, drawdown <8%. Pick highest
worst-window expectancy R score penalizing drawdown among qualifying
profiles, or exploratory leader if none qualify. Lock before independent
tests. Sep 27–Oct 11 is the fresh performance test with actual funding;
July 10–Sep 26 is older fresh price data with stated fee proxy (not
actual funding). Oct 1–11 had served as V4.1 warmup, not performance
selection; Dec 15–25 was already observed and is only a recheck. Promotion
additionally requires >=15 independent closes, positive normal/stress
net, PF >1.10, and positive older proxy and observed recent results. A
pass would only be a candidate for additional forward PAPER observation.

| Exit variant | Calibration closes / net | Validation closes / net | Calibration 1.5x | Validation 1.5x |
|---|---:|---:|---:|---:|
| fixed_tp2 | 57 / $-10.64 | 34 / $+34.72 | $-26.87 | $+23.15 |
| chandelier_runner | 52 / $+3.13 | 34 / $+38.34 | $-12.54 | $+27.27 |
| donchian_runner | 51 / $-1.56 | 33 / $+42.69 | $-16.85 | $+31.30 |


Selected exploratory `chandelier_runner` (<strong>not qualified</strong>).
It improved nominal calibration and validation relative to fixed TP2,
but stress-test profitability and independent performance failed.

| Window | Trades | Win rate | Net USD | PF | Max DD | 1.5x cost net |
|---|---:|---:|---:|---:|---:|---:|
| Calibration | 52 | 44.2% | +3.13 | 1.0254 | 4.50% | -12.54 |
| Validation | 34 | 58.8% | +38.34 | 1.5635 | 2.65% | +27.27 |
| Observed recent | 14 | 42.9% | -12.26 | 0.6035 | 2.16% | -15.39 |
| Fresh actual funding | 19 | 42.1% | -9.69 | 0.7592 | 2.40% | -15.07 |
| Older proxy funding | 85 | 37.6% | -39.24 | 0.8025 | 7.17% | -80.80 |


Independent actual funding window: gross price PnL +$0.62, fee/reserve
-$10.79, actual funding +$0.48, net -$9.69. Eight wins / 19,
average win $3.82 vs average loss $3.66; only 7 TP1s. Weak price edge in
this window, not only high fees. Independent older price test gross +$44.41,
fee/reserve -$51.95, assumed funding -$31.69, net -$39.24. Even excluding
that assumed debit, gross less modeled fees/reserve is negative.

In fresh actual portfolio: BTC +$5.02 / 3, SOL +$3.01 / 4,
XAU -$9.00 / 6, CL -$8.72 / 6. These are small samples; don't remove
losing symbols after seeing holdout. Separate isolated-symbol diagnostics
(own independent $1,000 capital per asset) are in JSON and are not sums
or substitutes for constrained portfolio results.

**Decision:** none of the three rules qualified. Chandelier is a research
lead, not a proven profitable strategy or recommendation. No activation,
no exchange orders. Keep V3.2 PAPER unchanged. Further parameter mining on
these now-observed windows is not robust; use genuinely new forward data,
or a substantively different hypothesis.

## Reproduce

```sh
python scripts/sentinel_v5_fetch_bitget.py --start 2026-07-01T00:00:00Z --end 2026-12-25T07:00:00Z --out /tmp/v5-data
python scripts/sentinel_v41_fetch_funding.py --out /tmp/v5-funding
PYTHONPATH=app python scripts/sentinel_v5_backtest.py --data-dir /tmp/v5-data --funding-dir /tmp/v5-funding --report /tmp/v5-report.json
PYTHONPATH=app:. python -m unittest discover -s tests -p test_sentinel_momentum_runner_v5.py -v
```

Public funding history is rolling; match hashes and coverage, don't
silently substitute zero rates. Data endpoints: Bitget Classic
history-candles and history-fund-rate.
