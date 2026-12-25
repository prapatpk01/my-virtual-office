# Sentinel Adaptive Market Engine V4 — research candidate

**Production remains Sentinel V3.2 PAPER. This candidate is not wired to the order router.** No private Bitget credentials or orders were used. A strategy that is merely better than a losing baseline is not necessarily profitable.

## One engine, mutually exclusive routing

- **Trend pullback**: H1 EMA20 slope and supported market structure classify direction; M15 confirmed impulse plus Fibonacci zone OR order block, VWAP OR trendline confluence, and directional micro confirmation. Stop behind structural invalidation. No compulsory all-indicator stack.
- **Volatility breakout**: recent BB bandwidth percentile + break of 20-bar structure, relative volume and controlled retest/continuation. Cannot oppose a confirmed H1 trend. Takes precedence only when compression and a valid directional break are present.
- **Liquidity reversal**: neutral H1/range, sweep of prior range extreme at outer BB or volume value area, reclaim and reversal confirmation. No naked band touch. Reversal target room is capped by the other range edge.
- Shared risk: structurally anchored stop + M15/H1 volatility buffer, 2.5% price cap, 50% TP1 at 1.5R, TP2 2.0–3.0R limited by observed range/impulse projection, net RR ≥1.15 after explicit fees and reserve. Profiles vary stop buffer, confirmation, volume threshold, target cap, holding horizon and enabled modules. Profile is selected from calibration and chronological validation only. Failed risk gate means no trade, not loosen fees.

## Walk-forward evidence (2026-12-25)

Public Bitget Classic USDT-FUTURES 5m candle API: 35,700 recent rows plus 20,000 earlier independent rows, four symbols (BTC, SOL, XAU, CL). Aggregate only complete 15m / 1h candles, use 5m bars for conservative limit/stop/target proxy. Calibration Nov 27–Dec 10, validation Dec 10–16, latest Dec 16–25; independent older period Nov 9–24. All UTC. $1,000 model account, ≤$20 margin, ≤20x, risk ≤0.5%, max 2 positions, BTC/SOL same-direction constraint, daily loss ≤2%, modeled default FX-week entry gate. Fee 0.06% each side + 0.06% reserve; 1.5x cost stress also calculated. Stop-first on ambiguous bars. End-of-window marked positions are liquidated at the last observed close. Not exact exchange fills, order book, funding, latency or audited full portfolio engine.

First ten profiles evaluated on calibration/validation; no two-window positive profile. `reversal_only` was exploratory best and the initial unseen latest period gave +$6.41 over 7 closes; calibration and validation were both negative. A second five-profile research pass included module-specific time horizon, more stringent risk/reward and a corrected weekly gate/open-time exit. Latest period had already been observed, so its retest is **not** a fresh holdout; the older Nov 9–24 window was kept independent of all parameter selection.

| Window | V3.2 approx | V4 exploratory `reversal_patience` |
|---|---:|---:|
| Calibration | -$99.86 / 105 | -$1.35 / 29 |
| Validation | -$18.13 / 49 | +$2.11 / 8 |
| Latest recheck | -$56.13 / 63 | +$4.80 / 6 |
| Older independent | not compared | -$15.11 / 11 |

The latest V4 recheck PF 1.638, DD 0.661%, 3/6 wins and +$2.85 with 1.5x costs do not establish an edge. Older independent PF 0.40 and negative net, and calibration slightly negative. **No profile qualified.** The reversal-patience profile is a research lead only, not a recommendation or guarantee. Trend and breakout remain implemented but were not selected. Keep V3.2 PAPER active; do not activate V4 in its current state or switch LIVE. Require profitable calibration/validation, at least two separate independent samples with sufficient trades and positive expectancy under cost stress, then a forward PAPER trial before promotion.

Exact original results and candle hashes: `docs/sentinel_v4_backtest_2026-12-25.json`.

**Replay correction (V4.1 research):** re-tested identical 55,700 candle rows, all eight original file hashes matched. Corrected intrabar TP1/new-lock ordering and same-bar portfolio capacity. Locked V4 results unchanged, all 15 profiles remain unqualified. V3.2 corrected baseline: calibration 99 closes / -$92.51 / PF 0.466; validation 47 / -$23.34 / PF 0.667; latest 62 / -$69.11 / PF 0.376. Original JSON and table are retained for audit, not current corrected estimates. See [V4.1 research](sentinel_v41_research.md). No production logic changed. Subsequent pagination audit also found 24 missing rows per symbol in the original older window; the locked V4 profile with repaired exact OHLCV remains negative: 14 closes, -$13.83, PF 0.528. No tuning after independent evaluation.

## Reproduce

```
python scripts/sentinel_v4_fetch_bitget.py --end 2026-12-25T05:45:00Z --days 45 --out /tmp/v4-data
PYTHONPATH=app python scripts/sentinel_v4_backtest.py --data-dir /tmp/v4-data --cache /tmp/v4-recent-cache.pkl --baseline --report /tmp/v4-report.json
python scripts/sentinel_v4_fetch_bitget.py --end 2026-11-24T06:00:00Z --days 18 --history --out /tmp/v4-older
PYTHONPATH=app python scripts/sentinel_v4_backtest.py --data-dir /tmp/v4-older --cache /tmp/v4-older-cache.pkl --locked-profile reversal_patience --report /tmp/v4-independent.json
```

Availability of historical public endpoint rows can change; compare hashes and time windows. Use only a locally generated trusted feature cache; remove cache before running against different input or altered implementation. This prototype never creates orders or changes Railway configuration.
