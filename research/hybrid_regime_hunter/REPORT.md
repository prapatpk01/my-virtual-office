# Hybrid Regime Hunter V1.0 / V1.1 Flex — research only

## Data and methodology
- Four Bitget USDT-M perpetuals: BTC, SOL, XAU, CL. Public 5-minute candles, 24,768 unique consecutive rows per asset, 2026-10-02 to 2026-12-27 00:00 UTC exclusive. The first 26 days are indicator warmup; 60-day evaluation Oct 28–Dec 27; recent 30-day Nov 27–Dec 27.
- H1 regime: ADX >22, EMA50/200 separation ≥0.5 H1 ATR, matching slope and latest confirmed BOS; range ADX <20 and valid prior-day bracket; otherwise WAIT. Confirm pivots two bars later. Fib zones 0.50–0.618 (SOL/XAU deeper to 0.786), overlap with EMA50, broken structure, FVG or OB. Trend requires AOI reaction; Range requires edge sweep and micro BOS. All decisions use closed candles; lower timeframe 5m or 15m; fills at the next 5m open.
- V1.0: trend rejection/engulf + micro BOS, strict RVOL>1.2 or score 2 of 3 (volume, CMF, PA). V1.1 **exploratory after seeing V1.0**: trend acceptance of rejection/engulf OR prior PA plus micro BOS, completed Asia/London UTC 8h brackets preferred for range with prior-day fallback, volume score accepts RVOL>1.2 OR directional CMF. Same structural SL + 0.5 ATR. Do not call recent 30 days untouched validation after this redesign.
- Fees 0.06% per side, slippage 0.02% per side. Margin notional cap $400, fixed $1.50 initial stop-risk budget including estimated costs; one position per symbol, cooldown 30m, native TP1 1.5R (50%), runner TP2 2.2R or range opposing boundary, fee-aware BE after partial, 24h max hold. Ambiguous intrabar SL/TP resolved conservatively; gap through stop filled at unfavorable open. R reported net / initial price-distance risk. Each symbol simulated independently with $300 sleeve, aggregate closed-trade equity DD uses $1200. Not an account-wide shared-slot simulation, excludes funding, liquidation, orderbook and granular intrabar sequencing. Stress changes costs and rechecks gates.
- SHA256 input manifest: see manifest.json. No orders, no credentials, no bot integration or deployment.

## 60 days vs recent 30 days
| Variant | Period | Trades | WR % | Net R | Net USDT | PF | Closed DD % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| V1.0 5M-strict | 60D | 4 | 25.0 | -1.5556 | -2.0123 | 0.5467 | 0.37 |
| V1.0 5M-strict | VAL30 | 2 | 50.0 | 0.6312 | 0.9541 | 1.6476 | 0.1228 |
| V1.0 5M-score | 60D | 3 | 33.33 | -0.4172 | -0.5391 | 0.8183 | 0.2472 |
| V1.0 5M-score | VAL30 | 1 | 100.0 | 1.7696 | 2.4273 | N/A | 0.0 |
| V1.0 15M-strict | 60D | 6 | 16.67 | -3.8702 | -4.8691 | 0.3402 | 0.4925 |
| V1.0 15M-strict | VAL30 | 3 | 33.33 | -0.4829 | -0.4368 | 0.8518 | 0.1231 |
| V1.0 15M-score | 60D | 5 | 0.0 | -5.6815 | -7.3784 | 0.0 | 0.6149 |
| V1.0 15M-score | VAL30 | 1 | 0.0 | -1.1607 | -1.4698 | 0.0 | 0.1225 |
| V1.1 Flex 5M-strict | 60D | 11 | 27.27 | -4.0209 | -5.1729 | 0.5621 | 0.7005 |
| V1.1 Flex 5M-strict | VAL30 | 6 | 33.33 | -1.2582 | -1.5545 | 0.7366 | 0.2465 |
| V1.1 Flex 5M-score | 60D | 18 | 38.89 | -1.7614 | -2.3089 | 0.8578 | 0.9438 |
| V1.1 Flex 5M-score | VAL30 | 11 | 45.45 | 0.4222 | 0.6018 | 1.068 | 0.3691 |
| V1.1 Flex 15M-strict | 60D | 16 | 56.25 | 6.2068 | 8.19 | 1.7928 | 0.3052 |
| V1.1 Flex 15M-strict | VAL30 | 7 | 57.14 | 2.5011 | 3.4339 | 1.7761 | 0.2459 |
| V1.1 Flex 15M-score | 60D | 30 | 56.67 | 10.5343 | 13.7744 | 1.7467 | 0.5488 |
| V1.1 Flex 15M-score | VAL30 | 13 | 61.54 | 5.0132 | 6.7157 | 1.9113 | 0.2459 |

## Best exploratory candidate: V1.1 Flex M15-score
| Symbol/mode | Period | Trades | WR % | Net R | Net USDT | PF | Closed DD % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BTCUSDT | 60D | 12 | 50.0 | 2.9161 | 3.7914 | 1.4678 | 1.4714 |
| BTCUSDT | VAL30 | 9 | 55.56 | 3.0221 | 4.013 | 1.6806 | 0.9835 |
| SOLUSDT | 60D | 11 | 72.73 | 7.3025 | 9.3997 | 3.1112 | 0.9714 |
| SOLUSDT | VAL30 | 3 | 100.0 | 3.1305 | 4.1758 | N/A | 0.0 |
| XAUUSDT | 60D | 0 | N/A | 0.0 | 0.0 | N/A | 0.0 |
| XAUUSDT | VAL30 | 0 | N/A | 0.0 | 0.0 | N/A | 0.0 |
| CLUSDT | 60D | 7 | 42.86 | 0.3157 | 0.5832 | 1.099 | 0.9699 |
| CLUSDT | VAL30 | 1 | 0.0 | -1.1394 | -1.4731 | 0.0 | 0.491 |
| TREND | 60D | 19 | 63.16 | 10.3084 | 13.4342 | 2.3998 | 0.3685 |
| TREND | CAL30 | 11 | 45.45 | 1.4232 | 1.7599 | 1.2168 | 0.3685 |
| TREND | VAL30 | 8 | 87.5 | 8.8852 | 11.6743 | 8.8933 | 0.1233 |
| RANGE | 60D | 11 | 45.45 | 0.2259 | 0.3402 | 1.0384 | 0.5342 |
| RANGE | CAL30 | 6 | 66.67 | 4.0979 | 5.2988 | 2.79 | 0.1233 |
| RANGE | VAL30 | 5 | 20.0 | -3.872 | -4.9586 | 0.1582 | 0.4132 |

## Cost sensitivity (M15 Flex score)
| Cost multiplier | Period | Trades | WR % | Net R | Net USDT | PF | Closed DD % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1.0 | 60D | 30 | 56.67 | 10.5343 | 13.7744 | 1.7467 | 0.5488 |
| 1.0 | VAL30 | 13 | 61.54 | 5.0132 | 6.7157 | 1.9113 | 0.2459 |
| 1.5 | 60D | 14 | 50.0 | 1.9353 | 2.5827 | 1.2686 | 0.4903 |
| 1.5 | VAL30 | 5 | 60.0 | 1.7985 | 2.4842 | 1.8441 | 0.1225 |
| 2.0 | 60D | 3 | 33.33 | -0.5721 | -0.6674 | 0.7737 | 0.2458 |
| 2.0 | VAL30 | 1 | 100.0 | 1.7318 | 2.2819 | N/A | 0.0 |

## Cost gate 0.20 versus 0.25R
| Cap | Period | Trades | WR % | Net R | Net USDT | PF | Closed DD % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 60D | 30 | 56.67 | 10.5343 | 13.7744 | 1.7467 | 0.5488 |
| 0.2 | VAL30 | 13 | 61.54 | 5.0132 | 6.7157 | 1.9113 | 0.2459 |
| 0.25 | 60D | 33 | 57.58 | 12.6679 | 16.355 | 1.8211 | 0.5477 |
| 0.25 | VAL30 | 13 | 61.54 | 5.0132 | 6.7157 | 1.9113 | 0.2459 |

## Decision
- M15 Flex score is the stronger exploratory candidate. Trend drives nearly all profits; range deteriorates in the recent 30 days. SOL is relatively promising, BTC mixed by regime, CL weak, XAU has no 0.20R trades (12 cost blocks). Raising cap to 0.25 produces only one XAU win in the earlier period, not evidence of a stable route. Fees ×1.5 cut sample substantially; ×2 loses overall. No deploy. Need longer independent forward/PAPER data, test regime quality/range-specific improvements and real venue cost assumptions.
- Five tests pass: close alignment, causal context and signal prefix invariance, conservative stop priority, next-bar open. They do not prove profitability.

## Reproduce
Run python download_data.py (public market GET, same frozen date range), python research.py --variant baseline --output baseline_results.json, python research.py --variant flex --output flex_results.json, python stress.py, python sensitivity.py, python -m unittest -v test_research.py. Install pandas and numpy.
