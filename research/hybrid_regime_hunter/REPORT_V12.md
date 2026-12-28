# Hybrid Regime Hunter V1.2 — Single TP cost sensitivity

Same frozen Bitget 99,072 M5 candles as V1.1, 4 symbols, 60 days through Dec 27 00:00 UTC exclusive, last 30 separately; repeated exploratory data, no independent holdout. M15 Flex score entries, H1 regime, same risk budget $1.50 including estimated costs, notional cap $400, fixed 100% TP at 1.35R or 1.50R, no partial or trailing; stop and 24h time exit retained. Cost gate checked both signal and next-open fill when enabled. OFF removes the gate only, not fees or slippage. 0.06% fee and 0.02% slippage each side, no funding, closed-equity DD on four independent $300 sleeves, not shared account. Conservative stop-first on ambiguous 5m bar.

## Eight configurations
| Cost cap | TP R | Period | Trades | WR% | Net R | Net USDT | PF | Closed DD% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.20 | 1.35 | 60D | 32 | 56.25 | 6.8744 | 9.0698 | 1.4552 | 0.727 |
| 0.20 | 1.35 | REC30 | 13 | 69.23 | 6.4625 | 8.5469 | 2.4495 | 0.2459 |
| 0.20 | 1.5 | 60D | 31 | 54.84 | 8.2207 | 10.863 | 1.5452 | 0.5878 |
| 0.20 | 1.5 | REC30 | 13 | 61.54 | 5.3148 | 7.0877 | 1.9617 | 0.2459 |
| 0.25 | 1.35 | 60D | 35 | 57.14 | 8.0072 | 10.4252 | 1.4873 | 0.7262 |
| 0.25 | 1.35 | REC30 | 13 | 69.23 | 6.4625 | 8.5469 | 2.4495 | 0.2459 |
| 0.25 | 1.5 | 60D | 34 | 55.88 | 9.6538 | 12.586 | 1.5883 | 0.587 |
| 0.25 | 1.5 | REC30 | 13 | 61.54 | 5.3148 | 7.0877 | 1.9617 | 0.2459 |
| 0.35 | 1.35 | 60D | 52 | 53.85 | 5.4664 | 7.3232 | 1.2121 | 1.0675 |
| 0.35 | 1.35 | REC30 | 20 | 65.0 | 7.1143 | 9.2726 | 1.9025 | 0.4894 |
| 0.35 | 1.5 | 60D | 51 | 52.94 | 8.3137 | 10.8684 | 1.3148 | 0.8945 |
| 0.35 | 1.5 | REC30 | 20 | 60.0 | 6.5669 | 8.5116 | 1.7245 | 0.4894 |
| OFF | 1.35 | 60D | 67 | 49.25 | -5.2642 | -2.5123 | 0.9483 | 1.2281 |
| OFF | 1.35 | REC30 | 27 | 51.85 | -0.5094 | 1.907 | 1.1015 | 0.6103 |
| OFF | 1.5 | 60D | 66 | 48.48 | -1.6663 | 1.7596 | 1.0362 | 0.9133 |
| OFF | 1.5 | REC30 | 27 | 48.15 | -0.9067 | 1.3121 | 1.0647 | 0.6103 |

## Per-symbol sensitivity, TP 1.50R
| Symbol | Cost cap | Trades | WR% | Net R | Net USDT | PF | Closed DD% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BTCUSDT | 0.20 | 12 | 50.0 | 2.0076 | 2.5829 | 1.3187 | 1.4725 |
| BTCUSDT | 0.25 | 13 | 46.15 | 0.8328 | 1.1129 | 1.1162 | 1.6254 |
| BTCUSDT | 0.35 | 21 | 42.86 | -1.6983 | -1.804 | 0.893 | 3.0998 |
| BTCUSDT | OFF | 24 | 37.5 | -6.4087 | -6.2065 | 0.7044 | 4.0832 |
| SOLUSDT | 0.20 | 12 | 66.67 | 6.6525 | 8.6859 | 2.4653 | 0.9766 |
| SOLUSDT | 0.25 | 13 | 69.23 | 7.9686 | 10.3154 | 2.7402 | 0.9714 |
| SOLUSDT | 0.35 | 17 | 58.82 | 5.4605 | 7.35 | 1.7131 | 1.0836 |
| SOLUSDT | OFF | 21 | 57.14 | 4.7231 | 6.6494 | 1.5043 | 1.2713 |
| XAUUSDT | 0.20 | 0 | N/A | 0.0 | 0.0 | N/A | 0.0 |
| XAUUSDT | 0.25 | 1 | 100.0 | 1.2917 | 1.5634 | N/A | 0.0 |
| XAUUSDT | 0.35 | 4 | 75.0 | 2.5426 | 2.9385 | 3.0073 | 0.4854 |
| XAUUSDT | OFF | 8 | 50.0 | -1.4905 | -0.2982 | 0.9468 | 0.8968 |
| CLUSDT | 0.20 | 7 | 42.86 | -0.4394 | -0.4058 | 0.9311 | 0.9731 |
| CLUSDT | 0.25 | 7 | 42.86 | -0.4394 | -0.4058 | 0.9311 | 0.9731 |
| CLUSDT | 0.35 | 9 | 55.56 | 2.009 | 2.3838 | 1.4047 | 0.9642 |
| CLUSDT | OFF | 13 | 53.85 | 1.5098 | 1.6149 | 1.1836 | 1.4831 |

## Stress (fee and slippage multiplier, cost rechecked)
| Configuration | Multiplier | Period | Trades | WR% | Net R | Net USDT | PF | Closed DD% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unified025 | 1.0 | 60D | 34 | 55.88 | 9.6538 | 12.586 | 1.5883 | 0.587 |
| unified025 | 1.0 | REC30 | 13 | 61.54 | 5.3148 | 7.0877 | 1.9617 | 0.2459 |
| unified025 | 1.5 | 60D | 23 | 56.52 | 6.1697 | 7.7815 | 1.5559 | 0.3676 |
| unified025 | 1.5 | REC30 | 8 | 62.5 | 3.1153 | 4.1097 | 1.9348 | 0.1225 |
| unified025 | 2.0 | 60D | 11 | 63.64 | 4.4702 | 5.4605 | 1.9282 | 0.3662 |
| unified025 | 2.0 | REC30 | 4 | 75.0 | 2.7622 | 3.5137 | 3.3977 | 0.1216 |
| unified035 | 1.0 | 60D | 51 | 52.94 | 8.3137 | 10.8684 | 1.3148 | 0.8945 |
| unified035 | 1.0 | REC30 | 20 | 60.0 | 6.5669 | 8.5116 | 1.7245 | 0.4894 |
| unified035 | 1.5 | 60D | 33 | 54.55 | 6.3158 | 7.911 | 1.3714 | 0.5999 |
| unified035 | 1.5 | REC30 | 13 | 61.54 | 4.4966 | 5.732 | 1.7833 | 0.2443 |
| unified035 | 2.0 | 60D | 27 | 51.85 | 2.2673 | 2.9363 | 1.1603 | 0.4905 |
| unified035 | 2.0 | REC30 | 11 | 54.55 | 1.312 | 1.9072 | 1.2622 | 0.2428 |
| mixed_exploratory | 1.0 | 60D | 38 | 60.53 | 14.5278 | 18.2207 | 1.8519 | 0.7055 |
| mixed_exploratory | 1.0 | REC30 | 16 | 62.5 | 6.5657 | 8.4628 | 1.958 | 0.3679 |
| mixed_exploratory | 1.5 | 60D | 22 | 54.55 | 4.7563 | 6.1511 | 1.4399 | 0.4892 |
| mixed_exploratory | 1.5 | REC30 | 5 | 80.0 | 4.1966 | 5.4754 | 4.744 | 0.1213 |
| mixed_exploratory | 2.0 | 60D | 13 | 53.85 | 1.8483 | 2.5682 | 1.2927 | 0.2451 |
| mixed_exploratory | 2.0 | REC30 | 5 | 60.0 | 1.4888 | 2.0604 | 1.7059 | 0.2422 |

## Conclusion
- Unified 0.25R / TP 1.50R: 34 trades +9.65R PF 1.59; 2x cost +4.47R/11 trades. Best overall fixed cap 60d net among tested single-TP variants. Unified 0.35R: 51 trades +8.31R PF 1.31, XAU four trades +2.54R. OFF 66 trades but −1.67R net R and PF 1.04 (dollar/R sign differs from varying R sizes); 1.35R OFF loses in both dollars and R. Do not remove gate.
- Per-symbol exploratory selection from same data (BTC .20, SOL .25, XAU .35, CL .35; TP 1.50R) 38 trades, +14.53R, PF 1.85, 60.53% win rate; last 30 +6.57R/16; 2x stress +1.85R/13. This is hindsight-selected and requires fresh validation, not deploy. Unified 0.25 more robust under 2x cost, but too few XAU trades. If frequency matters, unified .35 has 51 samples but lower quality.
- Nine causal, stop priority, next-open, single-target, cost and room tests passed. No live orders or production change.

## Reproduce
From previous V1.1 directory, same data manifest. Run python single_tp.py; python single_stress.py; python -m unittest -v test_single_tp.py test_research.py.
