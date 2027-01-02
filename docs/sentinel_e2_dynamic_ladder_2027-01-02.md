# Sentinel E2 Dynamic AVG V3 — PAPER
H1 Dow bias + M30 Dow alignment; M15 closed EMA9/21/55 pullback or reclaim, MACD 12/26/9 histogram recovery and session UTC VWAP. Existing fixed grid plan: max 5 levels with spacing max(0.5% of first entry, 0.85 × M15 ATR), stop 5 spacings from first entry, allocation margin targets 1/1/1/2/2 USDT at configured leverage (20x in replay), quantity rounded down. Price monitoring 60s idle / 15s active unchanged; 5-minute log cadence. No live orders.
Targets by count of filled positions: strictly greater than 1.20 / 0.80 / 0.80 / 0.60 / 0.40 R. R is active fill risk to common stop inclusive of modeled costs; the required net USD can grow with additional exposure despite lower R target. All filled positions close together, no partials. Plan is persisted at open. Existing E2 V2 basket retains 0.85R and its original planned additions; V1 retains 0.65R and no adds; E1–E6 migration drains under original exits without adds. No forced closure or new accounting reset.

## 30-day replay, Bitget BTCUSDT USDT-FUTURES
2026-12-03 11:35 KST through 2027-01-02 11:35 KST exclusively; 8,640 consecutive M5 bars + 2,670 warmup. $300 initial. Compared same H1/M30/M15 signal and grid sizing, fixed 0.85R versus dynamic targets. OHLC path assumptions O-H-L-C and O-L-H-C identical closed-trade results; the open-only stress test differs. Fees as paper model, no funding, order queue, slippage/tick-level execution, or out-of-sample validation.
| Scenario | N | W/L | WR | PF | Net USDT | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 0.85R OHLC | 28 | 20/8 | 71.43% | 1.259 | +4.0102 | 2.939–3.005% |
| Dynamic V3 OHLC | 25 | 18/7 | 72.00% | 1.085 | +1.1581 | 3.011% |
| Fixed 0.85R open-only | 24 | 15/9 | 62.50% | 0.716 | -5.9951 | 5.031% |
| Dynamic V3 open-only | 22 | 15/7 | 68.18% | 0.926 | -1.0986 | 3.894% |

Dynamic OHLC count breakdown: 1 fill 8 TP/0 SL; 2 fills 2/0; 3 fills 1/0; 4 fills 3/0; 5 fills 4/7. Five-fill baskets net -10.6034 USDT. Avg win +0.8227, avg loss -1.9500. Max planned loss 4.1445 USDT; no open basket at replay end. New policy improves the open-only stress replay and slightly raises OHLC WR but reduces OHLC net and PF. No proof of superior expected return. User-selected policy remains PAPER.
Replay: python scripts/replay_e2_dynamic_ladder.py candles.jsonl results.json
