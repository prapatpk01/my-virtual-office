# Sentinel E2 Dynamic AVG V3.1 — Adaptive Recovery PAPER
New basket uses H1 Dow bias, aligned M30 Dow context, closed M15 EMA9/21/55 pullback/reclaim and MACD 12/26/9 histogram recovery. Session VWAP is not a new-entry filter and is not calculated for new E2 signals. Volatility guard, 5-slot fixed price plan, common SL, 20x configured leverage and margin targets 1/1/1/2/2 unchanged. Grid spacing max(0.5% first entry, 0.85 ATR) and stop 5 spacings from first fill.
For slots 2–5 require original adverse grid price AND fee-adjusted active basket R <= -0.30/-0.40/-0.55/-0.72 AND elapsed time since prior fill >= 5/5/15/15 minutes. Only one add per price poll; no retroactive multi-fill. Use actual sampled PAPER price, quantity capped by original quantity, per-leg planned inclusive stop risk and margin target; actual margin/risk shown in stats. Original fixed stop never expands. TP is strictly > 1.20/0.80/0.80/0.60/0.40 R by number of fills; close entire basket. TP/SL checks continue every 15s while active; no order placement. V3 and older E2 persisted baskets retain original add and TP plans. Legacy E1–E6 drainage still uses historical M5/VWAP settlement; pending $300 accounting reset applies only after flat. No forced closure.

## 30-day replay
Consecutive Bitget BTCUSDT USDT-FUTURES M5, 2026-12-03 11:35 KST to 2027-01-02 11:35 KST exclusively (8,640 evaluation + 2,470 warmup bars), initial $300. Entry setup on closed M15; same production logic, both OHLC ordering assumptions and open-only stress. Estimated round-trip cost included; no funding, actual order queue, tick-level timing or out-of-sample validation. Intrabar timestamps are approximate for elapsed-time gates.
| Scenario | Closed | W/L | PF | Net USDT | Max DD |
| --- | ---: | ---: | ---: | ---: | ---: |
| V3 OHLC | 25 | 18/7 | 1.085 | +1.1581 | 3.011% |
| V3.1 VWAP O-H-L-C | 25 | 18/7 | 1.196 | +2.3609 | 3.129% |
| V3.1 VWAP O-L-H-C | 25 | 18/7 | 1.164 | +2.0305 | 3.237% |
| V3.1 no VWAP O-H-L-C | 26 | 19/7 | 1.272 | +3.2657 | 2.836% |
| V3.1 no VWAP O-L-H-C | 26 | 19/7 | 1.238 | +2.9353 | 2.943% |
| V3 open-only | 22 | 15/7 | 0.926 | -1.0986 | 3.894% |
| V3.1 VWAP open-only | 23 | 15/8 | 1.003 | +0.0410 | 3.080% |
| V3.1 no VWAP open-only | 24 | 16/8 | 1.056 | +0.7382 | 2.852% |
With VWAP 98 qualifying M15 setups; without 100. The 26 closed-round result has 8/0 TP/SL at one fill, 2/0 at two, 2/0 at three, 3/1 at four, 4/6 at five. Modest evidence in this sample, not proof of superior future performance. Selected no-VWAP V3.1 PAPER only. 
Replay: python scripts/replay_e2_recovery_v31.py candles.jsonl results.json
