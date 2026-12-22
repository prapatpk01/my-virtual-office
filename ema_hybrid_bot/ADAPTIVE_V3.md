# V3.0 Adaptive Trend, Momentum & Volume — PAPER research release

V3.0 is the default PAPER strategy for this service; set EMA_STRATEGY_VERSION=V2.2 (or V2/V1) to compare/rollback. No real execution is enabled. The Bitget execution, accounting, paper persistence, journal schema and TP1/TP2/BE are inherited unchanged. Existing open positions keep original metadata and risk. V3 state uses v30, separate from v22. Shared 30-minute cooldown (existing configuration) and closed-bar dedup remain.

1H EMA21/55 directional bias. ADX/CHOP and normalized EMA slope/gap classify strong/developing/weak/compression/sideway, not four separate mandatory quality gates. 15M EMA8/13/21: cross within three completed bars, recent pullback/rejection or prior 12-bar high/low breakout. Priority pullback > cross > breakout when simultaneous; weak allows pullback only; compression allows breakout only; sideway blocks. No independent SMC order nor confirmation wait. ROC9 + RVOL20 only; no MACD, RSI, MFI, OBV in production V3. RVOL is current completed bar volume divided by prior twenty completed bars, not directional volume. Data validity required.

Soft score 30 trend (alignment 10, slope 8, DI orientation 6, strong/developing 6); 15 momentum (ROC direction 8, acceleration 7); 15 RVOL (15 >=1.5, 10 >=1.0, 5 >=0.7); 20 location (structure 8, POC side 6, fresh OB proximity 6); 20 trigger (directional valid setup 8, distance <=0.4ATR 6, range <=1.2ATR 6). Candidate threshold 65. Profile approximates volume-at-price using 96 closed bars and 24 bins of typical price; OB is simple displacement/location heuristic. No separate SMC veto. Stop geometry, quote distance <=0.8ATR, candle <=1.8ATR, risk 0.35–1% and <=2ATR, actual trim quantization, spread and weighted net RR >=1.0 maintained. Breakout additionally requires room to TP1 before confirmed opposing swing. No stop widening to force entry.

## Actual historical replay (pre-commit)
Bitget public Classic USDT-FUTURES market/candles, 1000 recent 15m and 1H bars per BTCUSDT, SOLUSDT, XAUUSDT, CLUSDT. Closed through 2026-12-22 09:45 UTC (cutoff excludes the 09:45 opening bar). 699 15m bars per symbol evaluated after 300 warmup; 2026-12-15 03:00 UTC to 2026-12-22 09:45 UTC. See V3_REPLAY_RESULT.jsonl. Same fixed parameters and window for all variants, no parameter optimization. Replay uses next opening price, stop-first conservative OHLCV fill, 0.06% taker each side, modeled 0.02% spread for V2.2/V3, $400 notional, 70/30 exit and 30min cooldown. No actual bid/ask, funding, slippage, precision, exchange maintenance/liquidation or portfolio-level risk modeled. Open positions excluded from closed PnL; V1 had four open. Independent per-symbol comparison, not actual account equity. Historical results are not a performance guarantee.

| Variant | Closed | Wins | Net USDT | Net PF | Open |
|---|---:|---:|---:|---:|---:|
| V1 | 28 | 14 | 31.5853 | 1.378 | 4 |
| V2.2 | 2 | 0 | -6.5036 | 0 | 0 |
| V3.0 | 9 | 4 | -5.3389 | 0.693 | 0 |
| V3.0 + OBV research only | 10 | 5 | -3.3243 | 0.809 | 0 |

V3 improves signal throughput but not profitable in this small sample. No XAU/CL fills, no breakout fills. OBV variant had one additional winning SOL trade, insufficient evidence to add it. Keep the requested minimal two indicators; do not loosen unchanged execution guards. Formal walk-forward/longer out-of-sample validation still required. PAPER research only.

Reproduce with `python ema_hybrid_bot/replay_v3.py /path/to/candles --bars 699 --cutoff 2026-12-22T09:45:00Z`. Inputs are arrays [ts,open,high,low,close,baseVolume,...], filenames SYMBOL_15m.json/SYMBOL_1H.json. No order, network or exchange client calls by replay. Source candles are not committed (provider dataset); result rows report decisions by reason.
