# Adaptive V9.3 — Market Regime & Liquidity (research shadow)

**V9.2 remains the only execution engine.** V9.3 has a separate virtual $1,000 account, position ledger and performance summary. It imports no exchange client and never invokes order creation, cancellation, margin/leverage configuration or the V9.2 accounting pipeline. V93_SHADOW_ENABLED=false disables it; /stats93 shows independent forward results. Existing positions and account history remain untouched.

## Rules
- 1H EMA9/21/55 stack, EMA55 slope, ADX14, CHOP14, ATR14 relative to 40 prior ATRs. Shock prevention has priority; compression remains relevant for up to three completed H1 candles, then trend/range classification, otherwise transition/no entry.
- Trend: 1H stack and M15 EMA9/21 agree, M15 confirmed HH/HL or LH/LL or recent 16-bar BOS, retracement to M15 EMA21 or the fresh BOS level.
- Range: 1H low-ADX/choppy regime, preceding 24 M15 candles define the box; M5 liquidity sweep and reclaim near the edge. Reject narrow boxes. Targets use midpoint and far edge (capped for risk).
- Compression: recent H1 compression, M15 displacement breaks a prior 16-bar box with RVOL ≥1.15. Fresh retest within five M15 bars, without deep invalidation.
- M5: micro-BOS or valid fresh OB/FVG/IFVG rejection; selective profile specifically requires fresh zone. AEGIS blocks shock/event signals in forward runtime. Context and entries use completed candles only.
- Structural SL plus ATR buffer, reject <0.25% or >3% stop distance without artificially widening it; liquidity targets from confirmed prior pivots or clearly labelled measured move, never fabricated future pivots. Planned net R:R ≥1.10 (selective ≥1.20) with model costs; re-evaluate at next M5 open. No chase beyond ATR bound.
- TP1 50% then cost-aware BE lock, TP2 remaining; price stop prioritizes adverse OHLC if both touch. No forced time-stop or discretionary shock exit has been assumed.
- Shadow portfolio: max two positions, BTC/SOL same-side concentration block, $20 margin cap ×20, net risk ≤$5 / 0.5% equity, 30-minute symbol cooldown, 2% daily equity and 15% peak drawdown entry guards. A preceding symbol's intrabar exit cannot free a slot for another symbol's same-bar open.
- Simulated entries occur only at the subsequent M5 open. Current closed-mark equity and estimated fees, slippage, funding; missing bars quarantine unverifiable positions. Forward shadow estimates funding conservatively, not exchange PnL.

## Backtest
Use public Bitget USDT-FUTURES OHLCV via scripts/adaptive_v92_fetch.py, normalized UTC open timestamps and contiguous closed 5M candles. Obtain data March 20–December 25 2026, 09:00 UTC and public funding ledger into /tmp/adaptive-regime-market; earlier funding not covered by available endpoint is modeled as adverse, not represented as actual. No historical macro/news event calendar, tick order book, spread history, exchange fill or holiday liquidity simulation. Fee 0.06% and slippage 0.01% each side; stress 1.5× (also rechecks admission). Each chronological window starts with independent $1,000.

Run from repository root with PYTHONPATH=app:
    python scripts/adaptive_v93_regime_replay.py dev prepare
    python scripts/adaptive_v93_regime_replay.py dev
    python scripts/adaptive_v93_regime_replay.py reserve prepare
    python scripts/adaptive_v93_regime_replay.py reserve

Development windows June–December; earlier March–June reserved until combined profile frozen. Module-only diagnostic results are not permission to cherry-pick a holdout winner. No candidate may replace V9.2 without sufficient sample, positive net PnL / PF >1.10 and positive stress in all windows plus forward PAPER evidence.

## 2026-12-25 findings
Five predeclared profiles on 322,992 Bitget M5 candles. Selective was frozen from development; 178 closes, -$140.93 summed across independent development windows; 76 closes, -$19.79 across the two previously unused reserve windows; 1.5× cost stress reserve -$2.78. Reserve trend component 67 closes, +$0.14; range 6 closes -$10.41; compression 3 closes -$9.52. No configuration cleared the gate. Selective is therefore used **only in the isolated shadow ledger**, not as V9.2 execution replacement. Full window metrics in adaptive_v93_regime_backtest_2026-12-25.json.
