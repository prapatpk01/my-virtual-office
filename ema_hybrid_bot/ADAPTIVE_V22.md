# EMA Hybrid Adaptive Momentum & Structure V2.2 (PAPER)

Default EMA_STRATEGY_VERSION=V2.2. Explicit V1 and V2 remain available for comparison;
only version-specific entry logic changes. The existing PAPER guard, Bitget
Accounting V2.1, sizing, leverage, execution, journal, and TP management remain.
No API keys, Railway variables, or shared exchange client changes.

## New entries
- 1H HMA16/32 direction, mandatory directional RSI14 vs SMA(RSI14), ADX14 >20,
  CHOP14 <58 and directional DI. Score cannot override quality.
- 15M EMA8/13 cross within 3 closed candles or pullback near EMA13/HMA16 with
  rejection/reclaim or micro-BOS; directional candle close beyond EMA13 required.
- SMC confirmation: same-direction HH/HL or LH/LL or fresh aligned SMC plan.
  Opposite/unavailable blocks. Neutral opens a watch, not an order; a valid
  trigger and all gates must still pass on a subsequent closed bar 1–4.
  Expired/cancelled wave is blocked until a new directional cross.
- Score >=80: trend 10+15 slope, confirmed structure 25, mandatory momentum 25,
  entry quality 10+7 near EMA13 (<=0.4 ATR)+8 compact candle (<=1.2 ATR).
- Same existing anti-chase 0.8 ATR, candle max 1.8 ATR, structural SL 0.35–1%
  and <=2 ATR; recheck quote/SL geometry. Missing bid/ask blocks new V2.2 entries.
- Existing default 30m cooldown plus one entry per EMA8/13 wave, same-side
  cross must close after the last exit. Per-symbol wave data stored in existing
  persistent state. Legacy/open positions use original position management.
- Spread <= min(0.10% of entry, 10% of price risk). Quantized 70% trim and
  remainder must both be tradable. Projected weighted TP1+TP2 reward net of
  taker fees divided by full-stop loss including fees >=1.0. This is an
  estimate excluding future funding, slippage and volatility; it does not
  move TP or SL.
- TG entry and watch charts use EMA8/13. Stats V5 retains old rows, shows
  active version and per-V2.2 trigger, arbitration, score/ADX/CHOP bands,
  sampled MFE/MAE. Excursions are observed quote samples, not tick-complete.

## Testing
Run `python -m unittest discover -s tests -q` and
`python -m compileall -q ema_hybrid_bot tests`.

Research-only `python ema_hybrid_bot/replay_v22.py DIRECTORY --bars 400`
reads JSON candle arrays named BTCUSDT_15m.json, BTCUSDT_1H.json and analogues
for SOLUSDT/XAUUSDT/CLUSDT. Data from Bitget public
/v2/mix/market/history-candles. No private endpoints, exchange client or orders.
The replay uses 300-bar rolling history, closed 1H/15M signals, next 15M open
as fill, 400 USDT notional, 0.06% each fill, modeled 0.02% quote spread
for the V2.2 entry filter, conservative stop-first resolution within bars,
shared TP1/TP2/lock constants and 30m cooldown. Commodity schedule applied.
No historical bid/ask, funding, actual contract quantization, slippage,
intrabar tick ordering, or full account margin simulation. Remaining open
trades are reported separately, not included in realized PnL. This is a
short diagnostic replay, not evidence of future profitability.

### Diagnostic replay — 2026-12-17 19:45 UTC to 2026-12-22 00:00 UTC
400 15M decision bars per asset, 4 assets, identical window and cost assumptions.
Public Bitget response contained 1,000 15M and 600 1H candles per asset,
including warmup. Results are closed trades only.

| Version | Closed | Wins | Net USDT | PF | Still open |
|---|---:|---:|---:|---:|---:|
| V1 | 13 | 4 | -10.4796 | 0.774 | 3 |
| V2 | 25 | 12 | -8.3330 | 0.789 | 1 |
| V2.2 | 1 | 0 | -3.3407 | 0.000 | 0 |

V2.2: 615 quality blocks, 147 expired confirmations, 8 projected net RR
blocks out of 9 confirmed candidates. This confirms strict filtering, not
profitability; the sample of closed V2.2 trades is inadequate to judge its edge.
Do not tune to this small window or infer improvement from the smaller absolute
loss. Continue PAPER-only observation; keep V1/V2 selectable.
