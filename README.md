# EMA Hybrid Adaptive 2-Engine

Production runtime for Railway: **SMC_ICT + MA_CROSS only**.

## Active architecture

Both engines share the same closed-candle market data, entry arbitration, OKX execution layer, Telegram reporting, trade journal and Shared Risk Manager.

- **15M — Entry and execution timeframe:** all entry triggers, structure, sweep/MSS, swing stops and signal charts use completed 15-minute candles.
- **1H — Context timeframe:** structure bias and MA_CROSS quality context use completed hourly candles.
- No 5M, 1M, 4H or Daily OHLCV feeds are requested by the active strategy runtime.

### SMC_ICT
- 1H confirmed swing structure (HH/HL or LH/LL).
- Fresh, unmitigated 1H/15M Order Block or Fair Value Gap.
- 15M liquidity sweep followed by a later confirmed 15M Market Structure Shift with displacement.
- OTE 62–79% retracement; passive LIMIT entry only.
- Stop beyond the sweep extreme with ATR buffer.

### MA_CROSS
- 15M triple moving-average alignment and cross:
  - EMA 5/9
  - HMA 16/32
  - WMA 10/20
- All three pairs must cross in the same direction within the last 6 completed 15M bars, and remain stacked in that direction.
- 1H quality context:
  - LONG: RSI14 > SMA(RSI14)
  - SHORT: RSI14 < SMA(RSI14)
  - ADX14 > 20
  - CHOP14 < 58
- Market entry; stop from confirmed 15M swing with ATR buffer.

### Adaptive engine arbitration
- If both engines signal in the same direction, prefer the SMC_ICT passive LIMIT plan.
- If both signal in opposite directions on the same scan, block the entry to avoid engine conflict.
- If only one engine has a valid signal, that engine may enter.
- No BeSight, MTF_STACK, shadow strategy-library observer or standalone spike-reversal strategy is connected to entry routing.

## Shared risk management
- TP1: +1.22R, trim 70%.
- After TP1: move SL to BE +0.15R.
- TP2: +1.68R, close the remaining 30%.
- Existing shared sizing, leverage, margin, max-position controls, pending-order lifecycle, OKX reconciliation, Telegram alerts and PAPER journal remain in the common runtime.

## Runtime and deployment
- Railway build: `Dockerfile.bot`
- Runtime entry: `launcher.py` -> `ema_hybrid_bot/main.py`
- Runtime mode: `MODE=ema_hybrid`
- Persistent state: `STATE_DIR=state` on a Railway volume.
- PAPER mode should remain enabled until 15M/1H signal generation, chart output, order lifecycle and position management have been verified.

## Environment
See `.env.example` for safe placeholders. Never commit OKX credentials or Telegram tokens.
