# EMA Hybrid BeSight — V2.6

This branch deploys the **EMA Hybrid BeSight V2.6** runtime on Railway.

> **Current production runtime:** EMA Hybrid BeSight  
> **Version:** V2.6  
> **Timeframes:** 1H directional confirmation + 5M entry execution  
> **Active entry routes:** A / B / C

## Runtime and deployment

- Railway build: `Dockerfile.bot`
- Railway start command: `python main.py`
- Root launcher: `launcher.py` (copied to `main.py` in the Docker image)
- Runtime target: `ema_hybrid_bot/main.py`
- Active strategy module: `ema_hybrid_bot/strategy.py`
- Runtime mode: `MODE=ema_hybrid`

The launcher routes the production mode to `ema_hybrid_bot/main.py`. The HMA and Signal Regime folders are retained as compatibility/runtime dependencies; they are **not separate active trading bots** in this deployment.

## Strategy logic

### 1H — Directional confirmation

- LONG: candle close above SMA14, RSI14 above its RSI-SMA14, and SMA14 slope positive.
- SHORT: candle close below SMA14, RSI14 below its RSI-SMA14, and SMA14 slope negative.
- If these conditions are not aligned, the strategy waits and does not open a new position.

### 5M — Entry execution

The 5M entry routes must agree with the 1H directional bias:

- **A — EMA8/13 Cross:** fresh EMA8/13 crossover, confirming candle and expanding EMA spread.
- **B — EMA13 Reclaim:** pullback/touch of EMA13 followed by a reclaim in the 1H trend direction.
- **C — Micro BOS + Retest:** break of recent micro structure followed by a retest and close back in the trend direction.

The active `ema_hybrid_bot/strategy.py` implements the A/B/C routes. D/E labels and attribution helpers in the runtime should not be interpreted as proof that D/E are currently active entry routes.

## Risk management

- Stop loss: recent 5M structure with an ATR buffer.
- Initial stop distance is rejected when below 0.35% or above 1.00% (subject to environment overrides).
- TP1: +1.22R; runtime trims 70% and moves the remaining stop to BE +0.15R.
- TP2: +1.68R; closes the remaining 30% after TP1.
- The runtime also includes symbol cooldown and XAU/XAG/CL session controls, plus metal-correlation protection.

## Compatibility modules

EMA Hybrid reuses the established OKX execution and Telegram infrastructure from the HMA runtime. The `hma_bot/` and `signal_regime_bot/` directories contain modules required by the inheritance/import chain. Do not remove them unless those imports are refactored.

## Railway configuration

Use the repository root with `railway.json` and `Dockerfile.bot`.

Minimum environment variables:

- `MODE=ema_hybrid`
- `PAPER_TRADING=true` for paper trading; set to `false` only when intentionally enabling live trading
- `OKX_API_KEY`, `OKX_SECRET`, `OKX_PASSPHRASE` for live trading
- `SYMBOLS`, `LEVERAGE`, `MARGIN_PER_POSITION_USD`, `MAX_POSITIONS`
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
- `STATE_DIR=state` on a persistent Railway volume

Never commit real API keys or Telegram tokens. Use `.env.example` for safe placeholders.
