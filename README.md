# EMA Hybrid Pro — A/B/C/D/E

This repository is intentionally trimmed to the **EMA Hybrid Pro V2.5** production runtime for Railway.

## Runtime
- Railway build: `Dockerfile.bot`
- Railway launcher: `python main.py` (the image copies `launcher.py` to `main.py`)
- Runtime target: `ema_hybrid_bot/main.py`
- Production strategy: `ema_hybrid_bot/strategy_e.py`
- Mode: EMA Hybrid Pro only; the launcher rejects legacy modes unless explicitly overridden for development.

## Setup engines
- **A — EMA8/13 Cross** with RSI/SMA confirmation
- **B — Pullback Reclaim / Micro-BOS** with RSI/SMA confirmation
- **C — Bollinger + MACD + KDJ**
- **D — MA5/MA20 Pullback**
- **E — MACD + Volume + Price Action / Divergence**

The active strategy composes the setup layers in `strategy_e.py` → `strategy_d.py` → `strategy_c.py` → `strategy.py`. The runtime attributes completed trades to each setup separately.

## Why compatibility files remain
EMA Hybrid reuses the proven execution, OKX and Telegram infrastructure from the HMA runtime. Therefore the trimmed `hma_bot/` folder contains only the inherited modules required by the active runtime and its strategy inheritance chain. The small `signal_regime_bot/` folder contains only the shared OKX exchange client, Telegram notifier, and dependency manifest imported by that base runtime. These are runtime dependencies, not separate active trading bots.

Do not remove these compatibility modules unless the runtime is refactored to no longer import them.

## Deploy
Railway should use the repository root and `railway.json` / `Dockerfile.bot`. Keep the existing Railway variables and persistent volume settings.

Minimum environment:
- `MODE=ema_hybrid`
- `PAPER_TRADING=true` for paper trading; set false only when intentionally enabling live trading
- `OKX_API_KEY`, `OKX_SECRET`, `OKX_PASSPHRASE` for live trading
- `SYMBOLS`, `LEVERAGE`, `MARGIN_PER_POSITION_USD`, `MAX_POSITIONS`
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`
- `STATE_DIR=state` on a persistent Railway volume

Never commit real API keys or Telegram tokens. See `.env.example` for safe placeholders.
