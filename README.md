# Adaptive SMC Trading Bot V8.0

This branch is a bot-only V8 runtime snapshot. It uses 1H trend direction, 15M market structure + AMD, and 5M momentum/IFVG/BOS/pullback entries. No 1M candles are fetched.

## Runtime files
- `app/run_bot.py` — bot runner and exchange/Telegram orchestration; strategy checks once per closed 5M candle
- `app/trading/adaptive_trading_bot.py` — execution, position and risk management
- `app/trading/indicator_engine.py` — 1H/15M/5M Adaptive SMC signals and momentum quality
- `app/trading/connectors/` — base connector plus Binance market-data and OKX execution adapters
- `requirements-trading.txt` — Python dependencies
- `Dockerfile.bot` — container build and run definition
- `.env.example` — environment variable template

## Run
1. Copy `.env.example` to `.env` or configure the same variables in your deployment environment.
2. Set exchange credentials and Telegram settings.
3. Keep `PAPER_TRADING=true` while validating. The V8 entry pipeline does not use 1M data.
4. Install dependencies with `pip install -r requirements-trading.txt`.
5. Run `python app/run_bot.py` from the repository root, or build with `Dockerfile.bot`.

The Dockerfile sets its working directory to `/app`, copies `app/trading/` to `/app/trading/`, copies `app/run_bot.py`, and starts `python run_bot.py`.

Never commit real API keys, secrets, passphrases, or Telegram tokens.
