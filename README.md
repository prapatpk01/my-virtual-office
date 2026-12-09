# Adaptive SMC Trading Bot V7.3

This branch is a bot-only runtime snapshot extracted from `claude/my-virtual-office-setup-0ndmyj`.

## Runtime files
- `app/run_bot.py` — bot runner and exchange/Telegram orchestration
- `app/trading/adaptive_trading_bot.py` — execution, position and risk management
- `app/trading/indicator_engine.py` — Adaptive SMC multi-timeframe signals and momentum quality
- `app/trading/connectors/` — base connector plus Binance market-data and OKX execution adapters
- `requirements-trading.txt` — Python dependencies
- `Dockerfile.bot` — container build and run definition
- `.env.example` — environment variable template

## Run
1. Copy `.env.example` to `.env` or configure the same variables in your deployment environment.
2. Set exchange credentials and Telegram settings.
3. Keep `PAPER_TRADING=true` while validating.
4. Install dependencies with `pip install -r requirements-trading.txt`.
5. Run `python app/run_bot.py` from the repository root, or build with `Dockerfile.bot`.

The Dockerfile sets its working directory to `/app`, copies `app/trading/` to `/app/trading/`, copies `app/run_bot.py`, and starts `python run_bot.py`.

Never commit real API keys, secrets, passphrases, or Telegram tokens.
