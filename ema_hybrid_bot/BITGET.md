# EMA Hybrid: Bitget account preflight

EMA runs a one-time private account preflight at PAPER startup if Bitget is
selected or a full Bitget key set exists. This works independently of the
market-data exchange, which is recorded separately in the startup log.

- Required: `PAPER_TRADING=true`, `BITGET_API_KEY`, `BITGET_API_SECRET`,
  `BITGET_API_PASSPHRASE`; optional: `BITGET_PRODUCT_TYPE=USDT-FUTURES` (default).
- For Bitget Classic Demo exclusively, set `BITGET_DEMO=true` and use a
  dedicated Demo API key. Otherwise the check reads the Classic account.
- From the deployed container, with credentials already available in the
  environment, the probe can also be run outside bot startup:
  `python -m ema_hybrid_bot.bitget_preflight` (from the app root).
- Inspect the `[EMA BITGET PREFLIGHT]` line. It does not include credential
  values, exchange payloads, account balances, or order identifiers. Failed,
  skipped, or incomplete results do not establish account state.

The probe performs only signed GET requests. It cannot place, change, or
cancel orders or change the futures account configuration. A successful
result confirms read access, not trade permissions, readiness, or a flat
account at a later time. Bitget LIVE is still blocked.

Before changing the LIVE guard, an isolated Demo run must verify exchange-native
protection, confirmed fills, partial exits and restart reconciliation with
the original risk and order IDs. Do not use PAPER state in any real account.
