# Sentinel V5.3 OKX execution adapter — integration candidate

The four existing strategy engines and all signal parameters are unchanged.
OKX uses its own account-scoped journal and native v5 endpoints. It reuses
the existing common scan/arbitration/risk-size path. The Bitget and paper
journals are not migrated. This adapter assumes a dedicated OKX account.

Default deployment is read-only, with PAPER_TRADING=true and both live gates
false. Set OKX_API_KEY, OKX_API_SECRET and OKX_API_PASSPHRASE in Railway.
Never store credentials in source or logs. Confirm market availability,
signed access, long/short mode, Cross margin and configured leverage.
The adapter verifies leverage for both sides rather than modifying account
settings. For each configured USDT swap it converts base qty to contracts.
Entry uses a price-limited FOK order with attached mark-price SL (and TP for
fixed-target engines). This is deliberately more conservative than Bitget
IOC because attached orders may not activate until the entry is fully filled.
Partial/uncertain outcomes are reconciled from client IDs and fills; no blind
retry. Position, algo ownership and quantity must match before management.
A mismatched position or unidentified pending/algo order blocks new entries.
Do not run another bot or manually trade on the same account.

No real or demo orders were submitted during development. Tests use fake
exchange responses only. Before authorizing production trading the account
must pass authenticated checks and the exact order/attached SL/TP/trim/amend
lifecycle must be exercised in OKX demo, including contract minimum sizes and
each configured instrument. Actual venue behavior, fees and latency can differ.
The adapter does not yet recreate complete exchange-derived Telegram stats
or realized PnL from all native TP/SL fills. No claim of live readiness.
