# Adaptive Council fresh PAPER account

User-approved reset on 2026-12-26. Initial simulated capital 300 USDT;
maximum concurrent positions 2. Council remains PAPER-only. New account lives
inside the existing persistent state directory under `paper-300-2026-12-26`.
The old ledger (including any explicit `TRADE_LEDGER_FILE` override), prior
account, position files, pending events and health records remain in the old
namespace. Existing simulated positions in that namespace are retired, **not**
closed at the exchange and not counted as trades in the new cohort. SK public
market history and AEGIS calendar cache are retained. Never restore the old
entry point to production to reverse this migration without first reviewing
the legacy simulated position records.

The generation is initialized atomically; restarting it does not reset capital
or stats. Corrupted required accounting JSON blocks startup rather than being
silently replaced. The starting balance environment variable
`PAPER_STARTING_BALANCE_USDT=300` is used on first initialization only.
New entries require a candle closed strictly after the account reset. All
current strategy, vote, fee/slippage, funding and risk rules stay unchanged.
`/restats` remains a reporting-period reset only and does not reset capital,
risk history or open positions. The previous one-off stats baseline hook was
removed; the new account has its own reporting baseline.

The portfolio still permits 0.5% initial stop-risk (capped at $5, $1.50 with
fresh $300 starting equity); SK and strict SMC have half budget and margin
caps, while V8.4/Simple have full budget. Portfolio drawdown guards at 2% daily
and 15% from peak, 30m after full exit, BTC/SOL same-side correlation block,
and AEGIS separately remain. HTTP feed error logs now show the returned HTTP
status rather than only the exception class. Existing verified BLS fallback
and exponential backoff remain; absent external sources are not represented
as healthy.

The reset is simulated only; no order or financial transfer is issued.
