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

## Isolated Bitget Demo execution rehearsal

This is a manually stepped rehearsal, not the autonomous EMA strategy. It is
not invoked by the Railway service launcher. It must not run in production or
share the PAPER state volume. Keep the production branch and settings unchanged
while running it.

1. In a separate environment, set `PAPER_TRADING=true` and
   `EMA_BITGET_DEMO_EXECUTION=yes`. Add a dedicated Bitget **Classic Demo** key
   as `EMA_BITGET_DEMO_API_KEY`, `EMA_BITGET_DEMO_API_SECRET`, and
   `EMA_BITGET_DEMO_API_PASSPHRASE`. Do not paste keys into chat, pass them on
   the command line, or reuse the production keys. Configure the selected demo
   contract's hedge mode and leverage yourself; the script checks but never
   changes them.
2. Check from the repository root: `python -m ema_hybrid_bot.bitget_demo check --symbol SYMBOL`.
   This is a signed GET only. The script pins the demo header and API host,
   checks each permitted route at the HTTP boundary, and has no real mode.
3. Use the same module with `--journal /separate-dir/run.ema-bitget-demo.json`
   and `start`, supplying the Demo symbol, side, amount, SL, TP2, margin mode and
   leverage explicitly. Try only one isolated run/symbol at a time.
4. Query `status` from a new process before and after each Demo action. The
   script confirms the full venue fill and both position-level native
   protections before any next write; an accepted order is not reported as
   filled. After the Demo price crosses 1.22R, `trim` tests a lot-valid 70%
   reduction, and `lock` moves the existing stop after verifying the trim.
   `exit` closes the verified remaining amount. The final `status` should
   confirm zero remaining and no outstanding SL/TP.
5. A timeout, partial fill, duplicate ID, unknown state, unverified protection
   or unexpected exchange close blocks further automatic writes. Inspect the
   Demo exchange UI and reconcile manually. Never delete the journal or
   retry an uncertain order to force the test forward.

This branch supplies the execution rehearsal and tests it with recorded-style
fixtures. It does not enable autonomous Demo or live orders in the production
EMA runtime. API responses and protection behavior must be validated on a
dedicated Demo account before integrating those paths.
