# Bitget LIVE — experimental adapter / standby

The previous EMA runtime intentionally refuses PAPER_TRADING=false. The new
launcher path runs a separate Bitget Classic USDT futures runtime instead.
With `PAPER_TRADING=false` it is **GET-only standby by default**. No existing
PAPER journal is migrated or reset. No account settings are automatically changed.

Arming requires explicit `BITGET_LIVE_ARMED=true`, `BITGET_DEMO=false`,
`EMA_LIVE_EXECUTION_VALIDATED=true`, `EXCHANGE_ID=bitget`, `PAPER_TRADING=false`,
`BITGET_MARGIN_MODE=crossed`, and a persistent Railway volume containing STATE_DIR.
The validation flag must remain unset until exchange-side execution has been
validated, including both hedge directions, native stop, partial trim, BE
modification, recovery, actual fee/fill history and permissions. No real-money
order was used for these tests. Do not set the flag merely to bypass the guard.

Candidate policy remains TH V2.2 / EMA V3.1B, existing score and spread/net RR
rules; BTC, SOL, CL only (XAU V1.1 remains PAPER-only). Fixed $20 margin target,
x20, at most four positions, 70% at 1.22R then BE+0.15R, remainder at 1.68R.
Market fill price and size are taken from order detail, never assumed from quote.
An attached exchange SL is mandatory and its presence/size is verified; TP1/TP2
are local polling exits, so they can be missed during downtime. A failed or
uncertain mutation preserves a durable pending intent and halts writes. A native
stop is the fallback, not a guarantee of execution price. The actual exchange
may reject attached SL or modify-plan arguments; integration is not yet verified.
No automatic recovery of ambiguous intents, adoption of foreign positions,
fees/funding aggregation, or Telegram commands in this experimental mode.
Use the Bitget account UI to inspect exposure before any operator recovery.
Never clear the state directory or switch back to PAPER while live positions remain.

The runtime now audits account settings per configured BTC/SOL/CL symbol,
API permission metadata, minimum available cross margin, flat-account state and
persistent volume every five minutes. These are signed GETs only and log
booleans rather than credentials or account identifiers. A preflight PASS
does not certify order execution or native protection.

## Execution hardening / optional demo validation

The runtime verifies the order detail identity (symbol, client OID, hedge side,
trade side and settlement) and actual filled amount; it records reported order
fee and gross profit where present, without claiming a funding-inclusive net
PnL. Pending protective plans use Bitget's documented `posSide` and must have
a verified untriggered market SL. TP1 resizes/tightens the same SL; no
cancel-and-replace. On restart, a pending SL modification may be reconciled by
GET if its exact trigger, remaining size and plan ID match; otherwise writes
remain halted. Ambiguous open/close still requires manual reconciliation.

To test the *same execution path* on Classic Bitget Demo, create a separate Demo
API key in the exchange. Add these service-only Railway variables, without
replacing the real-account credentials:

- `EMA_BITGET_DEMO_VALIDATION=true`
- `BITGET_DEMO_API_KEY`, `BITGET_DEMO_API_SECRET`, `BITGET_DEMO_API_PASSPHRASE`
- `BITGET_LIVE_ARMED=false`, `PAPER_TRADING=false`

Demo execution uses a dedicated client with the `paptrading: 1` header and
its own persistent ledger. A missing header, reused real API key, or simultaneous
real arming rejects demo writes. Demo results do not automatically set the real
execution validation flag. The demo endpoint has not been tested with actual
demo credentials here. Stop the demo when flat and disable its flag before
considering live arming.
