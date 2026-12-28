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
or fees/funding aggregation in this experimental mode.
LIVE Telegram uses the existing service token/chat and a separate nonblocking
sender and poller. /help, /status, /mode, /livecheck, /balance, /positions and
/stats and /statsdetail are read-only; no Telegram trade/reset commands. Startup status is sent
after the first preflight, and confirmed position events are notified. LIVE
statistics are separate from PAPER. The reports use the signed GET account snapshot and bot-owned closed ledger. Position history must match symbol, side, quantity, entry price and timestamps uniquely; signed exchange net PnL, fees and funding must reconcile before attribution. Unverified metrics display N/A. Starting wallet is recorded at first flat snapshot with no owned history; otherwise it is unknown. No Telegram command resets this baseline.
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

## Explicit one-attempt real BTC pilot

A separate opt-in pilot supports a strictly bounded first **strategy-triggered**
real BTC entry, without claiming that demo or execution validation passed.
It requires explicit operator approval, `BITGET_LIVE_ARMED=true`,
`PAPER_TRADING=false`, `BITGET_DEMO=false`, `EMA_LIVE_PILOT=true`, and
`EMA_LIVE_EXECUTION_VALIDATED` not true. The demo validation flag must not be
enabled. No automatic test entry is generated. The runtime still requires
persistent storage, crossed hedge x20, sufficient available margin, proper API
permissions, an empty account, spread/net-RR gates, and the normal strategy
signal. Only BTC/USDT:USDT is scanned, with the existing $20 margin target.
The one allowed open attempt is recorded before the exchange request, even if
the result is ambiguous. Subsequent entry attempts are blocked permanently in
the same ledger, while the owned position may be managed with the shared
TP1/TP2 and SL lifecycle. Do not clear the ledger to retry. An unresolved
mutation or unverified protection still halts writes and requires operator
review. This is not a certificate of exchange behavior, and losses remain
possible (including cross-margin exposure). Do not enable this flag without
the user's explicit acceptance of the bounded pilot.
For a confirmed pilot entry whose exact protective stop still cannot be
verified after three snapshots, the runtime records the known owned leg and
attempts one emergency full-leg close. That close can fail; uncertain results
are retained and not retried. If a fresh read cannot verify the exact position,
or reveals foreign exposure/orders, manual intervention remains required.

### Multi-market pilot scope

The opt-in `EMA_LIVE_PILOT_SCOPE=ALL_ELIGIBLE` extends the same protection
to configured BTC, SOL and CL. XAU remains PAPER-only. With the explicit scope,
each selected market may consume just one open attempt, with only one owned
position at a time across all markets. A pending mutation blocks all writes;
an emergency stop failure halts further new entries across the entire pilot.
Previously consumed BTC attempts remain consumed. No automatic test orders,
no replay/reset, no change to $20 margin, x20, or TP/SL logic. The legacy
scope (unset or BTC_ONLY) remains BTC only.

## One-time account leverage sync (operator requested)

A maintenance-only flag `EMA_SYNC_LEVERAGE_X20=SOL_CL_ONCE_20261228` verifies
the account is flat, unarmed, persistent, Cross/Hedge and has the required
permissions. It changes only SOLUSDT and CLUSDT to x20 using Bitget's cross
leverage endpoint, only when the contract's published minimum/maximum allow
x20. It persists the attempt before mutation and reads back the account
setting, never retrying a failed/ambiguous POST. This maintenance flag does
not arm trading. BTC already at x20 is unchanged; XAU remains paper-only.
Disable the flag after reviewing the outcome.

## XAU V1.1 opt-in pilot

XAU is separate from the existing TH/EMA entries. `EMA_XAU_LIVE_PILOT=true`
adds it to ALL_ELIGIBLE only after an active normal USDT perpetual contract,
verified crossed hedge leverage x20, and the original XAU calendar, session,
risk and cost gates. The single TP remains 1.35R, maximum $20 margin with
the original 0.25% equity planned risk cap; minimum lot may block entries.
A single entry attempt per symbol and one owned position overall still apply.
XAU native SL is verified; invalid fills trigger the existing bounded emergency
close. No chart or funding-inclusive net PnL. Do not disable the scope while
an XAU position or an unresolved pending intent exists.
The separate maintenance token `XAU_ONCE_20261228` checks public leverage
limits and account flatness before a one-time XAU-only setting change.

## LIVE risk and two-slot policy (operator update)
The LIVE strategy sizes toward 3 USDT estimated loss at initial SL, including
round-trip taker fees and spread reserve, capped at 400 USDT notional (20 USDT
margin at x20). The pre-order re-quote and confirmed fill are checked against
5 USDT; an over-cap confirmed pilot fill uses the existing bounded owned-leg
emergency exit. A minimum lot or invalid TP split blocks entry rather than
rounding up. This replaces XAU's 0.25% equity sizing in LIVE only. Funding,
actual slippage, gaps and liquidation can exceed the estimate; cross margin
exposes shared collateral. PAPER logic and strategy/TP/SL geometry are unchanged.
Set service MAX_POSITIONS=2 for up to two concurrent bot-owned positions.
One attempt per asset remains. A second leg requires reconciliation and
verified native protection of the first; foreign exposure, pending mutations,
unverified SL, and emergency state block new entries. No new branch or
exchange leverage/margin-setting mutation is required.

## Entry execution source
Each newly filled open order is first identified by authenticated order detail
(client OID, order ID, market, hedge direction, quantity). The same order ID is
queried through GET /api/v2/mix/order/fills. Only uniquely identified fills
whose aggregate base quantity equals the confirmed order quantity are used.
Execution entry is the quantity-weighted fill price, not a signal/mark/quote.
Entry quantity, count and timestamps (when returned) are stored in the owned
ledger. Telegram shows the entry source. A delayed/unavailable history read
does not remove protection: the verified order-detail average is used for
management and explicitly labeled pending. Background GETs reconcile the
display later without moving already-established stop or TP levels. The
original order-detail average is retained for rounded position-history matching.
No new POST, order replay, credential or trading-rule change is introduced.
