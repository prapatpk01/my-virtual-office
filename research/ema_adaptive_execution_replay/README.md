# EMA Hybrid — Adaptive-inspired Execution Lifecycle Replay

Isolated offline research only. Base EMA source revision: 5e440b3df61811ceea3b78f53d665ba6311951be. Adaptive read-only reference revision: 6d244b8ac2ed19e4c02548cf1316430208992722.

## Scope

This fixture replay adopts the **model of operation** observed in Adaptive: dedicated persistent state, confirmed order/fill evidence, reconciliation before another commitment, and verified closed-round-trip accounting rather than assuming an order response is a fill. It does not copy trading strategy rules or real-account transport. No network client, signing, API credentials, API calls, live toggle, actual order submission, Railway configuration, production code edits, or deployment. Synthetic evidence is not an actual Bitget response.

EMA keeps its current strategy boundaries: TH V2.2 and EMA V3.1B independent plans for BTC/SOL/CL, V2.2 simultaneous same-bar priority, XAU V1.1 only for the separate gold profile, single 1.35R target. The module receives **already-valid synthetic plans**; it neither produces trading signals nor alters any existing strategy. Its plan prices, quantities and net accounting are fixtures. The current deployed EMA live pilot excludes XAU; this replay tests the strategy-domain contract only, not live support.

## State model

INTENT (persist before any evidence) → ACK (zero fills) → UNPROTECTED (entry fill evidence) → PROTECTED (matching protective quantity and stop evidence) → RECHECK (partial or full exit fill) → PROTECTED (remaining position protection, optional tighter stop) or CLOSED (verified flat and no outstanding orders/plans with supplied net PnL). SQLite transaction deduplicates event IDs; mismatched replay evidence fails closed. Pending/unprotected states block new fixture commitments, with one reservation per asset and closed bar and a configurable synthetic slot limit. Duplicate close events do not double count. This is educational testing code, not a production order manager; it assumes normalized evidence and does not validate exchange provenance, real fills, exchange margin, price ticks, or API-specific protective orders.

## Known production blocker (observed 28 Dec 2026)

Adaptive entered active LIVE scans; no actual fill had been verified by the latest read-only check. EMA's live pilot logged startup blocked: ValueError before its first subsequent scan. The exception text is hidden by the outer handler, which prevents a confirmed cause; the earlier GET checks are from the preceding standby deployment. The offline replay does not bypass or repair the armed production startup guard. Adaptive and EMA production remain unchanged.

## Tests

Run: `python3 -m unittest -v` in this directory. Standard-library only, no credentials or network. 18 synthetic tests cover independent/simultaneous routing, gold profile boundaries, rejection, intent persistence, acknowledgement vs fill, duplicate/collision replay, partial fill and protection, slot and symbol limits, partial exits, tightening stop evidence on both directions, restart/reconciliation, accounting and XAU single exit. Real execution and integrated production strategy parity are not certified.
