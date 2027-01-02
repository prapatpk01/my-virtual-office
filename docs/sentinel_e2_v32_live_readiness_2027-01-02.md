# SENTINEL E2 V3.2 — PAPER validation / staged LIVE execution

PAPER review begins January 2, 2027 KST, initial 300 USDT, reset epoch
`sentinel-e2-v32-paper-2027-01-02-300`. Review on or after January 20,
2027 00:00 KST is manual, not a scheduling trigger. The strategy is
BTCUSDT H1/M30 direction and closed M15 EMA pullback/reclaim + MACD
(12/26/9), VWAP off, one basket, five grid levels, 20x, explicit margin
targets 1/1/1/2/2 USDT with quantity rounded down. Basket TP thresholds
(strictly greater than net R) are 1.20, 0.80, 0.65, 0.50, 0.30. R is
net PnL divided by active filled-leg stop risk including costs. No
partial profit-taking. Adds require both price and active loss gates
(-0.30/-0.40/-0.55/-0.72R) and delays of 5/5/15/15 minutes. The common
stop and original risk budget are not widened.

## Proposed minimum review criteria (operator must approve)

- At least 20 fully closed PAPER baskets; realized net profit positive.
- Profit factor >= 1.20 (undefined PF is not a pass).
- Sampled equity maximum peak-to-trough drawdown <= 5% (not an absolute
  guarantee against intrabar or gap losses).
- Correct starting balance/epoch, telemetry started within 15 minutes
  of reset, no observed sampling gap over 15 minutes, current sample
  within 3 minutes, no open PAPER positions at the handoff.
- Review counts by fill depth, average win/loss, fee effects and
  adverse-tail behavior. These numerical minimums are initial proposed
  criteria, not evidence of future profitability. Extend the PAPER
  trial if performance is insufficient or coverage is missing.

## Implementation status

`grid_live_gate.py` computes the eligibility report without trading.
PAPER persists sampled peak equity and maximum drawdown, and stats
display the readiness status. The eligibility check does not authorize
real trading, and reaching the date never changes PAPER mode.

`basket_grid_e2_live.py` contains staged execution primitives: contract
precision / exchange minimums, conservative sizing, IOC entry/add
intent, full-side market close intent, native preset SL request,
actual terminal-order and trade-fill evidence, weighted fill price,
USDT fee accounting, native loss-plan coverage and owned-side inventory
checks, independent atomic LIVE journal, durable clientOid before write,
no automatic retry of uncertain writes. All code is inactive in PAPER.
Build-time LIVE_EXECUTION_ENABLED is False; no runtime route invokes
this transport. An accidental PAPER_TRADING=false with basket enabled
fails rather than falling back to old SmartGrid live logic.

Before a future reviewed LIVE release, complete and test the runtime
adapter, exact Bitget response fields against demo/account mode, native
SL-trigger recovery (including executed exchange fills), partial exit,
SL-plan resizing/cancellation, fee currency/funding ledger
reconciliation, restart/reconnect and unknown POST response handling,
emergency close policy, and persistent activation/revocation semantics
that preserve owned-position closing even if new entries are revoked.
Current staged code quarantines anomalous fills; it must not be used as
an autonomous live executor yet. Live account and API permissions must
be read-verified; free collateral must be sufficient. Use a dedicated
subaccount and reconcile zero foreign positions/orders before the first
entry. Explicit operator confirmation and a deliberately reviewed
release are required. No live orders were sent by this release.

Bitget Classic API references:
- https://www.bitget.com/api-doc/contract/trade/Place-Order
- https://www.bitget.com/api-doc/contract/trade/Get-Order-Details
- https://www.bitget.com/api-doc/contract/trade/Get-Order-Fills
- https://www.bitget.com/api-doc/contract/market/Get-All-Symbols-Contracts
