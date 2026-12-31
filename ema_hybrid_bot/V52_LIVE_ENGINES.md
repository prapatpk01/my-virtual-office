# EMA Hybrid V5.2 — production engine upgrade

2026-12-31. This commit directly enables the five engine upgrades in the
existing five_vote production path. No paper/shadow mode, new service,
volume migration, order-client replacement, or risk parameter change.

Existing engine IDs (EMA_V31B, TH_V22, REGIME, FIB, SMC) intentionally remain
stable for persisted positions, old tests and state deduplication. New trades
store entry_policy V5.2_ENGINES and engine_version. Entry/health snapshots
record all five versions, quality reasons and observed indicators. Old
trade rows are not relabeled.

- EMA Momentum V3.2 (Chief, 3/5): H1 WMA10/20 slope/context, M15 EMA8/13,
  HMA16/32, RSI momentum, ADX development/strength and anti-chase; retain
  actual original pullback/cross/BOS trigger, structural SL, score floor.
- Trend Hunter V2.3 (4/5): H1 (CL H2) EMA21/55 context, RSI divergence,
  pullback proximity, ADX and relative volume; retain native TH trigger,
  M15 (CL M30) stop plan and existing quality floor.
- Hybrid Regime V2.0 (4/5): volatility percentile, CHOP, ADX and expansion/
  contraction state, trend direction and context agreement, range rejection
  and original confirmed setup; shock/compression/transition do not initiate
  entries. Do not allow the generic experimental regime trigger to create
  orders because of the prior poor replay.
- Fibonacci V5.3 (4/5): confirmed original fib retest/reclaim and structural
  stop, H1 EMA20/50, local EMA proximity, directional rejection/micro BOS
  confirmation and ADX.
- SMC Reversal V1.3 (4/5): original sweep/displacement/retest and zone/stop
  validation plus H4 macro confirmation, quality floor and no shock trigger.

Each engine casts only one directional vote. The new quality layer may
abstain, block a candidate, or confirm a same-side original executable
candidate. It cannot create an order or widen a stop. Chief gets priority
only for its own candidate. Health uses upgraded directional evidence and
the existing 3/5 opposite quorum, M15 or preexisting confirmed M5 shock and
fresh quote. Existing open trades retain entry, quantity, stop, targets,
risk and identity. Planned exits and exchange reconciliation unchanged.

The prior offline prototype backtest returned negative aggregate PnL;
this production integration deliberately retains the live engine-specific
setup and price-plan builders and is NOT the exact previously replayed
prototype with generic stops. Unit and candle-input tests verify behavior
and connectivity, not performance or future profitability. No live test
orders were sent by the deployment task.
