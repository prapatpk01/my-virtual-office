# Adaptive research: SMC Reversal Hunter V1.1 (M5)

**OFFLINE RESEARCH ONLY.** This folder is deliberately isolated from the
production Adaptive Council. No runtime registration, config, exchange clients,
order submission, Telegram, positions, or votes. Do not add it to production until
the owner approves after independent backtest and shadow validation.
The production branch is unchanged; this research branch must not be connected
to Railway.

## Frozen initial test specification
* H4 Dow trend (last two confirmed strict swing highs/lows; 2-bar confirmation)
  must agree; H4 midpoint discount/premium filter. H1/H4 active swing support/
  resistance, mechanically identified FVG or last opposing candle before
  displacement BOS (OB proxy); invalidate by later close through outer edge.
* M5 prior confirmed liquidity pivot, sweep and close back inside; pin bar,
  engulfing or near-equal swept double top/bottom (0.25 ATR tolerance).
  Confirm within six bars by closing through prior structural swing (MSS proxy)
  with directional body >= 0.8 previous ATR14. No wick-only break.
* Freeze impulse at the break bar extreme; wait for a rejection overlapping
  retracement 0.50–0.786, then a new close through rejection high/low within
  three bars (micro-BOS proxy). Retest and micro confirmation within 12 bars.
  Reject if sweep is breached, price closes beyond deep fib edge, extends
  before retest, or entry would chase beyond frozen impulse.
* Soft quality score (0–3): M15 ADX14 >=18, CHOP14 <=60, M5 RVOL >=1.2
  versus previous 20 bars. Missing volume earns no point; minimum score
  defaults to zero to measure effect without silently reducing frequency.
  Zone kind FVG/OB reported as SMC confluence.
* One target 1.35R; SL beyond sweep + 0.15 ATR14; block estimated round-trip
  spread/fees/slippage exceeding 0.15R, opposing zone before target, unknown
  costs or shock flag, stale/gapped M5. Risk 0.25% metadata only.
  Venue-specific session/news filters to be added at backtest harness layer.
* Reference entry is last closed M5 close — NOT a fill or price forecast.
  Backtester must simulate next executable quote/open, recompute risk/targets/
  cost and reject invalid/late fills. Deduplicate setup_id, cap one position
  per instrument, model stop/TP gaps and adverse-first intrabar ties.
* Inputs are list[Bar] with UTC **close** timestamps in seconds (convert
  exchange open timestamps before calling); no future higher-TF aggregation.
  Keep separate M5/M15/H1/H4 closed data. Market shock is explicit boolean
  supplied by offline scenario, never a live AEGIS integration.
  Fees, spread, slippage are round-trip price per base unit, not percent.

## Local check / next step
From this directory: `python -m unittest -v` (standard library only).
Tests use synthetic bars, not real historical outcomes; all positive/negative
signals here are test fixtures. Next: historical Bitget BTC/SOL/XAU/CL 60 days
with warmup, realistic costs and commodity sessions, split train/validation,
compare Fib 0.50–0.786 vs 0.618–0.786 and RR 1.2/1.35/1.5; ablate
displacement and micro-BOS, keep a held-out window. Report closed trades,
WR, net R, PF, max DD, costs, by symbol, and stress. A V1.0 baseline must
freeze its own spec before comparing; the switches here permit only a
controlled ablation. No profitability or readiness claims yet.
