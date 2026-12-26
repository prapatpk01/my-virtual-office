# AEGIS V2.2 Emergency Council (PAPER)

Normal entry and review policy remains V2.1; AEGIS V2 hard shield, existing
SL/TP, native runner, portfolio limits and 30m post-close cooldown remain
authoritative. AEGIS is not a fourth voter. No new network calls or paid feeds.

- NORMAL: existing nominal 2/3 candidate consensus, no clear opposition.
- ELEVATED: V2 score >=60, adaptive 24h-floor wick spike, or fresh M15
  reversal against preceding trend (M5 displacement >=1.25, score >=40,
  closed M15 break of previous six bars, opposite prior trend). A score >=80
  still blocks both directions via V2 even when not a true critical shock.
- CRITICAL: V2 critical shock (score >=80 plus genuine directional break,
  range and displacement >=2x); 15m block, then 10m stable recovery.
  Elevated reasons persist until two consecutive stable M5 bars. Mode is
  reconstructed from recent closed candles, including after restart.
- Extra evidence uses complete contiguous groups from existing M5 history:
  H1 price/EMA21 bias; Simple M15 EMA9/21 + ROC direction; SK H1 EMA9 slope
  + M15 ROC + M5 RVOL >=1.10 or M15 ADX >=25; SMC92 M15 structure and M5
  ROC direction; SMC84 M15 structure and ROC + ADX >=20 or RVOL >=1.20.
  No future candle or missing-data substitution.
- Emergency entry requires original valid candidate, independent family count
  >=2, at least two confirmed opinions including candidate origin; existing
  opposing candidates/strong conflict not discarded. Duplicate Simple or
  SMC92 families cannot manufacture independent votes.
- Positions: original hard stop/targets/native management first. In emergency,
  the three versions requalify their existing directional opinions with
  extra evidence (no new side invented). Normal consecutive majority rules,
  reduction once, exit by unanimous independent vote or persistent opposing
  majority remain. Immediate adverse-critical acceleration additionally
  requires V2.1 confirmed adverse shock, post-entry and still adverse, no
  touched stop. Missing extra evidence falls back to normal review, without
  shock acceleration. No AEGIS-only exit.
- Telegram emergency notification only at mode changes (market-closed
  commodities with no open position excluded); position actions are still
  notified through original execution path. /aegis and /aegisstats display
  operational state and counters. V2.1 shadow score remains diagnostic;
  wick is now an explicit elevated watch.

## Replay, 2026-10-26 09:00 UTC to 2026-12-25 09:00 UTC

Same cached Bitget closed M5 data, causal MTF signals, actual Council PAPER
account adapter, shared $300, max 2 slots, fees/slippage/funding estimates,
conservative OHLC stop-first fills. No full historical headline replay or
tick-level runtime parity; selection sample, not an untouched validation set.

| | V2.1 baseline | V2.2 |
|---|---:|---:|
| Closed |119|112|
| Wins |61|56|
| Net realized |$10.35|$12.38|
| Profit factor |1.137|1.171|
| Max equity drawdown |4.05%|3.56%|
| End equity (one open each) |$310.72|$312.75|

V2.2: 14 emergency candidate waits after V2 gate, 18 emergency-qualified
candidates (not necessarily fills), 1246 emergency position reviews.
BTC +$5.34, SOL +$8.12, XAU -$4.61, CL +$3.54. Gold remains unprofitable
on this sample. Improvements do not imply future profitability.
