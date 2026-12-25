# Sentinel V6.0 PAPER activation — fixed 1.22R / 1.80R

User requested activation of V6 with TP1 1.22R and TP2 1.80R. PAPER only.
The prior V6 research did not qualify as reliably profitable, and these
exact targets have not established an independent profitable backtest.
No live or demo exchange orders authorized. Router rejects non-PAPER config
and quant order entry has a second PAPER-only guard.

- V6 staged pullback (closed H1 EMA9/21 + confirmed HH/HL / LH/LL, closed
  M15 touch/rejection + micro BOS within four bars, H1 ADX14 >=20 OR M15
  RVOL >=1.15); original structure/volatility stop, risk <=0.5% of paper
  equity, margin <=$20, leverage <=20x, max2, same-direction BTC/SOL block,
  daily 2% loss entry gate. Crypto BTC/SOL 24/7; XAU/CL FX-week gate,
  opt-in holiday calendar. Exits continue during session closures.
- **TP1 1.22R, 50% trim; move SL to BE+0.15R (gross price lock)**.
  **TP2 1.80R, remaining 50%**. No Chandelier/ATR runner trail for new
  V6 positions. Existing stored legacy positions keep original levels
  and lifecycle. Updated PAPER runtime: after 120 minutes, close the full remaining
  V6 position if TP1 has not been hit and maximum observed favorable
  excursion since entry (gross initial R, sampled ticker prices) is below
  0.60R. This is not a minimum current profit requirement. MFE persists
  on new highs across restart; unobserved price excursions are not assumed.
  Every complete close starts a 30m per-symbol cooldown; no setup evaluation
  until expiration and no entries from a signal bar closed before expiry.
  Restore cooldown from recorded close timestamps. Existing loss-streak
  and other risk guards remain independent. Legacy positions keep original
  exits; a legacy close starts the same 30m symbol cooldown.
- Recalculate cost-aware net RR on exact planned targets, min 1.15,
  with modeled fee/reserve. Weighted nominal reward before costs if
  both targets hit = 1.51R. Especially narrow stops may not pass the
  cost threshold. No stop widening, risk-size increase, fee bypass or
  fabricated orders to force a trade. Actual eligibility can be sparse.
- Runtime PAPER fill proxy: latest closed-bar signal accepted for 90
  seconds, capped marketable limit near observed price with current
  bid/ask/spread, structure/gap and net-RR revalidation before submitting
  the simulated order. No late entry on startup, no real exchange
  order path. This is not an exact historical next-bar market fill.
- TP1 paper limit fills at its stored target on observed touch; if
  observed ticker jumps through TP2, book TP1 half at TP1 before final
  TP2 half. Hard adverse stop gaps use adverse observed quote. Do not
  silently re-trim after restart: saved TP1 hit/amount/SL and targets
  are durable. Stable internal SentinelV9 keys retained for safe recovery.
- Logs on each finalized 15M symbol include H1 EMA/structure, M15 EMA
  zone, touch, micro BOS, ADX, RVOL, SL and net RR; actionable WATCH
  messages use actual closed candles and EMA9/21. Stats shows V6-only
  closed round trips and one active module, account balance uses the
  full paper ledger (no old history reset). Position health remains
  descriptive, not an extra early-exit strategy.
- Offline integration tests use a fake PAPER connector for actual bot
  signal dispatch, long and short fill, direct jump through both targets,
  restart after partial, cooldown/gap guard, router PAPER-only protection,
  exact target gate, session separation, versioned stats, WATCH chart.
  No forced production orders and no synthetic positions are persisted
  to the user's account.

Paper accounting is simulated, with modeled fees; exchange-side bid/ask,
funding, slippage, order depth and latency cannot be guaranteed.
