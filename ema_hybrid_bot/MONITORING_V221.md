# V2.2.1 — monitoring only

Trade strategy remains V2.2 (selectable V1/V2 retained). Do not change
PAPER guard, signal criteria, leverage, orders, TP1 1.22R / 70% trim,
BE+0.15R, TP2 1.68R, accounting, or journal. No new environment variable.

- Actual closed-bar decision: compact single line; SMC NOT_EVALUATED vs
  INSUFFICIENT_STRUCTURE vs DATA_ERROR vs NEUTRAL/CONFIRMED/OPPOSITE.
  Unevaluated trigger and score display N/E; candidate is not a fill.
- /diagnostics: last 24h of actual decision evaluations, up to 4096 items,
  per-symbol counts, overlapping quality-gate failures, candidate outcome
  (NO_OUTCOME_YET if scan did not complete). In memory, resets on restart;
  not a journal or count of all possible signals. Preview is not counted.
- Periodic heartbeat summarizes flat symbols instead of reprinting decisions.
- Position trend health uses closed HMA16/32 (1H), EMA8/13 (15M), RSI/SMA,
  DI, ADX, CHOP (1H); weights 25/25/15/15/10/10. Structure label is separate.
  Stop-buffer risk is assessed against original R; within 0.25R from
  active SL = critical, opposite structure at least high. Green requires
  low risk and adequate available trend/structure data. A low risk score
  is not a guarantee. Heuristic, not a liquidation/stop-hit probability.
  Does not affect any entry, exit, position sizing or stop.
- Incoming Telegram command polling: honor 429 retry_after; exponential
  backoff on HTTP/network failure and duplicate pollers (409); recovery
  log, bounded warning rate, no token in exception logs. Existing outgoing
  message/photo fallback and entry alert recovery pipeline unchanged.
