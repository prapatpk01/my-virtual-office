# EMA Hybrid: two engine catalog

The next research council has two explicit candidates only:
* EMA_V31B: EMA Hybrid V3.1B, unchanged current PAPER route.
* TH_V22: EMA Adaptive Trend Hunter V2.2 Score85, separate research-only
  signal and advisory health. BTC/SOL M15/H1, CL M30/H2 candidate,
  XAU disabled for this engine (native V3.1B remains available).

engine_catalog.py exposes both, with no orders or voting side effects.
There is no dual-engine live/PAPER arbitration yet. The existing main.py,
state, chart, trade accounting, TP/SL, and Railway environment are unchanged.
The old EMA Hybrid V2.2 (legacy HMA/RSI) is NOT the new Trend Hunter V2.2;
its tag/reader and compatibility factory remain for historical/replay tests.
V1/V2/V2.2/V3.0 modules remain internal because native V3.1B inherits
shared classes and prior records must remain readable. They are not
candidate engines in this catalog. Explicit legacy configuration remains
compatible with historical tools; production is V3.1B only by its current config.

Before dual-engine tests, define candidate/bar alignment, conflict arbitration,
one position per symbol, score scales, SL/TP ownership and state per engine.
evaluate_trend_hunter requires chronological UTC candle close timestamps;
evaluate_native_candidate accepts the native H1/M15 closed-candle frames.
Never compare raw score thresholds as if they were calibrated probabilities.
No order, mode change, journal deletion, variable change or new service.
