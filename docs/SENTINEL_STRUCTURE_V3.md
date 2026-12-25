# Sentinel Structure V3.1 (PAPER only)

15-minute closed-bar independent setups; 1-hour directional context is a score
bonus, not a universal entry gate. A single qualified engine may enter. Agreeing engines are ranked by setup quality then net RR. Adaptive Veto only
compares independently risk-qualified candidates in a conflict: same-side/single
candidate PASS; SOFT VETO permits the 1H-aligned side when quality improves by
>=0.06 and net RR is no worse than 0.10, or quality improves by >=0.03 and net
RR by >=0.25. Otherwise HARD VETO waits for the next closed 15M bar and a fresh
setup. Neutral modules never block, and no old plan carries across a veto.
A still-pending opposite setup from the immediately previous closed bar may
challenge a fresh setup for one bar only; a breached SL/TP invalidates it.
It is veto context only and can never be executed as a stale entry. These
quality values are heuristic scores, not probabilities. Confirmed pivots require two subsequent closed bars.

- **BB + Trendline:** Bollinger Bands 20/2 combined with confirmed swing trendline
  breakout (price crosses line and closes on the appropriate side of the middle
  band) or band/support-resistance rebound.
- **Order Block + Structure + VWAP:** confirmed 15m BOS with displacement, last
  opposite candle as OB, a fresh rejection on retest, 48-bar VWAP context.
- **Trendline + Fibonacci + Volume Profile:** confirmed impulse, 38.2–78.6%
  retracement near trendline and POC/VAH/VAL, rejection confirmation. Profile
  distributes OHLCV candle volume over its range, 24 bins / 70% value area;
  approximate, not actual exchange volume-at-price.

SL beyond setup structure with 0.2 ATR buffer, minimum risk distance and fee-aware
net RR >=1.15. TP1 1.5R / 50%, remaining TP2 2.0–2.2R, BE+0.15R after TP1,
existing ATR trail and no-follow-through exit. Entry is a capped PAPER limit
proxy with a fresh side quote, not an uncapped market chase. No real-order
permission; Bitget futures hedge mode and PAPER startup guard retained.
Existing 0.5% equity / <=20 USDT margin / <=20x / max 2 positions / daily loss
and correlation gates unchanged; history and existing position rules retained.
New version stats are separate from historical Quant V2 records.

Read-only startup replay checks up to 96 completed 15m setups with time-aligned
1h series. It reports same-bar setup/veto counts only; it does not simulate pending-watch
state, fills, profit, win rate or expectancy.

## Railway module diagnostics (read only)

Each closed-15M overview also emits one MODULE line per engine: closest
observable side/setup, checklist passed/total, missing gates and numeric
measurements; when an actual candidate exists, its risk-distance/net RR and
heuristic setup quality are shown. Checklist counts compare gates within that
setup, not probabilities, scores or trade recommendations. A volatility shock
still blocks all entries; its measured 15M/1H ratios and observational checks
are labeled BLOCKED, never eligible. Missing or stale data is NOT_EVALUATED.
No additional market requests, no additional execution scans, and no
diagnostic field influences order selection or position management.
