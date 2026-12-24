# Sentinel Structure V3.0 (PAPER only)

15-minute closed-bar independent setups; 1-hour directional context is a score
bonus, not a universal entry gate. A single qualified engine may enter. Opposing
qualified directions on the same bar are blocked; agreeing engines are ranked
by confidence then net RR. Confirmed pivots require two subsequent closed bars.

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
1h series. It reports setup counts only, not fills, profit, win rate or expectancy.
