# Sentinel V5.2 Dual Engine (PAPER only)

User-approved PAPER forward experiment, not promotion to live trading. Existing account, journal and positions remain intact; V5.1 and V5.2 performance are separate entry cohorts.

## Entries
- Donchian V5.1 unchanged: closed 1H Donchian 24 breakout, 4H EMA20 direction/normalized slope, H1 RVOL>=1.15 OR ADX>=20, anti-chase and shock gates. It can propose only at the exact H1 close.
- EMA/Fib M15: H1 EMA20/50 and close context; M15 EMA10/50/200. Confirmed swing pivots require 3 completed bars after their timestamp. Directional 0.618–0.786 retest near EMA200 (0.5 ATR allowance) within last five M15 bars, then fresh reclaim of EMA10 and matching candle. Current and H1 true-range shock<=3.5; positive volume and ATR. Structural stop from last 3 M15 bars plus 0.15 ATR; distance max(1.5 M15 ATR, 0.75 H1 ATR, structural distance). Reject >2.5% stop, net reference RR<1.15, or round-trip modeled cost/R>.20. All geometry rechecked on proposed limit and fresh side quote. M15/H1 closed history only; missing history abstains; no repaint from centered pivots.
- Veto when simultaneous valid candidates conflict. Same direction priority Donchian; single valid candidate can enter. One shared position per symbol. One 90s closed-candle entry window, no stale replay or fallback to active legacy strategies.
- Closed-price risk gates/market session behavior inherited: crypto 24/7, commodities weekly session, max 2 positions, x20 max, $20 margin cap, .5% risk, daily loss gate 2%, risk/account guard, BTC/SOL same-direction block, full-close cooldown 30m and new eligible engine candle.
- Shared exits: TP1 1.5R 50%, stop BE+0.15R, Chandelier H1 22/3 runner (2.5R reference only, not fixed TP2), 48h no-follow-through if current R<0.5 before TP1. Old positions retain original exit logic.
- Combined 15M scan log shows both modules, Fib zone and EMA values, retest/reclaim, cost gate, veto and selected module. Telegram candidate-veto and near-setup watch, chart on simulated fill; /stats separates V5.2 from earlier records.

## Evidence
Same public Bitget M5 archive and prior V5.1 8-month comparison; 26 Oct–25 Dec 2026 recent60: V5.1 73 closed +$48.09 PF1.28 DD3.28%; dual cost<=.20R 80 closed +$101.53 PF1.65 DD3.03%. Full 22 Apr–25 Dec: dual 328 closed -$72.74 PF0.90 DD19.49%; V5.1 286 closed -$69.15 PF0.89 DD14.99%. Later Oct1–Dec25 +$75.86, 1.5x modeled costs +$30.76. Selection is exploratory on previously observed markets; there is no untouched holdout or certainty of future profitability. Simulated M5 OHLC fills, fees, slippage and funding proxy are not exact Railway tick-based fills.

Runtime signal parity checked at all 96 closed Fib Cost20 replay entries with rolling M15 599/H1 419 windows; 96 matched valid same-direction setup. Tests exercise both engines, long/short, actual PAPER adapter mocked connector, partial TP, runner recovery, unchanged legacy levels, validation, veto, close cooldown, stats segregation and log/watch. No real trades were placed.
