# Sentinel V5.2 vs V5.3 + SMC Hunter V1.2 (offline replay)

No change to production, runtime or Railway. Sentinel baseline source:
e66d8707eef8fcb81fb6a117339c135949102afc. Hunter from Adaptive research
d36e44125115b32cc1b0bd60a25e07753a334f98, frozen SHA256
ebe14a32dec5c2f0dbde66ec1f463912fa19526c1e1292b7af63f760b5e28722.
Not a new out-of-sample period: same data on which Hunter was researched;
recent 30-day window not used for parameter selection, but was previously
observed. Both portfolios independently start $300.

Data: Bitget public 5m USDT-M BTC/SOL/XAU/CL, 99,072 verified candles
(24,768 each, identical checksums to prior Hunter backtest). Oct 2–Dec 27
2026 UTC (86 days incl warmup). 60d Oct28–Dec27, 30d Nov27–Dec27 exclusive.
Aggregate fully observed closed M15/H1/H4 bars; no synthetic data.
Exact pinned Donchian and EMA/Fib entry functions, production 100/600/420
closed-history limits, native runner events and Chandelier, model quote/fill.
Hunter frozen independently, M5, fixed TP1.35R; risk .25% incl costs.
Existing Donchian/Fib risk .5% incl reserve; $20 margin cap, x20, max2
global, one/symbol, BTC/SOL same-direction correlation gate, daily 2%,
15% peak gate, 3 losses 3h pause, 30m post-close cooldown.
Opposite simultaneous candidates veto; same side existing Donchian > Fib
> Hunter. Runner TP1 1.5R 50%, BE+.15R, native Chandelier22/3, 48h time exit.
Hunter keeps dedicated fixed TP/SL and cost cap .25R, not runner net-RR
reference gate (which would be inappropriate for fixed 1.35R).
Original Sentinel weekly commodity gate modeled Sun13–Fri17 NY, Christmas
excluded; Hunter retains more restrictive session from prior test.
Orderbook latency not replayed: first 5m open after closed signal, conservative
marketable-limit price (up to .03% or .1 ATR adverse); check both next open
and limit with original modules. Fee .06% + .01% execution per side,
adverse funding proxy .01% each UTC 8h boundary. Adverse-first intrabar
stops; MTM at each closed M5 including estimated cost; DD not intrabar
worst case. No real positions. 1.5x cost stress re-prices same fills.
Venue precision/min-size, actual spread/funding, live polling latency and
network errors not modeled. All windows ended flat.

| Window | Profile | Trades | WR | Net USD | PF | M5 MTM DD | 1.5x cost net USD |
|---|---|---:|---:|---:|---:|---:|---:|
|60|Dual V5.2|77|55.84%|+34.56|1.68|2.99%|+27.09|
|60|Tri all 4|97|56.70%|+38.97|1.69|3.82%|+30.54|
|60|Tri Hunter BTC/SOL only|93|56.99%|+38.86|1.71|3.59%|+30.74|
|30|Dual V5.2|47|48.94%|+1.90|1.06|3.07%|-2.42|
|30|Tri all 4|58|48.28%|+1.95|1.05|3.82%|-2.69|
|30|Tri Hunter BTC/SOL only|57|49.12%|+2.67|1.08|3.59%|-1.92|

Hunter attribution (all 4): 23 closes, 56.5% WR, +$2.75 / +4.15R in
60d; last 30d 14 closes, 42.9% WR, -$1.03 / -1.93R.
In crypto-only case Hunter 19 closes +$2.86, recent 13 -$0.31.
Slot competition changes which native trades occur; not addition of
independent backtests. Crypto-only Hunter captures nearly the same 60d
portfolio profit as full, with lower drawdown; still negative recent stress.

**Decision:** No production migration. Tri adds opportunity (+16–20 closes
60d), but only ~$4.30–4.41 incremental profit and higher DD. Recent
incremental PnL small with negative stress; insufficient robust evidence.
If tested prospectively, crypto-only shadow monitor is preferable, with
module-level stats and native execution parity once enough fresh observations
arrive. No automatic PAPER or LIVE activation.

Artifacts: comparison_summary.csv, comparison_trades.csv, scan_signals.py,
replay_compare.py, download_parallel.py. To reproduce in isolated dir, place
pinned Hunter smc_reversal_v11.py, smc_reversal_v12.py, v12_frozen.json from
Adaptive research in project root; copy exact Sentinel pinned strategy modules
v5, v51, fib and sentinel_v51_config below trading/; pure primitive adapter
sentinel_quant_primitives.py as trading/strategies/sentinel_quant_strategy.py.
Run download_parallel.py, scan_signals.py, replay_compare.py.
