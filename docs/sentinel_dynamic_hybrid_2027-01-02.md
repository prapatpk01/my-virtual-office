# Sentinel V3.2 Dynamic Hybrid 6E — PAPER
2027-01-02 KST. Production candidate, not a profitability guarantee.

## Data/method
Public Bitget BTCUSDT USDT-FUTURES history-candles, 5m, 19,801 consecutive rows, 2026-10-25 08:30 UTC to 2027-01-02 02:30 UTC. JSONL SHA256 1f4c03b757b76fcdb26a99d46a86f264b284344bf0a67a9a1e4d5ea28427db1a. Warmup 2,412 rows; three subsequent chronological independent ~20-day replay intervals each initialized at 300 USDT. Entry only after fully closed candles, sampled at next 5m open; TP/SL sampled at 5m opens (not exact live 15s fills). Includes strategy simulated fee+execution cost; excludes funding, intrabar paths, true exchange fills. All tests are on this historical sample; candidate selection is in-sample and requires forward PAPER validation. Aggregate sums independent windows, not compounded return. Closed profit includes realized partials, end floating separately; drawdown is maximum within-window sampled equity drawdown.

## Timeframe comparison
Classic = existing price/ATR spacing. ATR, hybrid and conservative variants change spacing. Chosen M5; longer timeframes cut trading cadence; M30 showed little profit with many min-size blocks.
| TF | Classic closed | WR | PF | closed net USDT | max DD |
|---|---:|---:|---:|---:|---:|
| M5 | 213 | 82.2% | 1.008 | +0.0945 | 0.599% |
| M10 | 151 | 78.8% | 0.842 | -1.7134 | 0.824% |
| M15 | 105 | 75.2% | 0.809 | -1.7438 | 1.566% |
| M30 | 66 | 89.4% | 1.057 | +0.2080 | 0.557% |
M30 hybrid (46, PF 1.183, +0.4257) had only three trades in latest interval, 390 size blocks. All changed spacing M5 variants worse than classic.

## Engine selection
Best portfolio candidate of tested M5 targeted variants: E6 candidate requires M15 same direction; E5 candidate requires M15 not opposite and retest bar volume >= mean prior 20 closed bars. Existing E5 breakout-add gate unchanged. E1/E3 unchanged. E2 prior VWAP 0.10R floor and deep-add veto unchanged; E4 unchanged, weak in sample. All signals independent, one active basket, conflict wait. Existing classic grid width max(0.4% of price, 0.85 ATR) times 5/6 spacing; fixed per basket, 6 equal slots, 0.3% per-basket risk budget with fees and minimum-notional rounding. No extra risk or flatten-on-update logic. Regime and width driver recorded with every new basket and exit.
| Model | N | WR | PF | closed net | end floating sum | max window DD |
|---|---:|---:|---:|---:|---:|---:|
| Existing | 213 | 82.2% | 1.008 | +0.0945 | -0.4017 | 0.599% |
| Hybrid | 189 | 83.1% | 1.289 | +2.5446 | -0.4017 | 0.527% |
Production source replay exactly matches selected candidate in all three periods: -0.6199, +2.2570, +0.9075 USDT. Net including open PnL +2.1429.
| E | Old N | Old net | Hybrid N | WR | PF | Net | Avg win | Avg loss (absolute) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 15 | +0.8557 | 17 | 94.1% | 4.897 | +0.8858 | .0696 | .2273 |
| E2 | 61 | +1.2044 | 71 | 80.3% | 1.036 | +0.1655 | .0838 | .3293 |
| E3 | 16 | +0.4482 | 27 | 88.9% | 2.119 | +0.6643 | .0524 | .1978 |
| E4 | 15 | -.2296 | 20 | 85.0% | .695 | -.3206 | .0431 | .3509 |
| E5 | 46 | -.1194 | 39 | 71.8% | 1.091 | +.2110 | .0900 | .2099 |
| E6 | 60 | -2.0649 | 15 | 100% | no losses | +.9385 | .0626 | n/a |
Neither E6's perfect sample nor improved PF guarantees future results. E4 and E2 need further forward investigation.

Replay:
- python scripts/replay_grid_timeframes.py candles.jsonl results.json
- python scripts/replay_grid_engine_filters.py candles.jsonl results.json
- python scripts/replay_grid_hybrid_candidates.py candles.jsonl results.json

## Accounting epoch
PAPER only. Automatic one-time 300 USDT reset; archive prior JSON durably on volume; if basket open, wait for normal settlement before reset. Manual /restats also archives; no live exchange order. Stats since KST and new initial balance shown; per-engine WR, PF, net, expectancy, avg win/loss and recent trades preserved in new epoch.
