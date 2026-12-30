# Sentinel Grid V1.1 research and release decision

**Decision: NO GO for V1.1 by default.** Retain V1.0 trading decisions and expose detailed entry diagnostics in runtime and /stats. V1.1 is a PAPER-only, opt-in experiment with its own journal; its observed higher frequency did not improve expectancy.

## Replay

- Bitget BTCUSDT USDT perpetual history-candles; sample period 2026-12-16 03:45 UTC through 2026-12-30 03:45 UTC (exclusive).
- 20,160 consecutive 1-minute execution observations plus 45 earlier minutes and 205 native bars for each M5/M15/H1 warm-up. Exact timestamps verified.
- Exchange contract: tick size 0.1 USDT, quantity minimum and increment 0.0001 BTC, minimum notional 5 USDT; taker fee 0.06% each side. Source: Bitget public /api/v2/mix/market/contracts.
- Signals computed only from completed M5/M15/H1 bars; one-minute opens sampled for entries and completed-minute extremes for exits; stop wins if TP and SL both touch. Starting capital 300 USDT, leverage 20x, 20 USDT maximum margin per entry, 0.3% risk, max five legs, TP 1.5 grids, SL 2 grids. No fee change, funding, liquidation or order-book/slippage simulation. Runtime uses 15/60s polls so counts are approximate, not actual fills. Results are not an independent out-of-sample profitability claim; two chronological halves use one continuous equity path.
- V1.0 was the deployed a1488ddd6fe706cb4693b4ccca5e83a7f1cf4d4b logic. Verified decisions and replay totals unchanged by diagnostic-only patch.

| Metric | V1.0 | V1.1 experimental |
| --- | ---: | ---: |
| Closed | 52 | 113 |
| Wins | 30 | 58 |
| Win rate | 57.69% | 51.33% |
| Realized net | -4.4670 USDT | -14.5424 USDT |
| Profit factor | 0.756 | 0.624 |
| Fees | 5.6159 | 12.0555 |
| Max drawdown (sampled equity) | 2.4756% | 5.5045% |
| Open at end | 0 | 1 |

The first V1.1 prototype (looser filters) closed 128 trades at 50.78% wins, -16.1821 USDT, PF 0.637. The closed-candle confirmation variant in this repository closed 113 at 51.33% wins, -14.5424 USDT. Both lost more than baseline; do not activate automatically. Full final machine-readable results are beside this document.

## Research implementation

V1.1 adds a two-sided range mode, flexible EMA55 context, closed pullback confirmation, RSI turns, persistent anchor (six M5 bars maximum while flat), bounded first-entry tolerance, and explicit entry rejection reasons. It keeps the original risk, leverage, max legs, TP and SL. It does not replace V1.0 unless the operator explicitly sets `SENTINEL_GRID_V11_PAPER=true` while running PAPER. Ensure baseline PAPER positions are flat before switching. V1.1 persists to /data/btc_grid_PAPER_V11.json; the old PAPER/LIVE files remain untouched. Direct V1.1 LIVE startup raises before connector setup.

The baseline diagnostic-only release writes `entry=` to scan logs and /stats (e.g. M5_STRUCTURE_MISMATCH, EMA_STACK_MISMATCH, HTF_CONFLICT, COOLDOWN, WAIT_GRID_TOUCH, SIZE_BELOW_MINIMUM) without changing signal or order eligibility.

Replay: `python scripts/sentinel_grid_replay.py --data <history-folder> --start 1797392700000 --end 1798602300000 --baseline app/trading/smart_grid.py`.
