# EMA Hybrid accounting V2.1 (PAPER only)

- Market fills use the exchange-specific simulated taker fee: Bitget 0.0006,
  OKX 0.0005. Override via EMA_PAPER_TAKER_FEE (fraction, not percent).
  EMA_PAPER_MAKER_FEE is reference only; the current entry is MARKET and
  legacy simulated resting limits are conservatively charged taker.
- Persist recorded opening fee, actual filled notional/margin, exchange,
  and accounting/fee model version. Partial and final fees come from fills.
  Historical journal data is unchanged; a legacy position closing after
  deployment retains its legacy opening-fee estimate.
- Bitget funding uses public historical settlement rates (no guessed fixed
  interval), signed LONG debit / SHORT credit, recorded quantity timeline
  and entry-price notional proxy. Event IDs and wallet debit persist together
  in the PAPER account. Estimate only, not actual mark-at-settlement funding;
  delayed publication, unavailable/restarted history, and legacy positions
  can leave coverage incomplete. Never block protective exits on failed reads.
- Cross-margin estimate: wallet + marked unrealized PnL - used opening margin
  - reserved pending margin. Does not model maintenance margin, liquidation,
  exchange-wide risk tiers or bid/ask execution/slippage. Missing quote blocks
  new entry, not management. Entry checks quantized size and exchange minimum.
- Stats V5: equity/available/used margin, funding, trade fees, net R, actual
  TP1 trim %, per-trade margin ROI metadata, fee drag versus gross winning
  trades, grouping by version/exchange. Old journal records are not rewritten.
- /bitgetledger: explicitly requested read-only Classic USDT Futures account
  history for 7 days, max 5 pages, deduplicated by position ID, netProfit from
  exchange. Account-wide, never merged with PAPER stats. No live trading.
- Existing strategy, x20, TP1 1.22R/70%, BE+0.15R, TP2 1.68R, PAPER guard,
  state volume and execution connector remain in place.
