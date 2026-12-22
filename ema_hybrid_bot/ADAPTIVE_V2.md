# EMA Hybrid Adaptive Momentum & Structure V2.0 (PAPER)

Select EMA_STRATEGY_VERSION=V2 for this version. Set EMA_STRATEGY_VERSION=V1 to select the
unchanged legacy MultiEngineRouter. Both versions require PAPER_TRADING=true
before creating an exchange client. No exchange adapter, leverage, position
sizing, slot count, position management, or TP constants are changed.

## V2 entry
- Closed 1H HMA16/32 direction; closed 15M EMA5/9 cross within 3 candles
  (counting the crossing candle), or pullback near EMA9/HMA16 in the last 3
  candles with directional rejection/reclaim or micro-BOS.
- SMC is context only, not an independent order source. Opposite structure
  or SMC plan vetoes; unavailable/insufficient SMC data waits. Same-direction
  fresh SMC plan or same-direction HH/HL or LH/LL structure confirms.
- A same-direction SMC plan is fresh when POI age <=24 candles and distance
  <=1.5 ATR; a stale plan alone does not confirm.
- Score (100 maximum): trend 15 for HMA bias +10 slope; structure 25 confirmed
  or 10 neutral; momentum 8 RSI vs SMA, 7 ADX >20, 5 CHOP <58, 5 directional DI;
  entry quality 15 for valid trigger +5 distance <=0.4 ATR +5 candle <=1.2 ATR.
  Confirmed requires >=60; neutral >=70. No score overrides hard gates.
- Hard caps: distance from EMA9 <=0.8 ATR, candle range <=1.8 ATR, stop on
  15M swing (existing fallback range if no confirmed swing), risk 0.35–1%
  and <=2 ATR. Recheck quote distance and structural risk before PAPER order.
- Existing 30 minute default post-close cooldown, XAU/XAG correlation guard,
  market session rules and deduplication by closed bar retained.
- Existing TP1 1.22R/70%, BE+0.15R, TP2 1.68R remain shared.

## Observability
Entry state and journal carry strategy_version; historical recognizable
MA_CROSS/SMC_ICT tags are grouped V1, unknown legacy records remain unknown.
Stats show by version with the original journal retained; explicit PAPER
/restats remains destructive. Existing positions remain under shared management.
Startup PAPER log and per-closed-bar V2 diagnostics show score, context, trigger,
chase and block reason; Telegram watch and entry chart pipeline retained.
No parallel V1 orders: comparisons use sequential PAPER runs and journal attribution.

## Tests
Run python -m unittest discover -s tests -v and
python -m compileall -q ema_hybrid_bot hma_bot signal_regime_bot launcher.py.
The tests use offline fixtures/fake exchange transport and do not backtest
market profitability or send real orders.
