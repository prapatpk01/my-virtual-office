# EMA Hybrid 5.2 offline experiment

Do not deploy. No changes to the live runner, Telegram, ledger or protective orders.
Run from ema_hybrid_bot with numpy and pandas:
    
    python -m unittest test_v52_research
    python v52_data.py ./research_data 2026-12-08 2026-12-31
    python v52_replay.py ./research_data

Use an empty new directory. Input CSVs are headerless UTC open milliseconds,open,high,low,close,volume. Funding JSON uses the Bitget history-fund-rate response. The downloader requires public API access and available history. A new download may have different warmup and funding coverage.

Initial sample: 32 x 200 M5 candles per symbol ending 2026-12-31 00:00 UTC, newest 100 funding observations per symbol. Common evaluation window limited by funding. Latest 30% is a sensitivity check, not independent validation. Prices from public Bitget history are not execution quotes. BTC at 04:05 UTC on Dec 30 had a low below planned TP1 but no matching live TP1 observed. At the six non-emergency live entry timestamps in the prior audit, the new weighted council would skip all six (3W, 3L). This is not a full baseline replay.

Independent research implementations, not wrappers for production engines. Approximate structure via rolling breaks and confirmed pivots, OB via pre-displacement candle, supply/demand via prior swings. No explicit equal-high/low clustering, news calendar, exact session calendar, or production Shock Guard replay. TH uses M30/H2 on CL. M15 entry, M5 health, H1/H4 context. Missing confirmations are reconsidered at subsequent scans. No persistent lock. Compare standalone entries, directional votes on NEW engines, weighted entries, protection, health, combined. All use the same four-bar structure stop with 0.2 ATR padding. Two slots, one BTC/SOL same-direction exposure, $400 max notional, $3 sizing, continuous quantities. No balance, margin, liquidation, precision or latency modeling. Cost gate approximation: 6 bps fees plus 1 bp slippage each side, funding at bar open proxy. Stops first including gaps, targets checked at close except touch variant. Closing price assumed executable with slippage. Partial and tightened stop active by next bar. End positions marked closed. DD uses closed equity only. Results in USDT. No claims about live performance.
    
2026-12-15 00:00:00+00:00 2026-12-31 00:00:00+00:00
EMA n=17 WR=41.2% net=-7.54 DD=12.43 PF=0.75
TH n=33 WR=45.5% net=-14.00 DD=20.76 PF=0.74
REGIME n=52 WR=44.2% net=-17.24 DD=22.39 PF=0.80
FIB n=23 WR=34.8% net=-19.42 DD=27.17 PF=0.56
SMC n=5 WR=40.0% net=-1.23 DD=5.90 PF=0.86
direction n=57 WR=52.6% net=+7.33 DD=20.41 PF=1.09
weighted n=52 WR=50.0% net=-4.07 DD=20.96 PF=0.95
guard n=56 WR=48.2% net=-7.62 DD=21.59 PF=0.90
health n=87 WR=33.3% net=-35.12 DD=37.50 PF=0.65
immediate n=88 WR=34.1% net=-36.23 DD=36.84 PF=0.64
full n=67 WR=43.3% net=-17.35 DD=24.69 PF=0.81
  BTC n=21 WR=38.1% net=-8.17 DD=12.85 PF=0.74
  CL n=12 WR=75.0% net=+17.84 DD=2.95 PF=3.96
  SOL n=26 WR=30.8% net=-23.05 DD=23.08 PF=0.47
  XAU n=8 WR=50.0% net=-3.98 DD=7.18 PF=0.56
last 30% n=20 WR=30.0% net=-19.53 DD=20.51 PF=0.39
touch n=70 WR=45.7% net=-14.38 DD=20.75 PF=0.85
