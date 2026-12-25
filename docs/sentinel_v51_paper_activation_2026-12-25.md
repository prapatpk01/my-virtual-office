# Sentinel Momentum V5.1 PAPER activation
User selected the highest nominal recent backtest candidate, RVOL OR ADX
with V5 Chandelier runner. Research (27 Sep—25 Dec 2026, Bitget actual
15m historical bars and actual funding, 1000 USDT initial equity):
113 trades, +33.83 USDT, PF 1.1347, max DD 4.84%, stress -0.21.
Jan—Mar earlier prices with modeled funding debit: -13.22 USDT,
stress -37.83. Not validated for LIVE and no profit guarantee.
No real exchange orders; router rejects non-PAPER Bitget configuration.

* H1 closed fresh Donchian previous 24 high/low break, 4H EMA20 context
  (opposite blocked, neutral permitted), H1 ADX14 >=20 OR RVOL >=1.15.
* Initial SL beyond 3H swing +0.15 ATR, minimum 1.5 H1 ATR,
  max 2.5% price, cost-aware reference net RR>=1.15.
  Entry proxy revalidates within 90s of close, capped PAPER limit and
  current side quote/spread check. Runtime prices are not exact historical
  next-open proxy.
* TP1 1.50R / 50%; lock SL BE+0.15R; remainder follows closed H1
  Chandelier 22/3 ATR (monotonic). 2.50R is a reference for net RR only,
  NO fixed TP2 installed in risk state, connector, ledger or restart.
  Before TP1 close after 48 hours if current gain <0.5R. The research
  results above used a 4h post-close symbol cooldown; at the user's
  request the PAPER runtime now uses 30 minutes after each full close,
  measured from the actual retained close timestamp, and requires a fresh
  closed H1 candle at or after expiry. The prior backtest is not a test of
  this revised cooldown. The independent loss-streak guard is unchanged.
  Existing position original exit rules remain.
* <=0.5% equity risk inclusive estimated fees/reserve, margin <=20 USDT,
  max two positions, leverage<=20; BTC/SOL same-direction block, daily
  loss guard; crypto 24/7, commodities FX-week gate. Ledger retains history;
  current stats filter MOMENTUM5.1. Paper ledger models fees; funding in
  historical research is not an exact live exchange/PAPER accounting match.
* Removed >5.1 standalone strategy implementations, research scripts,
  test files, docs (available in Git history). Dependencies required by
  older supported quant/structure positions moved to position_compat
  files; old keys preserved solely for ledger/recovery and retired entry
  versions rejected by the router. Any already-open fixed-target V6
  position is handled by exit-only code with its original target/timer
  and persisted MFE, not new entries.
