# Adaptive V9.3S Strict Hybrid (PAPER)
Frozen Dec 25 2026. No authenticated orders, no state or ledger reset.
- BTC: V9.3 Simple Pullback (4H EMA20/50 context, M15 EMA9/21 pullback + break, single TP 1.8R), up to $20 margin and $5 or 0.5% equity risk.
- XAU: V9.2 strict_wider_reward SMC (1H/M15/M5); SOL same plus quality >=95; CL same plus roundtrip fee+slippage / structural R <=0.15. All three have half the BTC margin and risk caps. TP1 1.35R half, cost-aware BE lock, TP2 2.10R remainder.
- Existing positions drain by original style and profile; no migration of stop/target or cohort. Stale pending entries are discarded on upgrade. New positions carry entry_build on disk and in ledger events. /stats and /stats93s report V9.3S cohort separately from historical closes and full PAPER account.
- Preserve session, AEGIS entry, cooldown, max 2 positions, daily 2% loss/15% peak drawdown and BTC/SOL same-side correlation guards.
- Native SMC uses observed price after closed M5. BTC retains the existing V9.3 PAPER next-open simulation (not live execution). The retrospective study used public Bitget M5 candles, modeled costs/funding, on Apr 22–Dec 25 2026; selected setup 177 trades, +$76.35, PF 1.38, DD 3.73%; production timing sensitivity 171 trades +$67.76, PF 1.35, DD 4.11%. July–September remained negative; reused history is not independent future validation.
