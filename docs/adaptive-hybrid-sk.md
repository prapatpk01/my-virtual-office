# Adaptive V9.3H-SK — V9.3S successor, PAPER only

User selected the frozen mixed_rvol_cl research configuration on Dec 25, 2026.
- BTC: unchanged Simple Pullback V9.3 (4H/M15, one TP 1.8R, up to $20 margin).
- SOL: Special K V2 primary + H1 momentum/pullback, 4H EMA20/50 and close alignment, H1 ADX >=22 and CHOP <=50, cost/R <=0.20.
- XAU: same primary/pullback and 4H alignment, H1 RVOL >=1.10 relative to prior 20 bars, cost/R <=0.22.
- SK both: risk = 1.5 ATR H1, TP1 1.5R (50%, remaining SL moved to entry), TP2 2.5R for new entries (old SK stored targets unchanged), no AEGIS forced exit, AEGIS entry veto, 30m cooldown. Observed PAPER entry price after closed H1, not retrospective open; favorable exits capped at target, observed stop mark. Neither SK nor CL uses a live execution path.
- CL: V9.2 strict_wider_reward, cost/R <=0.18, TP1 1.35R 50%, TP2 2.10R. Half size and risk for XAU/SOL/CL; x20 leverage cap, max2 positions, per-symbol one, crypto correlation, daily loss/drawdown guard retained.
- Separate entry_build cohort, prior positions/ledger preserved and existing exits unchanged. /stats, /statssk, /stats93s.
- SK historical warmup: seed is public archived Bitget M5 data resampled to complete H1, 1600 per XAU/SOL ending Dec 25 09:00 UTC. Encoded gzip for size, no credentials or keys. On start, rolling history is refreshed with public Bitget H1 API, persisted separately, and checks latest closed candle and warmup. No entries on stale/incomplete/gapped SOL history. H1 scans only during the first five minutes after closure.
- Historical reference: 193 closed trades, +$87.99, PF1.42, max DD2.32%, equity $1089.17 including one open position; production-timing sensitivity 188 closes +$83.99 DD2.13%. Reused research history is not proof of future profit.
- Signal parity: 402 SOL and 412 XAU raw H1 candidates reproduced exactly on the archive. Frozen gates passed 167 SOL and 17 XAU before portfolio/position guards. Tested 50 sampled rolling windows on each asset against full archive, 100/100 matched.

- Reward update Dec 26 00:00 KST: same entry/risk, 177 closes +$101.99, PF1.49 DD2.06%; production-timing sensitivity 173 closes +$95.70. Reused historical data, not forward validation.

- Display rename Dec 26: V9.3H-SK; stored entry_build remains adaptive-hybrid-sk-v9.3s for uninterrupted accounting. /stats93hsk and existing /statssk aliases. Current quality tune reference: 189 closes +$115.40, PF 1.55, DD 2.03%.
