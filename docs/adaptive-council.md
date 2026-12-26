# Adaptive Council — V9.3H-SK / V9.3S / V8.4
Council now supports active PAPER execution (see integration section below) and advisory-only shadow mode. The following describes the original tested shadow policy; no fourth strategy or authenticated trading path. Set COUNCIL_ACTIVE_PAPER=false for advisory-only new entries and COUNCIL_SHADOW_ENABLED=false to disable advisory scans.

A fresh closed M5 triggers three independent source *evaluations*. Candidate requires the source's real setup; other engines may support through aligned direction or a dominant aligned context with non-opposing lower TF. Neutral/stale abstain, clear opposite context or opposing candidate vetoes. At least two version votes approve, then AEGIS V2 veto is checked. The scan also displays the independently sourced vote count; V9.3H-SK and V9.3S share SIMPLE on BTC and strict SMC on CL, so nominal 2/3 can represent one family. The independent alternative is displayed, not silently treated as equal confirmation.

Position review on unique closed M5:
- HOLD: no two independent strong opposing assessments.
- REDUCE: two independent opposing votes on two consecutive closed M5 bars (conceptual 50% of remainder; no orders in shadow).
- EXIT: unanimous opposition or independent opposing majority with adverse critical AEGIS V2 shock; after an actually confirmed reduction, two new consecutive opposing reviews can exit. Shadow never pretends a reduction filled.
- Native SL/TP, legacy position terms, cooldown and AEGIS remain untouched. Stale/missing data abstains. No order actions or account edits.
- Railway compact [COUNCIL SHADOW | SCAN/REVIEW] log, Telegram on candidate/watch/veto or review reduce/exit (deduplicated). The advisory task runs separately with a single concurrent market-data requester per cycle.

## Offline exploratory results
Two separate flat $1000 30-day windows (Oct 26–Nov 25 and Nov 25–Dec 25 2026 UTC 09:00), public Bitget closed M5, modeled .06% taker fee/.01% slippage per side and adverse funding, shared account max 2. Common replay preserves target geometry and guards but approximates native management for alternative engines; H-SK baseline reproduced both prior numbers. Not an independent holdout.

| mode | closes | prior | recent | combined | max window DD |
|---|---:|---:|---:|---:|---:|
| H-SK baseline | 47 | +20.08 | +16.96 | +37.04 | 1.33% |
| all candidates without vote | 150 | +14.75 | +53.65 | +68.40 | 3.48% |
| strict entry vote | 93 | -22.44 | -5.30 | -27.74 | 3.78% |
| strict entry + review | 93 | -16.30 | -4.88 | -21.18 | 3.20% |
| soft context, independent vote + review | 108 | -12.57 | +18.91 | +6.34 | 3.17% |
| nominal soft 2/3 + independent review | 119 | +3.16 | +34.62 | +37.77 | 3.22% |

Nominal soft voting delivered almost identical profit to H-SK and materially higher drawdown; strict votes excluded profitable entries. The results do not establish higher risk-adjusted returns. User requested Council-specific PAPER execution; keep LIVE disabled, review forward evidence and preserve native SL/TP.

## PAPER execution integration
Council can now open a candidate owned by any of the three versions through a single shared PAPER portfolio. Default `COUNCIL_ACTIVE_PAPER=true`; set false for advisory only. The PAPER-only process refuses LIVE mode. Nominal 2/3 contextual approval (clear opposing signal or strong contrary context veto), AEGIS separately blocks; identical BTC/CL routes are logged as duplicate evidence and are not independent votes for reductions/exits. Source-specific SL/TP and risk budgets are retained, with observed price and revalidated economics. Legacy positions without a Council origin are monitored in shadow and retain their native exits; new Council positions have persisted origin, last review, opposing streak and one-time reduction status. Native SL/TP management precedes Council review. Reduce half of the remaining quantity (at most once); TP1 after a reduction trims half the remainder, preserving an actual runner. Entry, partial and final close use original ledger and fee/funding accounting; Council does not count as a fourth strategy. /stats and /councilstats display Council origins and preserve prior records. AEGIS alone never sends a close — its adverse critical signal can only expedite a majority-confirmed review. Test results above are exploratory, not evidence of higher risk-adjusted returns or approval for LIVE.

## 26 Dec 2026 reliability audit
- Active-paper candidate and health decisions reject stale forming quotes, malformed MTF windows, missing/duplicate crypto candles, and invalid SK history; unavailable engines abstain. Dynamic SMC quality and rearm conditions remove ineligible candidates before voting.
- Only one new Council entry per symbol per closed M5 bar, persisted across restarts. Original 30-minute close cooldown remains; native stronger loss pauses are preserved.
- PAPER position changes and their settlement events are committed together in the per-symbol state outbox. Ledger recovery is idempotent using the position/event/reason key, with separately persisted applied-account IDs. The account cannot debit/credit a Council settlement twice after a restart. Legacy positions retain their original exit rules. Telegram chart failure after entry cannot cancel the already persisted simulated position.
- Existing position hard exits take precedence over review; TP1/TP2 can both settle in the same poll, with fee allocation and runner retained. AEGIS critical escalation requires an adverse, fully post-entry closed bar plus independent majority. Missing SK H1 history abstains, but valid cached SK context is visible between hourly triggers.
- /restats is a reporting-baseline reset; the underlying ledger and loss-guard data, balance, open positions, and original risk remain intact. The owner's 26 Dec reset is applied once on startup, with its marker retained by subsequent manual resets.

### Continuous 60-day replay (26 Oct 09:00–25 Dec 09:00 UTC)
Initial simulated portfolio $1,000, max 2 concurrent positions, 20x leverage, source risk/margin caps, Bitget historical M5 + closed HTF cached signals, adverse 0.06% fee/side and 0.01% slippage/side, modeled adverse funding and scheduled AEGIS events. Replayed with the CouncilPaperBot runtime position accounting adapter, actual risk sizing and voting, cached causal structure/indicator summaries and conservative OHLC stop-first fills. Not exact tick-level or full news-feed replay; input period previously used for tuning. One position open at cutoff in each mode.

| Mode | Closed | Net win rate | Closed net PnL | Net PF | Max equity DD |
|---|---:|---:|---:|---:|---:|
| H-SK baseline | 47 | 51.1% | +$37.07 | 1.62 | 1.33% |
| Council | 119 | 51.3% | +$40.52 | 1.18 | 3.22% |

Council per symbol: BTC 38 / +$4.99; SOL 52 / +$38.95; XAU 11 / -$14.14; CL 18 / +$10.73. 6 reductions and 7 Council exits. 23 AEGIS entry blocks. Higher frequency but materially weaker risk-adjusted return; PAPER observation only. No guarantee of profit; no LIVE enablement.
