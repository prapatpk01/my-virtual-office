# Sentinel V5.3 TRI-STRATEGY — PAPER only

Owner approved all four symbols BTC, SOL, XAU, CL. Native Donchian H1 and
EMA/Fib M15 remain unchanged, including TP1 1.5R/50%, BE+.15R, Chandelier
22/3 runner, no fixed TP2, and 48h pre-TP1 no-follow-through timer.
SMC Reversal Hunter V1.2 is imported from the Adaptive research pinned
commit d36e44125115b32cc1b0bd60a25e07753a334f98, frozen BALANCED_RETEST /
MACRO_BAL / 1.35R. The original research is retained for audit.

Hunter: active H4/H1 SMC zones, H1/M15 one supportive Dow bias (no dual
opposition), M5 sweep, reversal, MSS body .5 ATR, Fib .382–.786 closed
rejection; ADX/CHOP/RVOL soft only. Structural SL + .15 ATR, 3–5 ATR;
cost ≤.25R, quote gap ≤.25R, fixed TP1.35R 100%, no partial/trail/time exit,
risk ≤.25% equity all-in with existing reserve. Hunter has its own cost and
fixed-target RR guard, not native runner reference RR≥1.15. Hunter
commodity session Sun18–Fri17 NY (daily 17–18 break, Christmas closed);
global Sentinel gate also applies. Closed bars only; stale M5/HTF fail
closed; 90s entry window, separate module arbitration on identical
confirmation timestamp; opposite candidate veto, same side Donchian >
Fib > Hunter. M5 fetch caches 300 observations (40 refresh;
M15 600, H1 420, H4 160; native Donchian still receives last100).
Shared $300 PAPER account preserved, max2, one/symbol, margin≤$20,
leverage≤20, correlated same-side BTC/SOL, daily loss, equity,
cooldown and spread gates unchanged. Original position keys and
entry versions are retained; V5.3 stats partition V5.1/V5.2 legacy
round trips from new entries without resetting ledger. Hard SL/TP first.
No live activation.

Prior 60d mixed-replay +$38.97 vs native +$34.56, 97 vs 77 trades;
recent 30d +$1.95 vs +$1.90; DD 3.82% vs 2.99% and recent
stress negative. This is a PAPER trial, not proof of live readiness.
Research report is kept in research/sentinel-hunter-comparison-v5.3.
44/44 historical Hunter indicative candidate timestamps matched with
runtime-sized closed windows and same entry/SL/TP on archived data;
no claim of live quote/fill parity.
