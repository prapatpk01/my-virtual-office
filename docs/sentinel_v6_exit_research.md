# V6 exit/risk ablation — 2026-12-25

User requested comparing single TP vs revised 2TP. Frozen alternatives
on the previously tested V6 staged-pullback entry, identical EMA9/21,
H1 structure, M15 pullback/Rejection/BOS, ADX OR RVOL, ATR+structure
initial stop, sizing/leverage/portfolio limits and 48h no-follow-through.

- **Single 1.8R:** 100% fixed take profit; no partial, BE move or trailing.
- **Two 1.25R/2R:** 50% at 1.25R, move stop to BE+0.15R, remaining
  50% at 2R.
- **Chandelier reference:** original 1.5R 50% plus BE+0.15R, H1
  Chandelier22/3 trail, no fixed TP2 (2.5R only for RR-reference check).

Actual fixed-target, weighted (if two TP) net-RR gate **>=1.15** is
recalculated after next opening quote. Lower target may fail costs gate;
no artificially lowered fee threshold, leverage or widened stop. Same
risk 0.5% equity, margin<=20, leverage<=20x, max2, adverse-first and
existing funding/cost/weekly-session assumptions. Single TP uses
stop-first if a bar touches both SL and target, no retroactive TP1 lock.
Same source/funding hashes verified; original Chandelier nominal results
reproduce exactly in all five windows.

All data are now **observed** from V6 research, including Jan–Mar price
holdout; this is a retrospective experiment, no newly independent or
actual-funded holdout. Jan–Mar assumed funding debit 3bp per observed
cadence, not actual. No promotion on this comparison, regardless of net.

| Exit | Calibration | Validation | Recent Dec15–25 | Sep27–Oct11 recheck | Jan–Mar observed price proxy |
|---|---:|---:|---:|---:|---:|
| single_1.8R | 48 / $-17.71 | 52 / $-21.31 | 21 / $+0.59 | 11 / $+6.34 | 153 / $-99.24 |
| two_1.25R_2R | 24 / $+20.03 | 31 / $+4.77 | 15 / $-29.81 | 4 / $-11.18 | 100 / $-56.39 |
| chandelier_1.5R_runner | 63 / $-25.71 | 47 / $-33.65 | 24 / $-12.78 | 13 / $-3.71 | 139 / $-70.27 |


- Single TP performs better in recent observed windows (21/+0.59 and
  11/+6.34), but calibration -17.71, validation -21.31, Jan–Mar modeled
  -99.24; stressed recent -6.09. No qualification.
- Two TP reduces trades due to the actual cost gate. Calibration 24/+20.03
  PF1.532, validation 31/+4.77 PF1.071 but stress validation -3.91;
  neither sample/qualification sufficient. Recent -29.81 and Sep–Oct
  -11.18, Jan–Mar modeled -56.39. Drawdown in Jan–Mar 7.96% vs original
  runner 12.72%, lower than runner but still loses money. Cost gate rejects
  103/88 candidate openings in calibration/validation respectively.
- All three lose on Jan–Mar; none merits promotion. A near target is not
  automatically safer after fees. No runtime changes; V3.2 still PAPER.

Detailed numerics and gate counts: `docs/sentinel_v6_exit_backtest_2026-12-25.json`.

Reproduce with already downloaded V6 datasets and archived funding rates:

```sh
PYTHONPATH=app python scripts/sentinel_v6_exit_backtest.py --known-dir /tmp/v6-data/known --fresh-dir /tmp/v6-data/independent --funding-dir /tmp/v6-funding --report /tmp/v6-exit-report.json
PYTHONPATH=app:. python -m unittest discover -s tests -p test_sentinel_v6_exit_variants.py -v
```
