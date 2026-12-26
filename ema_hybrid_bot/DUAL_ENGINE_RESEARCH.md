# Dual engine research: V3.1B + Trend Hunter V2.2

Research/shadow adapter and pure arbitration only. main.py execution is unchanged;
V3.1B stays PAPER and no registry/variables/journal resets are performed.

- Each enabled engine evaluates independently on its closed candles. CL Hunter
  only proposes a new entry on a 30M close; its context may vote at intermediate
  15M closes. XAU Hunter abstains by design.
- If both eligible candidates oppose, WAIT. A single candidate may pass with
  neutral/no strong opposite context (OR or VETO_CONTEXT), or require both
  when testing CONSENSUS. Stale data not treated as agreement.
- Same direction is one candidate only; fixed deterministic preference instead
  of comparing incompatible raw engine scores. Owner retains its own SL/TP
  and cooldown. Pending/open/max positions gate blocks additional entries.
- Native EMA may be restricted by its own score and supporting Hunter context;
  native bias still votes even if native entry disabled. All quantities, actual
  spread, margin, and order submission remain host responsibilities.
- No position mutation in adapter. Engine event consumption only after fill.

Bitget public OHLC 5m simulated from 22 Apr to 25 Dec 2026, $300, fixed $400
notional, max2. Fee+slippage 0.07%/side, estimated adverse funding, shared M5
adverse-first exits; native structural SL/30m cooldown, TH ATR/3-bar cooldown.
Same-bar conflict only; no stale setup replay. Prior native replay 30/60d
exact trade-by-trade parity (74/154). Native candidate screen uses necessary
structural risk/quote bounds with tolerances and 60 sampled rejections/symbol
verified against source. All tests are exploratory with reused historical data;
no claim of unseen performance.

| Research profile | Full net | PF | DD | Recent 60d net |
|---|---:|---:|---:|---:|
| V3.1B alone | -214.79 | .75 | 91.52% | -7.59 |
| TH alone | 208.99 | 1.53 | 11.85% | 50.25 |
| OR TH priority | -30.63 | .97 | 35.81% | -8.11 |
| VETO_CONTEXT TH priority | -26.63 | .98 | 34.73% | -8.04 |
| CONSENSUS | -9.01 | .61 | 3.74% | -4.58 |
| Native EMA>=80 + strong TH support | 170.31 | 1.35 | 13.16% | 37.59 |
| TH entry + EMA context veto only | 208.99 | 1.53 | 11.85% | 50.25 |

Do not enable two-entry mode based on these results. Prefer TH-primary
research/shadow with native EMA advisory review; even this did not beat
TH-alone on historical fills. Fresh forward PAPER needed before any promotion.
