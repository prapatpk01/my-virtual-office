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

## Primary + selective named profile
`primary_selective.evaluate_primary_selective` packages both bottom research
profiles into a single read-only policy. TH V2.2 Score85 can propose entry with
no strong opposite native context; V3.1B can propose only with native score >=80
and strong same-direction TH context. TH wins simultaneous agreement; eligible
opposing candidates veto. Disable secondary using allow_secondary=False to
keep native veto only. XAU cannot enter under either profile (TH disabled).
No production execution wiring, no new order path, no journal changes.

Re-run with same archived 5m data and cached native candidate stream:

| Mode | 247d trades | WR | Net | PF | DD | 60d Net | 30d Net | stress 60d Net |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PRIMARY_SELECTIVE | 230 | 57.83% | 170.31 | 1.354 | 13.16% | 37.59 | -11.74 | 12.45 |
| PRIMARY_VETO_ONLY | 190 | 61.05% | 208.99 | 1.532 | 11.85% | 50.25 | -4.62 | 28.29 |

Primary-selective closes owned by EMA: 46, net -15.43; TH: 184, net +185.74.
Recommendation: keep second entry shadow-only pending independent forward
testing. These are reproducibility results, not a new out-of-sample test.

## PAPER forward trial
The approved primary profile now routes only TH_V22 entries under
TH_V22_PRIMARY. Native V3.1B remains the context veto. The separate $300
hypothetical dual-entry portfolio runs both qualified candidates and is visible
through /statsshadow. Its approximate observed-quote fill accounting includes
0.07%/side costs, excludes funding, uses fixed notional, and is not included
in primary PAPER journal or balance. Primary risk, margin, position cap,
session and closed-bar checks remain active; XAU entries remain disabled.
CL uses 30M/2H; BTC/SOL 15M/1H. All legacy positions retain their original
entry metadata and exit manager. Primary risk uses existing quantized order
sizing and execution-quality gates (so forward results may differ from the
historical OHLC simulation). No LIVE execution; no stats reset.

## PAPER promotion (owner approved)
The shared PAPER account now routes PRIMARY_SELECTIVE, with TH score85 priority
and EMA score80 plus strong matching TH support. Existing actual positions and
account/journal are preserved. New fills carry DUAL_SELECTIVE_PAPER policy and
immutable TH_V22 or EMA_V31B ownership. Both use the same terminal fixed R
manager: TH ATR distance; EMA structural stop, adjusted targets from actual
fill; 1.22R 70% TP1, BE+0.15R, 1.68R TP2. Host quote/spread/net RR/lot/margin
checks remain active, TH retains its .20R cost cap. XAU remains entry-disabled.
The old shadow ledger is retained separately; existing hypothetical positions
run off, no new shadow entries, no transfers or merged stats. No LIVE execution.

## Independent first-valid PAPER experiment (owner approved)
The default EMA_DUAL_POLICY is FIRST_VALID. V2.2 score85 and V3.1B score80
keep their independent setup and execution gates, but no peer context veto or
support requirement. Both valid at the same scan: TH wins, even if opposite.
Only ready candidates qualify; if neither ready candidate qualifies, wait.
Shared PAPER ledger, one position/symbol, max2, existing SL/TP and symbol/session
rules unchanged. XAU remains disabled as before. DUAL_SELECTIVE_PAPER is preserved
for a later trial (EMA_DUAL_POLICY=SELECTIVE). New records are tagged
DUAL_FIRST_VALID_PAPER; earlier trades retain policy/version and risk plan.
No new shadow entries, no stats reset, no LIVE. The earlier OR backtest used a
different native score policy and opposing-candidate veto, not this exact preset.
