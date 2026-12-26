# Adaptive strategy catalog — three retained versions
Only **V9.3H-SK** is the production PAPER entry point (`app/run_bot.py`).
The other two are retained for research/comparison, not additional running bots.

| Version | Source | Status |
|---|---|---|
| V9.3H-SK | `app/trading/adaptive_hybrid_sk.py`, `adaptive_sk_quality.py`, `adaptive_sk_history.py` | Active PAPER; BTC Simple, SOL/XAU SK, CL shared SMC |
| V9.3S original Strict Hybrid | `app/trading/adaptive_hybrid_v93s.py` | Frozen comparison implementation; retained as shared base |
| V8.4 Cost 0.15R | `research/v84/run.py` | Offline only; exact V8.3b foundation + cost/R limit; not selected for production |

The shared V9.2 SMC indicator, position ledger/recovery, simple pullback implementation, exchange connectors, AEGIS and generic Virtual Office modules are dependencies, not extra Adaptive strategy versions. Do not discard older position metadata or reset balances/ledger. Git history retains removed research for reversible recovery. No live orders are enabled by this cleanup.
