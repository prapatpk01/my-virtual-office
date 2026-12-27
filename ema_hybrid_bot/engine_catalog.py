"""Only two candidate families for the next EMA Hybrid experiment.

TH V2.2 has PAPER priority; V3.1B has independent entry or selective mode.
Legacy modules remain internal compatibility dependencies, not candidate engines.
No arbitration, network, execution, state persistence or ledger reset here.
"""
from dataclasses import dataclass
from types import MappingProxyType
from copy import deepcopy

@dataclass(frozen=True)
class EngineSpec:
    id: str
    label: str
    role: str

ENGINES=MappingProxyType({
    'EMA_V31B':EngineSpec('EMA_V31B','EMA Hybrid V3.1B','PAPER_CANDIDATE_BOTH_POLICIES'),
    'TH_V22':EngineSpec('TH_V22','Trend Hunter V2.2 Score85','PRIMARY_PAPER'),
})
ACTIVE_ENGINE='EMA_V31B'  # Native strategy facade only; host primary is TH_V22.

def native_router(strategy):
    from adaptive_v31b import AdaptiveV31BRouter
    return AdaptiveV31BRouter(strategy)

def evaluate_native_candidate(strategy, h1, m15, state=None):
    """Native V3.1B decision without consuming events or modifying host position state."""
    router=native_router(strategy)
    sig,status=router._evaluate(h1,m15,deepcopy(state or {}))
    return sig,status

def evaluate_trend_hunter(symbol,bars,context,**kwargs):
    """Explicit closed UTC timestamp Candle inputs; M15/H1 BTC/SOL, M30/H2 CL.
    XAU is disabled for TH engine, not for native V3.1B. No order placed.
    """
    from trend_hunter_v22 import evaluate
    return evaluate(symbol,bars,context,**kwargs)
