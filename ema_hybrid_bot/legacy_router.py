"""Compatibility-only factory for retired versions, kept for historical replay/recovery.
These versions are not in the two-engine catalog or the normal V3.1B PAPER route.
"""
def retired_router(strategy,version):
    if version=="V3.0":
        from adaptive_v3 import AdaptiveV3Router
        return AdaptiveV3Router(strategy)
    if version=="V2.2":
        from adaptive_v22 import AdaptiveV22Router
        return AdaptiveV22Router(strategy)
    if version=="V2":
        from adaptive_v2 import AdaptiveV2Router
        return AdaptiveV2Router(strategy)
    if version=="V1":
        from multi_engine import MultiEngineRouter
        return MultiEngineRouter(strategy)
    raise ValueError("Unsupported legacy version")
