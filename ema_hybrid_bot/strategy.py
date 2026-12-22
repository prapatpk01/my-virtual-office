"""EMA Hybrid strategy facade. Only SMC_ICT and MA_CROSS are active engines."""
from __future__ import annotations
import os
from typing import Callable, Optional
import strategy_v12 as base
from adaptive_v2 import AdaptiveV2Router, strategy_version
from adaptive_v22 import AdaptiveV22Router
from adaptive_v3 import AdaptiveV3Router
from adaptive_v31b import AdaptiveV31BRouter

Side = base.Side
EntrySignal = base.EntrySignal
Trend = base.Trend
SetupType = base.SetupType


class EMAHybridProStrategy(base.PrecisionTrendStructureV12):
    """Compatibility facade; routes only the two supported engines."""
    SL_MIN_PCT = float(os.getenv("EMA_15M_SL_MIN_PCT", "0.0035"))
    SL_MAX_PCT = float(os.getenv("EMA_15M_SL_MAX_PCT", "0.0200"))

    def __init__(self, config=None):
        super().__init__(config)
        self.stage_locks_enabled = False
        self.correlation_guard: Optional[Callable] = None
        self.last_engine_status = {"selected": None}
        self._multi_engine_router = None
        self.strategy_version = strategy_version()

    def _entry_schedule_open(self):
        return True

    def _prep15(self, frame):
        # Kept as a timeframe-neutral ATR helper for legacy position recovery.
        d = frame.copy()
        d["atr"] = self._atr(d, self.cfg.atr_len)
        return d

    def bind_v22_state(self, symbol, state):
        if self.strategy_version in {"V2.2","V3.0","V3.1B"}:
            if self._multi_engine_router is None:
                self._multi_engine_router = ({"V3.0":AdaptiveV3Router,"V3.1B":AdaptiveV31BRouter,"V2.2":AdaptiveV22Router}[self.strategy_version])(self)
            self._multi_engine_router.states[symbol] = state

    def generate_entry(self, df4h, df1h, df15, df5, has_open_position=False, daily=None, df1m=None):
        if has_open_position:
            return None
        from multi_engine import MultiEngineRouter
        if self._multi_engine_router is None:
            self._multi_engine_router = ({"V3.1B": AdaptiveV31BRouter, "V3.0": AdaptiveV3Router, "V2.2": AdaptiveV22Router, "V2": AdaptiveV2Router}.get(self.strategy_version, MultiEngineRouter))(self)
        sig = self._multi_engine_router.generate(df1h, df15)
        self.last_engine_status = dict(self._multi_engine_router.strategy.last_engine_status)
        self.last_engine_status["strategy_version"] = self.strategy_version
        return sig

    def entry_status(self, df4h, df1h, df15, df5, daily=None, df1m=None):
        from multi_engine import MultiEngineRouter
        if self._multi_engine_router is None:
            self._multi_engine_router = ({"V3.1B": AdaptiveV31BRouter, "V3.0": AdaptiveV3Router, "V2.2": AdaptiveV22Router, "V2": AdaptiveV2Router}.get(self.strategy_version, MultiEngineRouter))(self)
        return f"ENGINE MONITOR | {self.strategy_version} | " + self._multi_engine_router.status_text(df1h, df15)
