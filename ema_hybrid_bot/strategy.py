"""EMA Hybrid active strategy facade. Public engine catalog: V3.1B + TH V2.2.
V3.1B is the native context facade; the host selects TH V2.2 PAPER primary.
"""
from __future__ import annotations
import os
from typing import Callable, Optional
import strategy_v12 as base
from adaptive_v2 import strategy_version
from engine_catalog import ACTIVE_ENGINE, native_router

Side=base.Side
EntrySignal=base.EntrySignal
Trend=base.Trend
SetupType=base.SetupType

class EMAHybridProStrategy(base.PrecisionTrendStructureV12):
    """V3.1B unchanged; host primary/veto is implemented outside the native facade."""
    SL_MIN_PCT=float(os.getenv("EMA_15M_SL_MIN_PCT","0.0035"))
    SL_MAX_PCT=float(os.getenv("EMA_15M_SL_MAX_PCT","0.0200"))

    def __init__(self,config=None):
        super().__init__(config)
        self.stage_locks_enabled=False
        self.correlation_guard: Optional[Callable]=None
        self.last_engine_status={"selected":None}
        self._multi_engine_router=None
        self.strategy_version=strategy_version()
        self.engine_id=ACTIVE_ENGINE if self.strategy_version=="V3.1B" else "LEGACY_COMPAT"

    def _entry_schedule_open(self):
        return True

    def _prep15(self,frame):
        d=frame.copy()
        d["atr"]=self._atr(d,self.cfg.atr_len)
        return d

    def _router(self):
        if self._multi_engine_router is None:
            if self.strategy_version=="V3.1B":
                self._multi_engine_router=native_router(self)
            else:
                from legacy_router import retired_router
                self._multi_engine_router=retired_router(self,self.strategy_version)
        return self._multi_engine_router

    def bind_v22_state(self,symbol,state):
        # Retain the legacy method name for existing main.py/recovery code.
        if self.strategy_version in {"V2.2","V3.0","V3.1B"}:
            self._router().states[symbol]=state

    def generate_entry(self,df4h,df1h,df15,df5,has_open_position=False,daily=None,df1m=None):
        if has_open_position:
            return None
        sig=self._router().generate(df1h,df15)
        self.last_engine_status=dict(self._router().strategy.last_engine_status)
        self.last_engine_status["strategy_version"]=self.strategy_version
        return sig

    def entry_status(self,df4h,df1h,df15,df5,daily=None,df1m=None):
        return f"ENGINE MONITOR | {self.strategy_version} | "+self._router().status_text(df1h,df15)
