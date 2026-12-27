"""Closed-candle adaptive momentum/structure strategy; no order or network access."""
from __future__ import annotations

import math
import os
from dataclasses import replace

import numpy as np
from multi_engine import MultiEngineRouter


def strategy_version():
    value = os.getenv("EMA_STRATEGY_VERSION", "V3.1B").strip().upper()
    if value not in {"V1", "V2", "V2.2", "V3.0", "V3.1B"}:
        raise ValueError("EMA_STRATEGY_VERSION must be V1, V2, V2.2, V3.0 or V3.1B")
    return value


def paper_required():
    # Match Config._env_bool; fail closed before any exchange client is constructed.
    if os.getenv("PAPER_TRADING", "").lower() not in {"1", "true", "yes"}:
        raise RuntimeError("EMA Hybrid requires PAPER_TRADING=true; LIVE is disabled")


def record_version(record):
    version = str(record.get("strategy_version") or "").upper()
    if version in {"V1", "V2", "V2.2", "V3.0", "V3.1B", "TH_V22_PRIMARY", "DUAL_SELECTIVE_PAPER", "DUAL_FIRST_VALID_PAPER", "XAU_V11_PAPER", "XAU_V11_M15_PAPER"}:
        return version
    trigger = str(record.get("trigger") or "").upper()
    if "|V3.1B|" in trigger:
        return "V3.1B"
    if "|V3.0|" in trigger:
        return "V3.0"
    if "|V2.2|" in trigger:
        return "V2.2"
    if "|V2|" in trigger:
        return "V2"
    if "MA_CROSS" in trigger or "SMC_ICT" in trigger:
        return "V1"
    return "LEGACY/UNKNOWN"


def risk_ok(entry, stop, atr, side):
    if not all(math.isfinite(x) and x > 0 for x in (entry, stop, atr)):
        return False
    risk = entry-stop if side == "long" else stop-entry
    return risk > 0 and 0.0035-1e-12 <= risk/entry <= 0.01+1e-12 and risk <= 2*atr+1e-12


def quote_ok(price, signal_entry, ema9, atr, stop, side, ema_distance=.8):
    if not all(math.isfinite(x) and x > 0 for x in (price, signal_entry, ema9, atr, stop)):
        return False
    return (abs(price-ema9) <= ema_distance*atr and abs(price-signal_entry) <= 0.8*atr
            and risk_ok(price, stop, atr, side))


class AdaptiveV2Router(MultiEngineRouter):
    """One MA market trigger; SMC supplies directional context, never an order."""

    @staticmethod
    def _valid_frame(frame):
        if not MultiEngineRouter._valid(frame):
            return False
        if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
            return False
        d = frame[["open", "high", "low", "close"]].astype(float)
        return bool(np.isfinite(d.to_numpy()).all() and (d > 0).all().all()
                    and (d.high >= d[["open", "close", "low"]].max(axis=1)).all()
                    and (d.low <= d[["open", "close"]].min(axis=1)).all())

    @staticmethod
    def _cross_age(e5, e9, side):
        sign = 1 if side == "long" else -1
        diff = (e5-e9)*sign
        if diff.iloc[-1] <= 0:
            return None
        for age in range(3):
            if diff.iloc[-1-age] > 0 and diff.iloc[-2-age] <= 0:
                return age+1
        return None

    @staticmethod
    def _pullback(m15, e5, e9, h16, atr, side):
        # Touch near either average in the last three bars, then current
        # directional rejection/reclaim or micro-BOS. A touch alone is not entry.
        sign = 1 if side == "long" else -1
        if sign*(e5.iloc[-1]-e9.iloc[-1]) <= 0:
            return False
        touched = False
        for i in range(-3, 0):
            bar = m15.iloc[i]
            for level in (e9.iloc[i], h16.iloc[i]):
                if bar.low-0.2*atr <= level <= bar.high+0.2*atr:
                    touched = True
        b = m15.iloc[-1]
        body = sign*(b.close-b.open)
        reclaim = sign*(b.close-e9.iloc[-1]) > 0
        wick = min(b.open,b.close)-b.low if side == "long" else b.high-max(b.open,b.close)
        rejection = body > 0 and wick >= max(body*0.5, 0.1*atr)
        micro_bos = b.close > m15.high.iloc[-4:-1].max() if side == "long" else b.close < m15.low.iloc[-4:-1].min()
        return bool(touched and reclaim and body > 0 and (rejection or micro_bos))

    def _evaluate(self, h1, m15):
        status = {"selected": None, "strategy_version": "V2", "arbitration": "WAIT",
                  "smc": "UNAVAILABLE", "ma_cross": "NEUTRAL", "score": 0,
                  "bar": str(m15.index[-1]) if m15 is not None and len(m15) else "NO_BAR"}

        def wait(reason):
            status["arbitration"] = reason
            status["blocked"] = reason
            return None, status

        if not self._valid_frame(h1) or not self._valid_frame(m15):
            return wait("DATA_NOT_READY")
        close = m15.close.astype(float)
        e5, e9, h16 = self._ema(close,5), self._ema(close,9), self._hma(close,16)
        fast, slow = self._hma(h1.close,16), self._hma(h1.close,32)
        _, _, _, _, atrs = self._adx_chop(m15)
        adx, pdi, mdi, chop, _ = self._adx_chop(h1)
        rsi = self._rsi(h1.close)
        avg = rsi.rolling(14).mean()
        atr, entry, ema9 = float(atrs.iloc[-1]), float(close.iloc[-1]), float(e9.iloc[-1])
        vals = [atr, entry, ema9, fast.iloc[-1], slow.iloc[-1], fast.iloc[-2],
                adx.iloc[-1], pdi.iloc[-1], mdi.iloc[-1], chop.iloc[-1], rsi.iloc[-1], avg.iloc[-1]]
        if not all(math.isfinite(v) for v in vals) or atr <= 0:
            return wait("DATA_NOT_READY")
        side = "long" if fast.iloc[-1] > slow.iloc[-1] else "short" if fast.iloc[-1] < slow.iloc[-1] else None
        if side is None:
            return wait("HMA_BIAS_NEUTRAL")
        sign = 1 if side == "long" else -1
        status.update(ma_cross=side.upper(), direction=side.upper(), ema9=ema9, atr=atr,
                      hma16=float(fast.iloc[-1]), hma32=float(slow.iloc[-1]),
                      rsi=float(rsi.iloc[-1]), rsi_sma=float(avg.iloc[-1]),
                      adx=float(adx.iloc[-1]), chop=float(chop.iloc[-1]))
        # SMC plan, when available, takes priority over the structural bias.
        # No setup with valid structure analysis is neutral, not unavailable.
        try:
            bias = self.smc._structure_bias(m15)
            plan = self.smc.build(h1, m15)
            highs, lows = self.smc._pivots(m15)
            if plan is None and (len(highs) < 2 or len(lows) < 2):
                return wait("SMC_UNAVAILABLE")
            plan_side = plan.side if plan is not None else None
            if plan_side not in {None, "long", "short"} or bias not in {None, "long", "short"}:
                return wait("SMC_UNAVAILABLE")
            if (plan_side is not None and plan_side != side) or (bias is not None and bias != side):
                status["smc"] = "OPPOSITE"
                return wait("CONFLICT_BLOCK")
            fresh_plan = (plan is not None and plan.poi_age_bars <= 24
                          and plan.atr > 0 and abs(entry-plan.entry)/plan.atr <= 1.5)
            confirmed = (plan_side == side and fresh_plan) or bias == side
            status["smc"] = "CONFIRMED" if confirmed else "NEUTRAL"
        except Exception:
            return wait("SMC_UNAVAILABLE")
        age = self._cross_age(e5,e9,side)
        pullback = self._pullback(m15,e5,e9,h16,atr,side)
        status.update(cross_age=age, trigger="FRESH_EMA_CROSS" if age else "PULLBACK_REJECTION" if pullback else "NONE")
        distance = abs(entry-ema9)/atr
        candle = float(m15.high.iloc[-1]-m15.low.iloc[-1])/atr
        status.update(distance_atr=distance, candle_atr=candle)
        if not age and not pullback:
            return wait("WAIT_FRESH_TRIGGER")
        if distance > 0.8:
            return wait("ANTI_CHASE")
        if candle > 1.8:
            return wait("OVERSIZE_CANDLE")
        # Explicit 100-point scoring model; direction and execution gates above
        # cannot be overridden by points. Existing 1H quality indicators score
        # momentum rather than requiring every condition simultaneously.
        trend = 15 + 10*int(sign*(fast.iloc[-1]-fast.iloc[-2]) > 0)
        structure = 25 if confirmed else 10
        momentum = (8*int(sign*(rsi.iloc[-1]-avg.iloc[-1]) > 0)
                    + 7*int(adx.iloc[-1] > 20)
                    + 5*int(chop.iloc[-1] < 58)
                    + 5*int(sign*(pdi.iloc[-1]-mdi.iloc[-1]) > 0))
        quality = 15 + 5*int(distance <= 0.4) + 5*int(candle <= 1.2)
        score = trend+structure+momentum+quality
        threshold = 60 if confirmed else 70
        status.update(score=score, threshold=threshold,
                      components=dict(trend=trend, structure=structure, momentum=momentum, entry=quality))
        if score < threshold:
            return wait("WAIT_SCORE")
        sig = self._structural_signal(m15, side, "V2")
        if sig is None or not risk_ok(entry, float(sig.stop_loss), atr, side):
            return wait("STRUCTURAL_SL_BLOCK")
        reason = (f"V2|{status['trigger']}|SMC={status['smc']}|SCORE={score}/{threshold}|"
                  f"CHASE={distance:.2f}ATR|CANDLE={candle:.2f}ATR|SL=15M_SWING")
        sig = replace(sig, trigger="MA_CROSS|V2|ENGINE_TP2", reason=reason,
                      q_1h=float(score), adx_1h=float(adx.iloc[-1]), chop_1h=float(chop.iloc[-1]))
        status.update(selected="MA_CROSS", arbitration="MA_TRIGGER_SMC_"+status["smc"], order_type="MARKET")
        return sig, status

    def generate(self, h1, m15):
        sig, status = self._evaluate(h1,m15)
        self.last_arbitration = status["arbitration"]
        self.last_selected = status["selected"]
        self.strategy.last_engine_status = status
        return sig

    def status_text(self, h1, m15):
        _, s = self._evaluate(h1,m15)
        return (f"V2 | HMA 1H={s.get('ma_cross')} | SMC={s['smc']} | "
                f"TRIGGER={s.get('trigger','NONE')} | SCORE={s['score']}/{s.get('threshold','-')} | "
                f"CHASE={s.get('distance_atr',0):.2f}ATR | RANGE={s.get('candle_atr',0):.2f}ATR | "
                f"{s['arbitration']}")
