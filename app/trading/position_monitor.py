"""Read-only position status and setup-health telemetry for Railway logs."""
from __future__ import annotations
import json, logging, time
from typing import Any

logger = logging.getLogger("position_monitor")

def _num(value, default=0.0):
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default

class PositionMonitor:
    def __init__(self, interval_seconds: int = 300):
        self.interval_seconds = max(60, int(interval_seconds))
        self._last_emit = {}
        self._tp1_seen = set()
        self._entry_meta = {}
        self._last_health = {}

    @staticmethod
    def _key(symbol, strategy):
        return str(symbol) + "||" + str(strategy)

    def _event(self, event, payload):
        record = {"event": event, "ts": int(time.time() * 1000), **payload}
        logger.info("[POSITION HEALTH HISTORY] %s", json.dumps(record, ensure_ascii=False, separators=(",", ":"), default=str))

    def on_entry(self, *, symbol, strategy, side, entry, amount, stop_loss=None,
                 tp1=None, tp2=None, paper=True, setup=None, module=None, confidence=None):
        key = self._key(symbol, strategy)
        self._entry_meta[key] = {"tp1": _num(tp1, None), "tp2": _num(tp2, None),
            "setup": setup, "module": module, "confidence": _num(confidence, None)}
        self._last_emit.pop(key, None)
        self._tp1_seen.discard(key)
        self._event("ENTRY", {"symbol": symbol, "strategy": strategy, "side": side,
            "entry": _num(entry), "amount": _num(amount), "sl": _num(stop_loss, None),
            "tp1": _num(tp1, None), "tp2": _num(tp2, None), "setup": setup,
            "module": module, "confidence": _num(confidence, None),
            "mode": "PAPER" if paper else "LIVE"})

    def _health(self, side, strategy_inst, mark, entry, sl):
        analysis = getattr(strategy_inst, "_latest_analysis", {}) or {}
        h1 = analysis.get("htf_1h", {}) if isinstance(analysis, dict) else {}
        bias = str(h1.get("bias", analysis.get("trend", "UNKNOWN"))).upper()
        aligned = (side == "long" and bias in ("BULLISH", "LONG")) or (side == "short" and bias in ("BEARISH", "SHORT"))
        opposed = (side == "long" and bias in ("BEARISH", "SHORT")) or (side == "short" and bias in ("BULLISH", "LONG"))
        trend_score = 30 if aligned else 0 if opposed else 15
        structure = str(analysis.get("structure", "UNKNOWN")).upper()
        bull = any(x in structure for x in ("HH_HL", "BOS_UP", "BULL"))
        bear = any(x in structure for x in ("LH_LL", "BOS_DOWN", "BEAR"))
        struct_aligned = (side == "long" and bull) or (side == "short" and bear)
        struct_opposed = (side == "long" and bear) or (side == "short" and bull)
        structure_score = 25 if struct_aligned else 0 if struct_opposed else 12
        bars = getattr(strategy_inst, "_latest_5m", []) or []
        momentum, momentum_score = "UNKNOWN", 12
        if len(bars) >= 4:
            old, new = _num(bars[-4].close), _num(bars[-1].close)
            momentum = "UP" if new > old else "DOWN" if new < old else "FLAT"
            supports = (side == "long" and new > old) or (side == "short" and new < old)
            momentum_score = 25 if supports else 0
        risk_score = 20
        if sl and abs(entry - sl) > 0:
            r = ((mark - entry) if side == "long" else (entry - mark)) / abs(entry - sl)
            risk_score = 0 if r <= -1 else 5 if r < -0.5 else 10 if r < 0 else 15 if r < 0.25 else 20
        score = max(0, min(100, trend_score + structure_score + momentum_score + risk_score))
        label = "HEALTHY" if score >= 75 else "CAUTION" if score >= 50 else "WEAK" if score >= 25 else "CRITICAL"
        return {"score": score, "label": label, "trend": bias, "structure": structure,
            "momentum": momentum, "components": {"trend": trend_score, "structure": structure_score,
            "momentum": momentum_score, "risk": risk_score}}

    def observe(self, position, mark_price, strategy_inst=None):
        symbol, strategy = position.get("symbol", ""), position.get("strategy", "")
        key, now = self._key(symbol, strategy), time.time()
        if now - self._last_emit.get(key, 0) < self.interval_seconds:
            return
        side = str(position.get("side", "")).lower()
        entry, amount, mark = _num(position.get("entry")), _num(position.get("amount")), _num(mark_price)
        sl = _num(position.get("stop_loss"), None)
        meta = self._entry_meta.get(key, {})
        tp1 = meta.get("tp1")
        tp2 = meta.get("tp2", _num(position.get("take_profit"), None))
        tp1_done = bool(getattr(strategy_inst, "_tp1_done", False))
        if tp1_done and key not in self._tp1_seen:
            self._tp1_seen.add(key)
            self._event("TP1", {"symbol": symbol, "strategy": strategy, "price": mark,
                "tp1": tp1, "sl_after_tp1": sl, "status": "CONFIRMED_BY_STRATEGY"})
        pnl = (mark - entry) * amount if side == "long" else (entry - mark) * amount
        def target_status(target, hit):
            if target is None: return "UNKNOWN"
            touched = mark >= target if side == "long" else mark <= target
            return "HIT" if hit else "TARGET_TOUCHED" if touched else "WAITING"
        def distance(target):
            if target is None or not mark: return None
            d = abs(target - mark)
            return {"price": round(d, 8), "pct": round(d / mark * 100, 4)}
        health = self._health(side, strategy_inst, mark, entry, sl)
        snapshot = {"symbol": symbol, "strategy": strategy, "side": side.upper(),
            "entry": round(entry, 8), "mark": round(mark, 8), "sl": round(sl, 8) if sl else None,
            "tp1": round(tp1, 8) if tp1 else None, "tp2": round(tp2, 8) if tp2 else None,
            "tp1_status": target_status(tp1, tp1_done), "tp2_status": target_status(tp2, False),
            "distance_tp1": distance(tp1), "distance_tp2": distance(tp2),
            "unrealized_pnl_gross": round(pnl, 6),
            "pnl_pct_on_notional": round(pnl / max(entry * amount, 1e-12) * 100, 4),
            "health": health, "next_target": "TP1" if tp1 and not tp1_done else "TP2" if tp2 else "NONE"}
        self._event("MONITOR", snapshot)
        self._last_emit[key] = now
        self._last_health[key] = health

    def on_exit(self, symbol, strategy, exit_price, reason):
        key = self._key(symbol, strategy)
        self._event("EXIT", {"symbol": symbol, "strategy": strategy, "exit_price": _num(exit_price),
            "reason": reason, "last_health": self._last_health.get(key), "tp1_seen": key in self._tp1_seen})
        self._last_emit.pop(key, None)
        self._tp1_seen.discard(key)
        self._entry_meta.pop(key, None)
        self._last_health.pop(key, None)
