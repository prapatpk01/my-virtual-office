"""Read-only position status and setup-health telemetry for Railway logs."""
from __future__ import annotations
import logging, time

logger = logging.getLogger("position_monitor")


def _num(value, default=0.0):
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _price(value):
    if value is None:
        return "N/A"
    value = _num(value, None)
    if value is None:
        return "N/A"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


def _distance(value):
    if not isinstance(value, dict):
        return "N/A"
    return f"{_price(value.get('price'))} ({_num(value.get('pct')):.3f}% away)"


def _pnl(value, pct=None):
    amount = _num(value)
    sign = "+" if amount > 0 else ""
    result = f"{sign}{amount:,.4f} USDT"
    if pct is not None:
        p = _num(pct)
        result += f" ({p:+.4f}%)"
    return result


class PositionMonitor:
    def __init__(self, interval_seconds=300):
        self.interval_seconds = max(60, int(interval_seconds))
        self._last_emit, self._tp1_seen, self._entry_meta, self._last_health = {}, set(), {}, {}

    @staticmethod
    def _key(symbol, strategy):
        return str(symbol) + "||" + str(strategy)

    @staticmethod
    def _health_icon(label):
        return {"HEALTHY": "🟢", "CAUTION": "🟠", "WEAK": "🔴", "CRITICAL": "🔴"}.get(label, "⚪")

    def _event(self, event, payload):
        """Emit compact, human-readable event blocks; keep the event tag searchable."""
        symbol = payload.get("symbol", "N/A")
        strategy = payload.get("strategy", "N/A")
        header = "[POSITION HEALTH HISTORY]"
        from .sentinel_log_format import MODULE_SHORT, label, symbol_short
        saved = self._entry_meta.get(self._key(symbol,strategy),{})
        module = payload.get("module") or saved.get("module")
        health = payload.get("health") or payload.get("last_health") or {}
        version = saved.get("version") or str(health.get("model") or "")
        if module in MODULE_SHORT or version.startswith("STRUCTURE"):
            banner = label(version if version.startswith(("STRUCTURE","MOMENTUM")) else "STRUCTURE3.2")
            header = f"[{banner} | POSITION {event}]"
            if event == "MONITOR":
                status=health.get("label","UNKNOWN")
                logger.info("%s %s %s %s | %s %s/100 | Entry=%s Mark=%s PnL=%s | SL=%s TP1=%s (%s) TP2=%s | Context=%s Risk=%s/40 Fit=%s/30 Progress=%s/30 | %s",
                            header,symbol_short(symbol),payload.get("side","N/A"),MODULE_SHORT.get(module,module or "-"),
                            self._health_icon(status),health.get("score","N/A"),
                            _price(payload.get("entry")),_price(payload.get("mark")),_pnl(payload.get("unrealized_pnl_gross"),payload.get("pnl_pct_on_notional")),
                            _price(payload.get("sl")),_price(payload.get("tp1")),payload.get("tp1_status","N/A"),("CHANDELIER" if module in ("DONCHIAN_MOMENTUM","EMA_FIB_PULLBACK") else _price(payload.get("tp2"))),
                            health.get("regime","WAIT_DATA"),health.get("risk","N/A"),health.get("fit","N/A"),health.get("progress","N/A"),health.get("decision","WAIT_DATA"))
                return
            strategy = strategy.replace("SentinelV9(", "SentinelV5.3(" if health.get("model")=="MOMENTUM5.3" or module=="SMC_HUNTER_V12" else "SentinelV5.2(" if health.get("model")=="MOMENTUM5.2" or module=="EMA_FIB_PULLBACK" else "SentinelV5.1(" if module in ("DONCHIAN_MOMENTUM","EMA_FIB_PULLBACK") else "SentinelStructure(")
        lines = [f"[{event}] {symbol} | {strategy}"]
        if event == "ENTRY":
            lines += [
                f"   Side        : {str(payload.get('side', 'N/A')).upper()} | Mode: {payload.get('mode', 'N/A')}",
                f"   Entry       : {_price(payload.get('entry'))} | Amount: {_price(payload.get('amount'))}",
                f"   Stop Loss   : {_price(payload.get('sl'))}",
                f"   TP1 / TP2   : {_price(payload.get('tp1'))} / {_price(payload.get('tp2'))}",
            ]
            if payload.get("setup") or payload.get("module"):
                lines.append(f"   Setup       : {payload.get('setup') or 'N/A'} | Module: {payload.get('module') or 'N/A'}")
            if payload.get("confidence") is not None:
                lines.append(f"   Confidence  : {_num(payload.get('confidence')):.1f}")
        elif event == "MONITOR":
            health = payload.get("health") or {}
            components = health.get("components") or {}
            label = health.get("label", "UNKNOWN")
            weights = health.get("weights") or {"trend": 30, "structure": 25, "momentum": 25, "risk": 20}
            header = f"{self._health_icon(label)} {label} | {header}"
            lines += [
                f"   Side        : {payload.get('side', 'N/A')}",
                f"   Entry       : {_price(payload.get('entry'))} | Mark: {_price(payload.get('mark'))}",
                f"   Unrealized  : {_pnl(payload.get('unrealized_pnl_gross'), payload.get('pnl_pct_on_notional'))}",
                "   RISK LEVELS",
                f"   Stop Loss   : {_price(payload.get('sl'))}",
                f"   TP1         : {_price(payload.get('tp1'))} | {_distance(payload.get('distance_tp1'))} | {payload.get('tp1_status', 'N/A')}",
                f"   TP2         : {_price(payload.get('tp2'))} | {_distance(payload.get('distance_tp2'))} | {payload.get('tp2_status', 'N/A')}",
                "   POSITION HEALTH",
                f"   Score       : {health.get('score', 'N/A')}/100",
                f"   Trend       : {health.get('trend', 'UNKNOWN')} ({components.get('trend', 'N/A')}/{weights['trend']})",
                f"   Structure   : {health.get('structure', 'UNKNOWN')} ({components.get('structure', 'N/A')}/{weights['structure']})",
                f"   Momentum    : {health.get('momentum', 'UNKNOWN')} ({components.get('momentum', 'N/A')}/{weights['momentum']})",
                f"   Risk        : {components.get('risk', 'N/A')}/{weights['risk']}",
                f"   Next Target : {payload.get('next_target', 'N/A')}",
            ]
            if health.get("model") == "QUANT2.0":
                lines = [line for line in lines if not any(k in line for k in ("Trend       :", "Structure   :", "Momentum    :", "Risk        :"))]
                lines += [f"   Quant Regime: {health.get('regime','WAIT_DATA')} | Z: {health.get('z','N/A')}",
                          f"   Risk        : {health.get('risk','N/A')}/40 | Regime Fit: {health.get('fit','N/A')}/30 | Progress: {health.get('progress','N/A')}/30",
                          f"   Decision    : {health.get('decision','WAIT_DATA')}"]
            elif health.get("model"):
                lines += [
                    f"   Opposite    : {components.get('opposite', 'N/A')}/15 | {','.join(health.get('opposing_modules', [])) or 'NONE'}",
                    f"   Adaptive    : {health.get('decision', 'WAIT_DATA')} | Confirm {health.get('confirmation', 0)}/2",
                ]
        elif event == "TP1":
            lines += [
                f"   TP1 Price   : {_price(payload.get('price'))} | Target: {_price(payload.get('tp1'))}",
                f"   Stop Loss   : {_price(payload.get('sl_after_tp1'))}",
                f"   Status      : {payload.get('status', 'CONFIRMED')}",
            ]
        elif event == "EXIT":
            health = payload.get("last_health") or {}
            label = health.get("label", "UNKNOWN")
            lines += [
                f"   Exit Price  : {_price(payload.get('exit_price'))}",
                f"   Reason      : {payload.get('reason', 'N/A')}",
                f"   TP1 Seen    : {'YES' if payload.get('tp1_seen') else 'NO'}",
                f"   Last Health : {health.get('score', 'N/A')}/100 {self._health_icon(label)} {label}",
            ]
        lines.append("─" * 52)
        # Keep every event as ONE physical log record. Railway's log viewer
        # may split embedded newlines into separate rows, making a single
        # position look like several unrelated messages.
        message = " | ".join(part.strip() for part in lines if part.strip())
        logger.info("%s %s", header, message)

    def on_entry(self, *, symbol, strategy, side, entry, amount, stop_loss=None, tp1=None, tp2=None, paper=True, setup=None, module=None, confidence=None, version=None):
        key = self._key(symbol, strategy)
        self._entry_meta[key] = {"tp1": _num(tp1, None), "tp2": _num(tp2, None), "setup": setup, "module": module, "confidence": _num(confidence, None), "version": version}
        self._last_emit.pop(key, None)
        self._tp1_seen.discard(key)
        self._event("ENTRY", {"symbol": symbol, "strategy": strategy, "side": side, "entry": _num(entry), "amount": _num(amount), "sl": _num(stop_loss, None), "tp1": _num(tp1, None), "tp2": _num(tp2, None), "setup": setup, "module": module, "confidence": _num(confidence, None), "mode": "PAPER" if paper else "LIVE"})

    def restore(self, symbol, strategy, saved):
        """Restore metadata without emitting a second ENTRY or TP1 event."""
        key = self._key(symbol, strategy)
        self._entry_meta[key] = {"tp1": _num(saved.get("tp1"), None),
                                 "tp2": _num(saved.get("tp"), None),
                                 "module": saved.get("module"), "version": saved.get("quant_version")}
        if saved.get("tp1_hit"):
            self._tp1_seen.add(key)

    def _health(self, side, strategy_inst, mark, entry, sl):
        analysis = getattr(strategy_inst, "_latest_analysis", {}) or {}
        h1 = analysis.get("htf_1h", {}) if isinstance(analysis, dict) else {}
        bias = str(h1.get("bias", analysis.get("trend", "UNKNOWN"))).upper()
        aligned = (side == "long" and bias in ("BULLISH", "LONG")) or (side == "short" and bias in ("BEARISH", "SHORT"))
        opposed = (side == "long" and bias in ("BEARISH", "SHORT")) or (side == "short" and bias in ("BULLISH", "LONG"))
        trend_score = 30 if aligned else 0 if opposed else 15
        structure = str(analysis.get("structure", "UNKNOWN")).upper()
        bull, bear = any(x in structure for x in ("HH_HL", "BOS_UP", "BULL")), any(x in structure for x in ("LH_LL", "BOS_DOWN", "BEAR"))
        sa, so = (side == "long" and bull) or (side == "short" and bear), (side == "long" and bear) or (side == "short" and bull)
        structure_score = 25 if sa else 0 if so else 12
        bars = getattr(strategy_inst, "_latest_5m", []) or []
        momentum, momentum_score = "UNKNOWN", 12
        if len(bars) >= 4:
            old, new = _num(bars[-4].close), _num(bars[-1].close)
            momentum = "UP" if new > old else "DOWN" if new < old else "FLAT"
            momentum_score = 25 if ((side == "long" and new > old) or (side == "short" and new < old)) else 0
        risk_score = 20
        if sl and abs(entry - sl) > 0:
            r = ((mark - entry) if side == "long" else (entry - mark)) / abs(entry - sl)
            risk_score = 0 if r <= -1 else 5 if r < -0.5 else 10 if r < 0 else 15 if r < 0.25 else 20
        score = max(0, min(100, trend_score + structure_score + momentum_score + risk_score))
        label = "HEALTHY" if score >= 75 else "CAUTION" if score >= 50 else "WEAK" if score >= 25 else "CRITICAL"
        return {"score": score, "label": label, "trend": bias, "structure": structure, "momentum": momentum, "components": {"trend": trend_score, "structure": structure_score, "momentum": momentum_score, "risk": risk_score}}

    def observe(self, position, mark_price, strategy_inst=None, force=False):
        symbol, strategy = position.get("symbol", ""), position.get("strategy", "")
        key, now = self._key(symbol, strategy), time.time()
        if not force and now - self._last_emit.get(key, 0) < self.interval_seconds: return
        side = str(position.get("side", "")).lower()
        entry, amount, mark = _num(position.get("entry")), _num(position.get("amount")), _num(mark_price)
        sl = _num(position.get("stop_loss"), None)
        meta = self._entry_meta.get(key, {})
        tp1, tp2 = meta.get("tp1"), meta.get("tp2", _num(position.get("take_profit"), None))
        tp1_done = bool(getattr(strategy_inst, "_tp1_done", False))
        if tp1_done and key not in self._tp1_seen:
            self._tp1_seen.add(key)
            self._event("TP1", {"symbol": symbol, "strategy": strategy, "price": mark, "tp1": tp1, "sl_after_tp1": sl, "status": "CONFIRMED_BY_STRATEGY"})
        pnl = (mark - entry) * amount if side == "long" else (entry - mark) * amount
        def status(target, hit):
            if target is None: return "N/A"
            touched = mark >= target if side == "long" else mark <= target
            return "HIT" if hit else "TARGET_TOUCHED" if touched else "WAITING"
        def distance(target):
            if target is None or not mark: return None
            d = abs(target - mark)
            return {"price": round(d, 8), "pct": round(d / mark * 100, 4)}
        if getattr(strategy_inst,"quant_module",None):
            q=getattr(strategy_inst,"quant_health",{})
            model=getattr(strategy_inst,"VERSION","QUANT2.0") if getattr(strategy_inst,"quant_module",None) in ("BB_TRENDLINE","OB_STRUCTURE_VWAP","FIB_TRENDLINE_PROFILE","EMA_STRUCTURE_PULLBACK","DONCHIAN_MOMENTUM","EMA_FIB_PULLBACK") else "QUANT2.0"
            health=q if q and 0<=now*1000-q.get("bar_close",0)<=960_000 else {"model":model,"label":"UNKNOWN","score":"N/A","decision":"WAIT_DATA"}
        elif hasattr(strategy_inst, "adaptive_position_update"):
            snapshot = getattr(strategy_inst, "_adaptive_health", {})
            health = snapshot if (snapshot.get("ready") and snapshot.get("side") == side
                and snapshot.get("entry") == entry and 0 <= now*1000-snapshot.get("bar5_close_ms", 0) <= 360_000) else {
                    "model": "ADAPTIVE_MS1.3", "score": "N/A", "label": "UNKNOWN",
                    "weights": {"trend":25, "structure":25, "momentum":20, "risk":15},
                    "decision": "WAIT_DATA"}
        else:
            health = self._health(side, strategy_inst, mark, entry, sl)
        self._event("MONITOR", {"symbol": symbol, "strategy": strategy, "side": side.upper(), "entry": round(entry, 8), "mark": round(mark, 8), "sl": round(sl, 8) if sl else None, "tp1": round(tp1, 8) if tp1 else None, "tp2": round(tp2, 8) if tp2 else None, "tp1_status": status(tp1, tp1_done), "tp2_status": status(tp2, False), "distance_tp1": distance(tp1), "distance_tp2": distance(tp2), "unrealized_pnl_gross": round(pnl, 6), "pnl_pct_on_notional": round(pnl / max(entry * amount, 1e-12) * 100, 4), "health": health, "next_target": "TP1" if tp1 and not tp1_done else "TP2" if tp2 else "NONE"})
        self._last_emit[key], self._last_health[key] = now, health

    def on_exit(self, symbol, strategy, exit_price, reason):
        key = self._key(symbol, strategy)
        self._event("EXIT", {"symbol": symbol, "strategy": strategy, "exit_price": _num(exit_price), "reason": reason, "last_health": self._last_health.get(key), "tp1_seen": key in self._tp1_seen})
        self._last_emit.pop(key, None)
        self._tp1_seen.discard(key)
        self._entry_meta.pop(key, None)
        self._last_health.pop(key, None)

