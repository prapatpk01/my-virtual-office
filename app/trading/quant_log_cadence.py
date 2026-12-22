"""Quant telemetry throttling only; never used for strategy/execution scheduling."""
from dataclasses import dataclass, field
from collections import Counter

MARKET_LOG_MS = 15 * 60_000
HEARTBEAT_SECONDS = 30 * 60


@dataclass
class QuantLogCadence:
    _last_scan: dict = field(default_factory=dict)
    _data_state: dict = field(default_factory=dict)
    _heartbeat_at: float | None = None
    _counts: Counter = field(default_factory=Counter)
    _rejects: Counter = field(default_factory=Counter)

    def reject(self, reason):
        self._rejects[str(reason)] += 1

    def summary(self):
        return dict(self._counts), dict(self._rejects)

    def market(self, key, *, bar_ms, now_ms, signal_type, reason, regime):
        """Return (emit snapshot, data transition).

        Healthy snapshots are keyed by the latest closed 15m candle. If the
        feed is unavailable, use a wall-time 15m bucket instead, with immediate
        transition events. Real BUY/SELL candidates are never throttled.
        """
        bad = reason in ("STALE_OR_MISSING", "SESSION_GAP_WARMUP", "INSUFFICIENT_DATA") or regime in ("WAIT_DATA", "WARMUP")
        previous = self._data_state.get(key)
        self._data_state[key] = bad
        transition = ("DATA_UNAVAILABLE" if bad and previous is not True else
                      "DATA_RECOVERED" if not bad and previous is True else None)
        bucket = ("missing", now_ms // MARKET_LOG_MS) if bad or bar_ms is None else ("closed", bar_ms)
        periodic = self._last_scan.get(key) != bucket
        if periodic:
            self._last_scan[key] = bucket
            self._counts["SCAN:"+str(reason)] += 1
        if signal_type != "hold":
            self._counts["CANDIDATE:"+str(signal_type)] += 1
        return periodic or signal_type != "hold", transition

    def heartbeat(self, now):
        """Monotonic time: first completed cycle, then at least 30 minutes."""
        if self._heartbeat_at is None or now - self._heartbeat_at >= HEARTBEAT_SECONDS:
            self._heartbeat_at = now
            return True
        return False
