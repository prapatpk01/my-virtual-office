"""Closed-bar position health and conservative PAPER-only exit eligibility."""
from __future__ import annotations

import math
import time

MODULE_MIN = {"TREND": .64, "RANGE": .76, "BREAKOUT": .68, "SMC_ICT": .78}
WEIGHTS = {"trend": 25, "structure": 25, "momentum": 20, "risk": 15, "opposite": 15}
BAR = 300_000


def _finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class AdaptivePositionIntelligence:
    def __init__(self):
        self.reset()

    def reset(self):
        self.key = None
        self.last_bar = None
        self.count = 0
        self.previous_eligible = False

    def evaluate(self, analysis, position, initial_risk, *, paper, now_ms=None):
        a = analysis or {}
        side = str(position.get("side", "")).lower()
        entry, sl = position.get("entry"), position.get("stop_loss")
        key = (position.get("symbol"), position.get("strategy"), side, entry)
        if key != self.key:
            self.reset()
            self.key = key
        result = dict(model="ADAPTIVE_MS1.3", ready=False, label="UNKNOWN",
                      score="N/A", components={}, weights=WEIGHTS, decision="WAIT_DATA",
                      confirmation=0, required=2, side=side, entry=entry,
                      opposing_modules=[], aligned_modules=[])
        now = int(time.time()*1000) if now_ms is None else now_ms
        b5, b15, b1 = (a.get(k) for k in ("bar5_close_ms", "bar15_close_ms", "bar1h_close_ms"))
        px = a.get("closed_price")
        h = a.get("htf_1h") or {}
        structure, momentum = a.get("structure_direction"), a.get("momentum_direction")
        valid_dirs = ("long", "short", "neutral")
        if (not a.get("ready") or a.get("module_errors")
                or set(a.get("module_status") or {}) != set(MODULE_MIN)
                or side not in ("long", "short")
                or not all(_finite(x) for x in (entry, sl, initial_risk, px, b5, b15, b1, h.get("rsi"), h.get("smarsi")))
                or structure not in valid_dirs or momentum not in valid_dirs):
            self.count = 0
            self.previous_eligible = False
            return result
        entry, sl, risk, px = map(float, (entry, sl, initial_risk, px))
        if (min(entry, sl, risk, px) <= 0 or not 0 <= now-b5 <= BAR+60_000
                or not 0 <= b5-b15 < 900_000 or not 0 <= b5-b1 < 3_600_000
                or (self.last_bar is not None and b5 < self.last_bar)):
            self.count = 0
            self.previous_eligible = False
            return result

        opposite = "short" if side == "long" else "long"
        bias, rsi, sma = h.get("bias"), float(h["rsi"]), float(h["smarsi"])
        trend = ("long" if bias == "BULLISH" and rsi > max(50, sma)
                 else "short" if bias == "BEARISH" and rsi < min(50, sma) else "neutral")
        candidates = {d: {} for d in ("long", "short")}
        for c in a.get("module_candidates") or []:
            name, direction, confidence = c.get("module"), c.get("direction"), c.get("confidence")
            if name in MODULE_MIN and direction in candidates and _finite(confidence) and MODULE_MIN[name] <= float(confidence) <= 1:
                candidates[direction][name] = max(float(confidence), candidates[direction].get(name, 0))
        opposed, aligned = candidates[opposite], candidates[side]
        sign = 1 if side == "long" else -1
        r = sign*(px-entry)/risk
        locked = sign*(sl-entry) >= 0
        stopped = sign*(px-sl) <= 0
        risk_score = 0 if stopped else 15 if locked or r >= .25 else 10 if r >= 0 else 5 if r > -.5 else 0
        def points(direction, maximum, neutral):
            return maximum if direction == side else 0 if direction == opposite else neutral
        components = {"trend": points(trend, 25, 12), "structure": points(structure, 25, 12),
                      "momentum": points(momentum, 20, 10), "risk": risk_score,
                      "opposite": 5 if opposed and aligned else 0 if opposed else 15}
        score = sum(components.values())
        label = "HEALTHY" if score >= 75 else "CAUTION" if score >= 50 else "WEAK" if score >= 30 else "CRITICAL"
        arb_score, threshold = a.get("selected_score"), a.get("score_threshold")
        arb_ok = (a.get("arbiter_reason") == "SELECTED" and a.get("direction") == opposite
                  and _finite(arb_score) and _finite(threshold) and arb_score >= threshold)
        support = len(opposed) >= 2 or (trend == opposite and max(opposed.values(), default=0) >= .80)
        eligible = (score < 50 and structure == opposite and momentum == opposite and arb_ok
                    and support and not aligned and not stopped)
        if self.last_bar != b5:
            consecutive = self.last_bar is not None and b5-self.last_bar == BAR
            self.count = (min(2, self.count+1) if consecutive and self.previous_eligible else 1) if eligible else 0
            self.last_bar = b5
            self.previous_eligible = eligible
        elif not eligible:
            self.count = 0
            self.previous_eligible = False
        confirmed = eligible and self.count >= 2
        decision = ("EARLY_EXIT" if paper else "SHADOW_EXIT") if confirmed else (
            "CONFIRMING" if eligible else "WATCH" if opposed or score < 50 else "HOLD")
        return dict(result, ready=True, score=score, label=label, components=components,
                    trend=trend.upper(), structure=a.get("structure", structure), momentum=momentum.upper(),
                    decision=decision, confirmation=self.count, opposing_modules=sorted(opposed),
                    aligned_modules=sorted(aligned), bar5_close_ms=b5, current_r=round(r, 3))
