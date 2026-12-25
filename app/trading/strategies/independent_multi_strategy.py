"""Independent four-module multi-strategy engine with a conflict-aware Arbiter.

This module intentionally subclasses SentinelV9Strategy so the production
router keeps its existing position lifecycle (TP1 partial, runner lock, hard
SL/TP, recovery and Telegram attribution). Only signal generation is replaced.
All inputs are closed candles; no exchange/order/risk-management code lives here.
"""
from __future__ import annotations

import os
import numpy as np

from .sentinel_position_compat_manager import SentinelV9Strategy
from .base import Signal, SignalType
from ..engines.adaptive_position_intelligence import AdaptivePositionIntelligence
from ..engines.position_manager import PositionUpdate


def _f(value, default=0.0):
    try:
        x = float(value)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _ohlc(candles):
    return (
        [_f(c.open) for c in candles],
        [_f(c.high) for c in candles],
        [_f(c.low) for c in candles],
        [_f(c.close) for c in candles],
        [_f(getattr(c, "volume", 0.0)) for c in candles],
    )


def _bar_start_ms(candle):
    ts = int(candle.timestamp)
    return ts * 1000 if 1_000_000_000 <= ts < 100_000_000_000 else ts


def _after_closed_15m(c5, c15_bar):
    end = _bar_start_ms(c15_bar) + 900_000
    return [i for i, c in enumerate(c5) if _bar_start_ms(c) >= end]


class _Module:
    name = "BASE"
    weight_env = "MS_WEIGHT_BASE"
    default_weight = 1.0

    def __init__(self):
        self.last_diagnostic = "NOT_EVALUATED"

    def evaluate(self, ctx):
        raise NotImplementedError

    def candidate(self, ctx, direction, confidence, setup, trigger, rr, evidence, stop=None, risk_atr=None):
        c5, price, atr5 = ctx["c5"], ctx["price"], ctx["atr5"]
        if len(c5) < 12 or atr5 <= 0:
            self.last_diagnostic = "REJECTED_INVALID_RISK_INPUT"
            return None
        op, hi, lo, cl, vol = _ohlc(c5)
        explicit_structure_stop = stop is not None
        if stop is None:
            if direction == "long":
                stop = min(lo[-8:-1]) - 0.15 * atr5
            else:
                stop = max(hi[-8:-1]) + 0.15 * atr5
        risk = abs(price - stop)
        # Preserve explicit structural invalidation levels. Never pull a
        # structure stop closer merely to fit the generic ATR envelope.
        min_risk = max(0.90 * atr5, 0.0040 * price)
        max_risk = 2.20 * (risk_atr if risk_atr is not None else atr5)
        # A 15m range invalidation is measured in 15m volatility, not 5m.
        # Bound this exception to a 1% stop; other modules keep the existing envelope.
        if risk_atr is not None:
            max_risk = min(max_risk, 0.01 * price)
        if min_risk > max_risk or risk <= 0:
            self.last_diagnostic = f"RISK_ENVELOPE_EMPTY min={min_risk:.6g} max={max_risk:.6g}"
            return None
        if (direction == "long" and stop >= price) or (direction == "short" and stop <= price):
            self.last_diagnostic = "RISK_STOP_WRONG_SIDE"
            return None
        if risk < min_risk or risk > max_risk:
            if explicit_structure_stop:
                self.last_diagnostic = f"STRUCTURE_STOP_OUTSIDE_ENVELOPE risk={risk:.6g} min={min_risk:.6g} max={max_risk:.6g}"
                return None
            risk = min(max(risk, min_risk), max_risk)
            stop = price - risk if direction == "long" else price + risk
        return {
            "module": self.name, "direction": direction,
            "confidence": max(0.0, min(0.99, float(confidence))),
            "entry": float(price), "stop_loss": float(stop),
            "risk": float(risk), "rr": float(rr),
            "setup": setup, "trigger": trigger, "evidence": evidence,
        }


class TrendStrategyModule(_Module):
    """Balanced V2: 1H directional bias, 15M quality, flexible 5M triggers."""
    name, weight_env, default_weight = "TREND", "MS_WEIGHT_TREND", 1.0

    def evaluate(self, ctx):
        self.last_diagnostic = "INSUFFICIENT_CLOSED_CANDLES"
        h1, c15, c5 = ctx["h1"], ctx["c15"], ctx["c5"]
        if len(h1) < 40 or len(c15) < 30 or len(c5) < 35:
            return None

        _, _, _, hclose, _ = _ohlc(h1)
        _, hi15, lo15, cl15, _ = _ohlc(c15)
        op, hi, lo, cl, vol = _ohlc(c5)
        atr5, atr15 = ctx["atr5"], ctx["atr15"]
        if atr5 <= 0 or atr15 <= 0:
            self.last_diagnostic = "INVALID_ATR"
            return None

        # 1H bias: EMA8/13, RSI/SMARSI, modest EMA separation and slope.
        e8, e13 = self_ema(hclose, 8), self_ema(hclose, 13)
        rsi, rsi_sma = self_rsi(hclose, 14), self_sma(self_rsi(hclose, 14), 7)
        h1_ranges = [max(0.0, _f(c.high) - _f(c.low)) for c in h1[-15:]]
        h1_atr = float(np.mean(h1_ranges[-14:])) if len(h1_ranges) >= 14 else 0.0
        if h1_atr <= 0 or not all(np.isfinite(x) for x in (e8[-1], e8[-4], e13[-1], rsi[-1], rsi_sma[-1])):
            self.last_diagnostic = "INVALID_1H_INDICATORS"
            return None

        gap_atr = abs(float(e8[-1] - e13[-1])) / h1_atr
        long_bias = e8[-1] > e13[-1] and e8[-1] > e8[-4] and rsi[-1] >= 50 and rsi[-1] > rsi_sma[-1]
        short_bias = e8[-1] < e13[-1] and e8[-1] < e8[-4] and rsi[-1] <= 50 and rsi[-1] < rsi_sma[-1]
        if gap_atr < 0.045:
            self.last_diagnostic = f"REJECTED_WEAK_1H_TREND gap_atr={gap_atr:.3f}"
            return None
        direction = "long" if long_bias else "short" if short_bias else None
        if direction is None:
            self.last_diagnostic = "REJECTED_1H_BIAS_OR_MOMENTUM_MISMATCH"
            return None

        # 15M quality is permissive by design: either directional structure
        # OR aligned EMA8/13 context is sufficient; strong opposition blocks.
        e15_8, e15_13 = self_ema(cl15, 8), self_ema(cl15, 13)
        if not np.isfinite(e15_8[-1]) or not np.isfinite(e15_13[-1]):
            self.last_diagnostic = "INVALID_15M_CONTEXT"
            return None
        structure = ctx.get("structure15", {}).get("direction", "neutral")
        m15_ema_dir = "long" if e15_8[-1] > e15_13[-1] else "short" if e15_8[-1] < e15_13[-1] else "neutral"
        aligned_structure = structure == direction
        aligned_ema = m15_ema_dir == direction
        opposing_structure = structure in ("long", "short") and structure != direction
        opposing_ema = m15_ema_dir in ("long", "short") and m15_ema_dir != direction
        if opposing_structure and opposing_ema:
            self.last_diagnostic = "REJECTED_15M_CONTEXT_OPPOSES_1H"
            return None
        if not (aligned_structure or aligned_ema):
            self.last_diagnostic = "REJECTED_15M_CONTEXT_NEUTRAL"
            return None

        # 5M execution: evaluate only closed candles. Four independent entry
        # paths; WMA10/20 is a fresh cross trigger, not a replacement for the
        # pullback/BOS/sweep alternatives.
        ema9, ema20 = self_ema(cl, 9), self_ema(cl, 20)
        def _wma(values, period):
            out = np.full(len(values), np.nan, dtype=float)
            weights = np.arange(1, period + 1, dtype=float)
            denom = float(weights.sum())
            for j in range(period - 1, len(values)):
                window = np.asarray(values[j - period + 1:j + 1], dtype=float)
                if np.all(np.isfinite(window)):
                    out[j] = float(np.dot(window, weights) / denom)
            return out
        wma10, wma20 = _wma(cl, 10), _wma(cl, 20)
        if not all(np.isfinite(x) for x in (ema9[-1], ema20[-1], wma10[-1], wma10[-2], wma20[-1], wma20[-2])):
            self.last_diagnostic = "INVALID_5M_MOVING_AVERAGE"
            return None
        body = abs(cl[-1] - op[-1])
        candle_range = max(hi[-1] - lo[-1], 1e-12)
        bullish, bearish = cl[-1] > op[-1], cl[-1] < op[-1]
        lookback_low, lookback_high = min(lo[-7:-1]), max(hi[-7:-1])
        tol = 0.15 * atr5

        if direction == "long":
            pullback_touch = any(lo[i] <= ema9[i] + 0.20 * atr5 or lo[i] <= ema20[i] + 0.10 * atr5
                                 for i in range(len(c5)-4, len(c5)-1))
            pullback = pullback_touch and bullish and cl[-1] > ema9[-1]
            bos_level = max(hi[-6:-2])
            bos_retest = cl[-2] > bos_level and lo[-1] <= bos_level + tol and cl[-1] > bos_level and bullish
            sweep_reclaim = lo[-1] < lookback_low and cl[-1] > lookback_low and bullish
            wma_cross = wma10[-2] <= wma20[-2] and wma10[-1] > wma20[-1]
            chase = (cl[-1] - ema9[-1]) / atr5
        else:
            pullback_touch = any(hi[i] >= ema9[i] - 0.20 * atr5 or hi[i] >= ema20[i] - 0.10 * atr5
                                 for i in range(len(c5)-4, len(c5)-1))
            pullback = pullback_touch and bearish and cl[-1] < ema9[-1]
            bos_level = min(lo[-6:-2])
            bos_retest = cl[-2] < bos_level and hi[-1] >= bos_level - tol and cl[-1] < bos_level and bearish
            sweep_reclaim = hi[-1] > lookback_high and cl[-1] < lookback_high and bearish
            wma_cross = wma10[-2] >= wma20[-2] and wma10[-1] < wma20[-1]
            chase = (ema9[-1] - cl[-1]) / atr5

        if body > 1.45 * atr5:
            self.last_diagnostic = "REJECTED_OVERSIZED_5M_SIGNAL_CANDLE"
            return None
        if chase > 0.95:
            self.last_diagnostic = f"REJECTED_5M_CHASE_DISTANCE_ATR={chase:.2f}"
            return None
        if not (pullback or bos_retest or sweep_reclaim or wma_cross):
            self.last_diagnostic = "WAITING_PULLBACK_OR_BOS_RETEST_OR_SWEEP_RECLAIM_OR_WMA_CROSS"
            return None

        triggers = [name for flag, name in (
            (pullback, "PULLBACK_RECLAIM"),
            (bos_retest, "MICRO_BOS_RETEST"),
            (sweep_reclaim, "LIQUIDITY_SWEEP_RECLAIM"),
            (wma_cross, "WMA10_20_CROSS"),
        ) if flag]
        # Use the last confirmed 5m close for the candidate price/SL calculation,
        # not the live ticker sampled after the signal candle.
        trend_ctx = dict(ctx)
        trend_ctx["price"] = float(cl[-1])
        confidence = 0.66 + 0.06 * int(pullback) + 0.07 * int(bos_retest) + 0.07 * int(sweep_reclaim) + 0.06 * int(wma_cross)
        confidence += 0.025 if aligned_structure and aligned_ema else 0.0
        confidence += min(0.035, gap_atr * 0.025)
        setup = "TREND_V2_" + "_".join(triggers)
        self.last_diagnostic = "READY_" + direction.upper() + "_" + "+".join(triggers)
        return self.candidate(
            trend_ctx, direction, confidence, setup, "+".join(triggers), 2.2,
            {
                "trend_version": "BALANCED_V2",
                "1h_ema8": round(float(e8[-1]), 8),
                "1h_ema13": round(float(e13[-1]), 8),
                "1h_ema_gap_atr": round(gap_atr, 3),
                "1h_rsi": round(float(rsi[-1]), 2),
                "1h_smarsi": round(float(rsi_sma[-1]), 2),
                "15m_structure": structure,
                "15m_ema_direction": m15_ema_dir,
                "15m_quality": "STRUCTURE_AND_EMA" if aligned_structure and aligned_ema else "STRUCTURE" if aligned_structure else "EMA",
                "5m_ema9": round(float(ema9[-1]), 8),
                "5m_ema20": round(float(ema20[-1]), 8),
                "5m_wma10": round(float(wma10[-1]), 8),
                "5m_wma20": round(float(wma20[-1]), 8),
                "5m_wma_cross": bool(wma_cross),
                "5m_entry_close": round(float(cl[-1]), 8),
                "5m_chase_atr": round(float(chase), 3),
                "entry_checks": {
                    "pullback_reclaim": bool(pullback),
                    "micro_bos_retest": bool(bos_retest),
                    "liquidity_sweep_reclaim": bool(sweep_reclaim),
                    "wma10_20_cross": bool(wma_cross),
                },
                "not_extended": True,
            },
        )


class RangeStrategyModule(_Module):
    name, weight_env, default_weight = "RANGE", "MS_WEIGHT_RANGE", 0.9

    def evaluate(self, ctx):
        self.last_diagnostic = "INSUFFICIENT_CLOSED_CANDLES"
        c15, c5, h1 = ctx["c15"], ctx["c5"], ctx["h1"]
        if len(c15) < 40 or len(c5) < 30 or len(h1) < 30:
            return None
        _, hi15, lo15, cl15, _ = _ohlc(c15)
        op, hi, lo, cl, _ = _ohlc(c5)
        hclose = _ohlc(h1)[3]
        atr15, atr5 = ctx["atr15"], ctx["atr5"]
        if atr15 <= 0 or atr5 <= 0:
            self.last_diagnostic = "INVALID_ATR"
            return None
        top, bottom = max(hi15[-37:-5]), min(lo15[-37:-5])
        width = top - bottom
        width_atr = width / atr15
        if width <= 0 or not (2.0 <= width_atr <= 7.0):
            self.last_diagnostic = f"RANGE_WIDTH_OUTSIDE_2_7_ATR width={width_atr:.2f}"
            return None
        location = (ctx["price"] - bottom) / width
        if not (0.0 <= location <= 1.0):
            self.last_diagnostic = "PRICE_OUTSIDE_RANGE"
            return None
        if 0.30 < location < 0.70:
            self.last_diagnostic = f"WAIT_RANGE_EDGE location={location:.2f}"
            return None
        e8, e13 = self_ema(hclose, 8), self_ema(hclose, 13)
        rsi = self_rsi(hclose, 14)
        rsi_ma = self_sma(rsi, 7)
        if not all(np.isfinite(x) for x in (e8[-1], e13[-1], rsi[-1], rsi_ma[-1])):
            self.last_diagnostic = "INVALID_1H_INDICATORS"
            return None
        direction = "long" if location <= 0.30 else "short"
        long = direction == "long"
        h1_bull, h1_bear = e8[-1] > e13[-1], e8[-1] < e13[-1]
        if (long and h1_bear and rsi[-1] < 46 and rsi[-1] < rsi_ma[-1]) or (
                not long and h1_bull and rsi[-1] > 54 and rsi[-1] > rsi_ma[-1]):
            self.last_diagnostic = "REJECTED_STRONG_OPPOSING_1H"
            return None
        # Freeze the pre-raid structure, then find a later closed CHOCH.
        raids = [i for i in range(len(c15)-4, len(c15)-1)
                 if (lo15[i] < bottom < cl15[i] if long else hi15[i] > top > cl15[i])]
        if not raids:
            self.last_diagnostic = "WAIT_15M_LIQUIDITY_SWEEP"
            return None
        self.last_diagnostic = "WAIT_15M_CHOCH_AFTER_SWEEP"
        # Search all recent raids rather than letting the latest incomplete raid
        # mask an earlier complete setup.
        for raid in reversed(raids):
            level = max(hi15[raid-3:raid]) if long else min(lo15[raid-3:raid])
            choch = next((i for i in range(raid+1, len(c15))
                          if (cl15[i] > level if long else cl15[i] < level)), None)
            if choch is None:
                continue
            self.last_diagnostic = "WAIT_5M_BOS_AFTER_15M_CHOCH"
            for j in reversed(_after_closed_15m(c5, c15[choch])):
                if j < 4 or j >= len(c5)-1:
                    continue
                micro = max(hi[j-4:j]) if long else min(lo[j-4:j])
                if not (cl[j] > micro if long else cl[j] < micro):
                    continue
                self.last_diagnostic = "WAIT_5M_RETEST_AFTER_BOS"
                candle_range = max(hi[-1]-lo[-1], 1e-12)
                retest = (lo[-1] <= micro + .12*atr5 and cl[-1] > micro
                          and cl[-1] > op[-1] and cl[-1] >= lo[-1]+.60*candle_range) if long else (
                          hi[-1] >= micro-.12*atr5 and cl[-1] < micro
                          and cl[-1] < op[-1] and cl[-1] <= lo[-1]+.40*candle_range)
                # No intervening invalidation through the frozen BOS level.
                if not retest or any((cl[k] <= micro if long else cl[k] >= micro)
                                     for k in range(j+1, len(c5)-1)):
                    continue
                stop = min(bottom, lo15[raid])-.15*atr15 if long else max(top, hi15[raid])+.15*atr15
                self.last_diagnostic = f"READY_{direction.upper()}_RANGE"
                return self.candidate(
                    ctx, direction, .78 + .04*int(h1_bull if long else h1_bear),
                    "RANGE_LOW_SWEEP_CHOCH_RETEST" if long else "RANGE_HIGH_SWEEP_CHOCH_RETEST",
                    "15M_SWEEP_CHOCH_5M_MICRO_BOS_RETEST", 2.0,
                    {"range_width_atr": round(width_atr,2), "location": round(location,3),
                     "sweep_bar": raid, "choch_bar": choch, "micro_bos_bar": j,
                     "micro_level": micro, "1h_rsi": round(float(rsi[-1]),2)},
                    stop=stop, risk_atr=atr15,
                )
        return None


class BreakoutStrategyModule(_Module):
    name, weight_env, default_weight = "BREAKOUT", "MS_WEIGHT_BREAKOUT", 1.0

    def evaluate(self, ctx):
        self.last_diagnostic = "INSUFFICIENT_CLOSED_CANDLES"
        c15, c5 = ctx["c15"], ctx["c5"]
        if len(c15) < 45 or len(c5) < 25:
            return None
        op15, hi15, lo15, cl15, v15 = _ohlc(c15)
        op, hi, lo, cl, vol = _ohlc(c5)
        atr15, atr5 = ctx["atr15"], ctx["atr5"]
        if atr15 <= 0 or atr5 <= 0:
            self.last_diagnostic = "INVALID_ATR"
            return None

        compression_limit = _env_float("MS_BREAKOUT_COMPRESSION_ATR", 4.5)
        volume_min = _env_float("MS_BREAKOUT_MIN_VOLUME_RATIO", 1.05)
        retest_buffer = _env_float("MS_BREAKOUT_RETEST_BUFFER_ATR", 0.15)
        max_chase = _env_float("MS_BREAKOUT_MAX_CHASE_ATR", 0.65)
        max_body = _env_float("MS_BREAKOUT_MAX_SIGNAL_BODY_ATR", 1.50)
        breakout_window = max(1, min(4, int(_env_float("MS_BREAKOUT_LOOKBACK_15M", 4))))

        vavg = float(np.mean(vol[-21:-1])) if len(vol) >= 21 else 0.0
        vr = vol[-1] / max(vavg, 1e-12) if vavg > 0 else 0.0
        body = abs(cl[-1] - op[-1])
        if body > max_body * atr5:
            self.last_diagnostic = "REJECTED_OVERSIZED_5M_SIGNAL_CANDLE"
            return None
        if vavg > 0 and vr < volume_min:
            self.last_diagnostic = f"REJECTED_LOW_VOLUME ratio={vr:.2f} min={volume_min:.2f}"
            return None

        # Search for a recent CLOSED 15m breakout. The breakout level is
        # frozen from bars preceding that breakout, not recalculated at entry.
        found = None
        first = max(20, len(c15) - breakout_window)
        for i in range(len(c15) - 1, first - 1, -1):
            prior_high = max(hi15[i-20:i])
            prior_low = min(lo15[i-20:i])
            compression = (max(hi15[i-12:i]) - min(lo15[i-12:i])) / atr15
            if compression > compression_limit:
                continue
            if cl15[i] > prior_high and cl15[i] > op15[i]:
                found = ("long", prior_high, i, compression)
                break
            if cl15[i] < prior_low and cl15[i] < op15[i]:
                found = ("short", prior_low, i, compression)
                break

        if found is None:
            self.last_diagnostic = "NO_RECENT_15M_CLOSED_BREAKOUT_AFTER_COMPRESSION"
            return None

        direction, level, breakout_i, compression = found
        # Approximate the corresponding 5m segment from the number of
        # completed 15m bars since the breakout. Require the retest on an
        # earlier closed 5m candle and continuation on the latest closed bar.
        bars_since = max(0, len(c15) - 1 - breakout_i)
        retest_indices = [j for j in _after_closed_15m(c5, c15[breakout_i]) if j < len(c5)-1]
        tol = retest_buffer * atr5
        retest_i = None
        if direction == "long":
            for j in retest_indices:
                touched = lo[j] <= level + tol
                reclaimed = cl[j] > level and cl[j] > op[j]
                if touched and reclaimed:
                    retest_i = j
            if retest_i is None:
                self.last_diagnostic = "WAITING_5M_RETEST_OF_BREAKOUT_LEVEL"
                return None
            continuation = (
                cl[-1] > max(hi[-4:-1]) and cl[-1] > op[-1]
                and cl[-1] > level
            )
            chase = (cl[-1] - level) / atr5
            if chase > max_chase:
                self.last_diagnostic = f"REJECTED_CHASE_DISTANCE_ATR={chase:.2f}"
                return None
            if not continuation:
                self.last_diagnostic = "RETEST_CONFIRMED_WAITING_5M_CONTINUATION"
                return None
        else:
            for j in retest_indices:
                touched = hi[j] >= level - tol
                rejected = cl[j] < level and cl[j] < op[j]
                if touched and rejected:
                    retest_i = j
            if retest_i is None:
                self.last_diagnostic = "WAITING_5M_RETEST_OF_BREAKDOWN_LEVEL"
                return None
            continuation = (
                cl[-1] < min(lo[-4:-1]) and cl[-1] < op[-1]
                and cl[-1] < level
            )
            chase = (level - cl[-1]) / atr5
            if chase > max_chase:
                self.last_diagnostic = f"REJECTED_CHASE_DISTANCE_ATR={chase:.2f}"
                return None
            if not continuation:
                self.last_diagnostic = "RETEST_CONFIRMED_WAITING_5M_CONTINUATION"
                return None

        # The latest 15m close must still hold outside the old range. This
        # blocks a failed breakout that has closed back into the prior range.
        if direction == "long" and cl15[-1] <= level:
            self.last_diagnostic = "REJECTED_15M_CLOSE_BACK_INSIDE_RANGE"
            return None
        if direction == "short" and cl15[-1] >= level:
            self.last_diagnostic = "REJECTED_15M_CLOSE_BACK_INSIDE_RANGE"
            return None

        self.last_diagnostic = f"READY_{direction.upper()}_BREAKOUT_RETEST_CONTINUATION"
        confidence = min(0.92, 0.68 + min(vr, 2.0) * 0.07) if vavg > 0 else 0.68
        return self.candidate(
            ctx, direction, confidence,
            "BREAKOUT_RETEST_CONTINUATION",
            "15M_COMPRESSION_BREAKOUT_5M_RETEST_MICRO_BOS",
            2.4,
            {
                "breakout_level": round(float(level), 8),
                "compression_atr": round(float(compression), 2),
                "volume_ratio": round(float(vr), 2) if vavg > 0 else None,
                "volume_gate": "passed" if vavg > 0 else "unavailable_skipped",
                "retest_buffer_atr": retest_buffer,
                "chase_distance_atr": round(float(chase), 2),
                "retest_confirmed": True,
                "continuation_confirmed": True,
                "15m_breakout_bars_ago": bars_since,
            },
        )


class SMCICTStrategyModule(_Module):
    name, weight_env, default_weight = "SMC_ICT", "MS_WEIGHT_SMC", 1.1

    def evaluate(self, ctx):
        c5 = ctx["c5"]
        if len(c5) < 35:
            self.last_diagnostic = "INSUFFICIENT_CLOSED_CANDLES"
            return None
        op, hi, lo, cl, vol = _ohlc(c5)
        atr = ctx["atr5"]
        if atr <= 0:
            self.last_diagnostic = "INVALID_ATR"
            return None

        # A single chronological setup is required: accumulation -> sweep ->
        # displacement/MSS -> flipped FVG -> first retest/rejection.
        self.last_diagnostic = "WAIT_SWEEP_AFTER_ACCUMULATION"

        first_sweep = max(12, len(c5) - 12)
        last_sweep = len(c5) - 3
        setups = []
        for direction in ("long", "short"):
            sweeps = []
            for i in range(first_sweep, last_sweep):
                left = max(0, i - 8)
                if direction == "long":
                    level = min(lo[left:i]) if i > left else lo[i]
                    swept = lo[i] < level and cl[i] > level
                else:
                    level = max(hi[left:i]) if i > left else hi[i]
                    swept = hi[i] > level and cl[i] < level
                if swept:
                    sweeps.append(i)

            for sweep_i in reversed(sweeps):
                accumulation_atr = (max(hi[sweep_i-12:sweep_i]) - min(lo[sweep_i-12:sweep_i])) / atr
                if accumulation_atr > _env_float("MS_SMC_ACCUMULATION_ATR", 4.0):
                    self.last_diagnostic = "REJECTED_NO_PRE_SWEEP_ACCUMULATION"
                    continue
                self.last_diagnostic = "WAIT_MSS_DISPLACEMENT_AFTER_SWEEP"

                # Displacement must occur AFTER this exact sweep and must break
                # the pre-sweep local structure (MSS), not merely coexist nearby.
                pivot_left = max(0, sweep_i - 8)
                pivot_right = sweep_i
                if pivot_right <= pivot_left:
                    continue
                mss_level = max(hi[pivot_left:pivot_right]) if direction == "long" else min(lo[pivot_left:pivot_right])
                displacement_i = None
                for i in range(sweep_i + 1, len(c5) - 1):
                    candle_range = max(hi[i] - lo[i], 1e-12)
                    if direction == "long":
                        displacement = (
                            cl[i] > op[i] and cl[i] - op[i] >= 0.60 * atr
                            and cl[i] >= lo[i] + 0.75 * candle_range
                            and cl[i] > mss_level
                        )
                    else:
                        displacement = (
                            cl[i] < op[i] and op[i] - cl[i] >= 0.60 * atr
                            and cl[i] <= lo[i] + 0.25 * candle_range
                            and cl[i] < mss_level
                        )
                    if displacement:
                        displacement_i = i
                        break
                if displacement_i is None:
                    continue

                self.last_diagnostic = "WAIT_OPPOSITE_FVG_FLIP"
                # Find an opposite-direction FVG formed after the sweep and
                # reclaimed by the displacement. This defines the iFVG zone.
                zone = None
                for i in range(sweep_i, displacement_i):
                    if direction == "long":
                        gap_low, gap_high = float(hi[i]), float(lo[i - 2])
                        flipped = gap_high > gap_low and cl[displacement_i] > gap_high
                    else:
                        gap_low, gap_high = float(hi[i - 2]), float(lo[i])
                        flipped = gap_high > gap_low and cl[displacement_i] < gap_low
                    if flipped:
                        zone = (gap_low, gap_high, i)
                if zone is None:
                    continue

                self.last_diagnostic = "WAIT_FRESH_IFVG_RETEST"
                gap_low, gap_high, gap_i = zone
                # Zone must be fresh: no intervening candle may have traded into
                # it between the flip and the current (first) retest candle.
                if displacement_i + 1 < len(c5) - 1:
                    intervening = range(displacement_i + 1, len(c5) - 1)
                    if direction == "long":
                        stale = any(lo[j] <= gap_high and hi[j] >= gap_low for j in intervening)
                    else:
                        stale = any(hi[j] >= gap_low and lo[j] <= gap_high for j in intervening)
                    if stale:
                        self.last_diagnostic = "REJECTED_STALE_IFVG"
                        continue

                candle_range = max(hi[-1] - lo[-1], 1e-12)
                if direction == "long":
                    retest = (
                        lo[-1] <= gap_high + 0.12 * atr
                        and lo[-1] >= gap_low - 0.25 * atr
                        and cl[-1] > gap_high and cl[-1] > op[-1]
                        and cl[-1] >= lo[-1] + 0.60 * candle_range
                    )
                else:
                    retest = (
                        hi[-1] >= gap_low - 0.12 * atr
                        and hi[-1] <= gap_high + 0.25 * atr
                        and cl[-1] < gap_low and cl[-1] < op[-1]
                        and cl[-1] <= lo[-1] + 0.40 * candle_range
                    )
                if retest:
                    setups.append((direction, sweep_i, displacement_i, gap_low, gap_high, gap_i, mss_level, accumulation_atr))

        if not setups:
            return None

        direction, sweep_i, displacement_i, gap_low, gap_high, gap_i, mss_level, accumulation_atr = max(setups, key=lambda x: (x[2], x[1]))
        self.last_diagnostic = f"READY_{direction.upper()}_SWEEP_MSS_IFVG_FIRST_RETEST"
        return self.candidate(
            ctx, direction, 0.82, "SMC_SWEEP_MSS_IFVG_FIRST_RETEST",
            "SWEEP_DISPLACEMENT_MSS_IFVG_FRESH_RETEST", 2.6,
            {
                "accumulation_atr": round(accumulation_atr, 2),
                "sweep": "sell-side" if direction == "long" else "buy-side",
                "sweep_bar_index": sweep_i,
                "displacement_mss_bar_index": displacement_i,
                "mss_level": round(float(mss_level), 8),
                "ifvg": "bearish-gap-flipped-support" if direction == "long" else "bullish-gap-flipped-resistance",
                "ifvg_zone": [round(gap_low, 8), round(gap_high, 8)],
                "ifvg_origin_bar_index": gap_i,
                "fresh_first_retest": True,
            },
        )


class Arbiter:
    """Multi-Strategy-specific weighted arbiter; independent of EMA Hybrid rules."""
    MODULES = {
        "TREND": ("MS_WEIGHT_TREND", 1.0, 0.64),
        "RANGE": ("MS_WEIGHT_RANGE", 0.9, 0.76),
        "BREAKOUT": ("MS_WEIGHT_BREAKOUT", 1.0, 0.68),
        "SMC_ICT": ("MS_WEIGHT_SMC", 1.1, 0.78),
    }

    def __init__(self):
        # Confidence remains on the module's 0..1 scale. These are NOT
        # EMA-Hybrid's 59/100 score rules.
        self.min_confidence = _env_float("MS_ARB_MIN_CONFIDENCE", 0.62)
        self.conflict_ratio = _env_float("MS_ARB_CONFLICT_RATIO", 1.35)
        self.confluence_bonus = _env_float("MS_ARB_CONFLUENCE_BONUS", 0.025)
        self.conflict_penalty = _env_float("MS_ARB_CONFLICT_PENALTY", 0.04)

    REGIME_MULTIPLIERS = {
        "TREND": {"TREND": 1.35, "RANGE": 0.65, "BREAKOUT": 1.10, "SMC_ICT": 0.90},
        "RANGE": {"TREND": 0.80, "RANGE": 1.30, "BREAKOUT": 0.75, "SMC_ICT": 1.15},
        "EXPANSION": {"TREND": 1.10, "RANGE": 0.60, "BREAKOUT": 1.35, "SMC_ICT": 1.00},
        "NEUTRAL": {"TREND": 1.00, "RANGE": 1.00, "BREAKOUT": 1.00, "SMC_ICT": 1.00},
    }

    def _module_weight(self, module, regime="NEUTRAL"):
        env, default, _ = self.MODULES[module]
        base = min(3.0, max(0.10, _env_float(env, default)))
        multiplier = self.REGIME_MULTIPLIERS.get(regime, self.REGIME_MULTIPLIERS["NEUTRAL"]).get(module, 1.0)
        return base * multiplier

    def choose(self, candidates, regime="NEUTRAL"):
        if not candidates:
            return None, {
                "reason": "NO_MODULE_CANDIDATE",
                "scores": {"long": 0.0, "short": 0.0},
                "support": {"long": 0.0, "short": 0.0},
                "confluence": {"long": [], "short": []},
            }

        # One candidate per module is expected. Ignore malformed/duplicate
        # candidates defensively so one module cannot amplify its own vote.
        unique = {}
        invalid = []
        for candidate in candidates:
            module = candidate.get("module")
            direction = candidate.get("direction")
            confidence = _f(candidate.get("confidence"), -1.0)
            if module not in self.MODULES or direction not in ("long", "short") or not (0.0 <= confidence <= 0.99):
                invalid.append(str(module))
                continue
            previous = unique.get(module)
            if previous is None or confidence > _f(previous.get("confidence")):
                unique[module] = candidate
        valid = list(unique.values())
        if not valid:
            return None, {
                "reason": "NO_VALID_CANDIDATE",
                "scores": {"long": 0.0, "short": 0.0},
                "invalid_candidates": invalid,
            }

        groups = {"long": [], "short": []}
        for candidate in valid:
            groups[candidate["direction"]].append(candidate)

        side = {}
        for direction, group in groups.items():
            weighted = [(c, self._module_weight(c["module"], regime)) for c in group]
            weight_sum = sum(weight for _, weight in weighted)
            support = sum(_f(c["confidence"]) * weight for c, weight in weighted)
            quality = support / weight_sum if weight_sum else 0.0
            # Confluence is deliberately capped: modules share price data and are not independent votes.
            bonus = min(0.03, self.confluence_bonus * max(0, len(group) - 1))
            side[direction] = {
                "quality": quality,
                "support": support,
                "weight": weight_sum,
                "count": len(group),
                "modules": [c["module"] for c in group],
                "bonus": bonus,
                "score": min(0.99, quality + bonus),
            }

        active = [direction for direction in ("long", "short") if groups[direction]]
        conflict_penalty = 0.0
        if len(active) == 2:
            long_support, short_support = side["long"]["support"], side["short"]["support"]
            high, low = max(long_support, short_support), min(long_support, short_support)
            support_ratio = high / max(low, 1e-12)
            # A meaningful opposing vote blocks entry. A clearly weaker
            # opposing vote is recorded and penalizes, but does not veto.
            if support_ratio < self.conflict_ratio:
                return None, {
                    "reason": "DIRECTION_CONFLICT",
                    "scores": {d: round(side[d]["score"], 4) for d in ("long", "short")},
                    "quality": {d: round(side[d]["quality"], 4) for d in ("long", "short")},
                    "support": {d: round(side[d]["support"], 4) for d in ("long", "short")},
                    "support_ratio": round(support_ratio, 3),
                    "conflict_ratio_required": self.conflict_ratio,
                    "confluence": {d: side[d]["modules"] for d in ("long", "short")},
                }
            direction = "long" if long_support > short_support else "short"
            conflict_penalty = self.conflict_penalty
        else:
            direction = active[0]

        chosen_side = side[direction]
        score = max(0.0, chosen_side["score"] - conflict_penalty)
        if chosen_side["count"] == 1:
            module = chosen_side["modules"][0]
            single_min = self.MODULES[module][2]
            if chosen_side["quality"] < single_min:
                return None, {
                    "reason": "SINGLE_MODULE_BELOW_QUALITY",
                    "scores": {d: round(side[d]["score"], 4) for d in ("long", "short")},
                    "quality": round(chosen_side["quality"], 4),
                    "single_module_minimum": single_min,
                    "selected_direction": direction,
                    "confluence": chosen_side["modules"],
                }
        if score < self.min_confidence:
            return None, {
                "reason": "BELOW_ARB_MIN_CONFIDENCE",
                "scores": {d: round(side[d]["score"], 4) for d in ("long", "short")},
                "confidence": round(score, 4),
                "minimum": self.min_confidence,
                "selected_direction": direction,
            }

        same_direction = groups[direction]
        winner = max(
            same_direction,
            key=lambda c: (
                _f(c.get("confidence")) * self._module_weight(c["module"], regime),
                _f(c.get("rr")),
            ),
        )
        out = dict(winner)
        out["arbiter_confidence"] = score
        out["confluence"] = chosen_side["modules"]
        return out, {
            "reason": "SELECTED",
            "market_regime": regime,
            "selected_direction": direction,
            "scores": {d: round(side[d]["score"], 4) for d in ("long", "short")},
            "quality": {d: round(side[d]["quality"], 4) for d in ("long", "short")},
            "support": {d: round(side[d]["support"], 4) for d in ("long", "short")},
            "support_ratio": round(
                max(side["long"]["support"], side["short"]["support"])
                / max(min(side["long"]["support"], side["short"]["support"]), 1e-12), 3
            ) if len(active) == 2 else None,
            "confidence": round(score, 4),
            "minimum": self.min_confidence,
            "conflict_penalty": conflict_penalty,
            "confluence": chosen_side["modules"],
            "candidate_count": len(valid),
            "invalid_candidates": invalid,
        }

def _env_float(name, default):
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


def self_ema(values, period):
    arr = np.asarray(values, dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) < period:
        return out
    out[period-1] = np.mean(arr[:period])
    k = 2.0 / (period + 1)
    for i in range(period, len(arr)):
        out[i] = arr[i] * k + out[i-1] * (1-k)
    return out


def self_sma(values, period):
    arr = np.asarray(values, dtype=float)
    out = np.full(len(arr), np.nan)
    for i in range(period-1, len(arr)):
        w = arr[i-period+1:i+1]
        if np.all(np.isfinite(w)):
            out[i] = np.mean(w)
    return out


def self_rsi(values, period=14):
    arr = np.asarray(values, dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) <= period:
        return out
    delta = np.diff(arr)
    gains = np.maximum(delta, 0.0)
    losses = np.maximum(-delta, 0.0)
    ag, al = np.mean(gains[:period]), np.mean(losses[:period])
    for i in range(period, len(arr)):
        if i > period:
            ag = (ag * (period-1) + gains[i-1]) / period
            al = (al * (period-1) + losses[i-1]) / period
        if al <= 1e-12:
            out[i] = 100.0 if ag > 1e-12 else 50.0
        else:
            out[i] = 100.0 - 100.0 / (1.0 + ag / al)
    return out


class IndependentMultiStrategy(SentinelV9Strategy):
    """One symbol-level strategy wrapper; four modules vote independently."""
    VERSION = "MS1.3"
    entry_tf = "5m"

    def __init__(self, symbol: str, **kwargs):
        super().__init__(symbol, **kwargs)
        # Keep the SentinelV9 key so the existing lifecycle/recovery router
        # resolves open positions to this strategy instance after deployment.
        self.name = f"SentinelV9({symbol})"
        # Human-facing label is separate from the stable key used by recovery.
        self.display_name = f"IndependentMultiStrategy({symbol})"
        self.modules = [
            TrendStrategyModule(), RangeStrategyModule(),
            BreakoutStrategyModule(), SMCICTStrategyModule(),
        ]
        self.arbiter = Arbiter()
        self._latest_analysis = {}
        self._adaptive_engine = AdaptivePositionIntelligence()
        self._adaptive_health = {}

    def attach_existing_position(self, *args, **kwargs):
        super().attach_existing_position(*args, **kwargs)
        self._adaptive_engine.reset()
        self._adaptive_health = {}

    def record_closed_trade(self, *args, **kwargs):
        super().record_closed_trade(*args, **kwargs)
        self._adaptive_engine.reset()
        self._adaptive_health = {}

    def adaptive_position_update(self, position, *, paper, now_ms=None):
        if self._pending_entry or self._open_position != position.get("side"):
            self._adaptive_health = {}
            return None
        health = self._adaptive_engine.evaluate(
            self._latest_analysis, position, self._initial_risk, paper=paper, now_ms=now_ms)
        self._adaptive_health = health
        if paper and health["decision"] == "EARLY_EXIT":
            return PositionUpdate(action="close", close_pct=1.0,
                reason=f"ADAPTIVE_POSITION_EXIT score={health['score']}/100 confirms=2/2 opposing={','.join(health['opposing_modules'])}",
                exit_score=100-health['score'])
        return None

    def cancel_pending_entry(self, reason: str = ""):
        """Rollback the optimistic entry state when no order was opened."""
        if not self._pending_entry:
            return
        self._open_position = None
        self._pending_entry = False
        self._entry_price = None
        self._entry_sl = None
        self._entry_tp = None
        self._initial_risk = None
        self._tp1_done = False

    def _structure_snapshot(self, candles):
        if len(candles) < 12:
            return {"direction": "neutral", "label": "INSUFFICIENT"}
        highs, lows = self._pivot_points(candles, 2)
        if len(highs) < 2 or len(lows) < 2:
            return {"direction": "neutral", "label": "RANGE"}
        hh = highs[-1][1] > highs[-2][1]
        hl = lows[-1][1] > lows[-2][1]
        lh = highs[-1][1] < highs[-2][1]
        ll = lows[-1][1] < lows[-2][1]
        close = float(candles[-1].close)
        bos_up = close > highs[-1][1]
        bos_down = close < lows[-1][1]
        if bos_up or (hh and hl):
            return {"direction": "long", "label": "HH_HL_BOS" if bos_up else "HH_HL"}
        if bos_down or (lh and ll):
            return {"direction": "short", "label": "LH_LL_BOS" if bos_down else "LH_LL"}
        return {"direction": "neutral", "label": "MIXED"}

    def _ms_hold(self, price, reason, analysis=None, extra=None):
        meta = {
            "strategy": "SENTINEL_V9",  # stable position/recovery key
            "engine": "INDEPENDENT_MULTI_STRATEGY",
            "architecture": "INDEPENDENT_TREND_RANGE_BREAKOUT_SMC__ARBITER",
            "version": self.VERSION,
            "entry_tf": "5m_closed",
            "mtf_used": "1h_15m_5m_closed",
            "analysis_15m": analysis or self._latest_analysis or {},
            "hold_reason": reason,
        }
        if extra:
            meta.update(extra)
        return self._hold(price, reason, meta)

    async def analyze(self, candles, current_price, mtf_candles=None):
        mtf = mtf_candles or {}
        c15 = self._closed_candle_series(candles, self.FIFTEEN_MIN_MS)
        c5 = self._closed_candle_series(mtf.get("5m", []), self.FIVE_MIN_MS)
        c1h = self._closed_candle_series(mtf.get("1h", []), 60 * 60_000)
        self._latest_15m, self._latest_5m = c15, c5
        self._latest_1h = c1h
        px = _f(current_price)

        warmup = {"1h": len(c1h), "15m": len(c15), "5m": len(c5),
                  "required": {"1h": 40, "15m": 55, "5m": 35}}
        if len(c15) < 55 or len(c5) < 35 or len(c1h) < 40:
            self._latest_analysis = {}
            return self._ms_hold(px, "WARMUP_INSUFFICIENT_CLOSED_CANDLES",
                                 extra={"warmup": warmup})

        bar5_ts = int(self._bar_ts(c5[-1]))
        if self._last_5m_evaluated_ts == bar5_ts:
            return self._ms_hold(px, "SAME_CLOSED_5M_BAR_CACHED")
        self._last_5m_evaluated_ts = bar5_ts
        bar15_ts = int(self._bar_ts(c15[-1]))
        if self._open_position is None and self._last_entry_15m_ts == bar15_ts:
            return self._ms_hold(px, "ONE_ENTRY_PER_CLOSED_15M_BAR")
        if self._open_position is None and self._last_exit_5m_ts is not None and bar5_ts - self._last_exit_5m_ts < self.EXIT_COOLDOWN_5M_BARS * self.FIVE_MIN_MS:
            return self._ms_hold(px, "POST_EXIT_5M_COOLDOWN")

        atr15 = self.atr(c15, 14)
        atr5 = self.atr(c5, 14)
        if not (np.isfinite(atr15[-1]) and np.isfinite(atr5[-1])):
            self._latest_analysis = {}
            return self._ms_hold(px, "ATR_WARMUP")
        structure = self._structure_snapshot(c15)
        hclose = _ohlc(c1h)[3]
        ema8, ema13 = self_ema(hclose, 8), self_ema(hclose, 13)
        rsi1h = self_rsi(hclose, 14)
        smarsi1h = self_sma(rsi1h, 7)
        h1_diag = {
            "ema8": float(ema8[-1]), "ema13": float(ema13[-1]),
            "rsi": float(rsi1h[-1]), "smarsi": float(smarsi1h[-1]),
            "bias": "BULLISH" if ema8[-1] > ema13[-1] else "BEARISH" if ema8[-1] < ema13[-1] else "FLAT",
        }
        # Use the last fully closed 5m candle as the common signal reference
        # price. Live ticker px remains reserved for position monitoring/UI.
        signal_price = float(c5[-1].close)
        atr15_base = float(atr15[-1])
        atr15_history = np.asarray(atr15[-15:], dtype=float)
        atr15_median = float(np.nanmedian(atr15_history)) if np.any(np.isfinite(atr15_history)) else atr15_base
        h1_atr = float(np.mean([max(0.0, _f(c.high) - _f(c.low)) for c in c1h[-14:]]))
        ema_gap_atr = abs(float(ema8[-1] - ema13[-1])) / max(h1_atr, 1e-12)
        expansion_ratio = atr15_base / max(atr15_median, 1e-12)
        compression_ratio = (
            (max(_ohlc(c15)[1][-12:]) - min(_ohlc(c15)[2][-12:])) / max(atr15_base, 1e-12)
        )
        if ema_gap_atr >= 0.65:
            regime = "TREND"
        elif expansion_ratio >= 1.25:
            regime = "EXPANSION"
        elif compression_ratio <= 3.5:
            regime = "RANGE"
        else:
            regime = "NEUTRAL"
        ctx = {
            "c15": c15, "c5": c5, "h1": c1h, "price": signal_price,
            "atr15": atr15_base, "atr5": float(atr5[-1]),
            "structure15": structure, "market_regime": regime,
        }
        candidates, module_errors, module_status, module_diagnostics = [], {}, {}, {}
        for module in self.modules:
            module.last_diagnostic = "NO_SETUP_OR_MODULE_FILTER"
            try:
                candidate = module.evaluate(ctx)
                module_diagnostics[module.name] = module.last_diagnostic
                if candidate:
                    candidates.append(candidate)
                    module_status[module.name] = (
                        f"{candidate['direction'].upper()}:{candidate['confidence']:.2f}:"
                        f"{candidate['setup']}"
                    )
                else:
                    module_status[module.name] = "NO_SETUP"
            except Exception as exc:
                module_errors[module.name] = str(exc)[:160]
                module_status[module.name] = f"ERROR:{str(exc)[:100]}"
                module_diagnostics[module.name] = f"EXCEPTION:{str(exc)[:160]}"
        selected, arb = self.arbiter.choose(candidates, regime=regime)
        close5 = _ohlc(c5)[3]
        e9, e20 = self_ema(close5, 9)[-1], self_ema(close5, 20)[-1]
        moves = (close5[-1]-e9, e9-e20, close5[-1]-close5[-4])
        momentum = "long" if sum(m > 0 for m in moves) >= 2 else "short" if sum(m < 0 for m in moves) >= 2 else "neutral"
        analysis = {
            "ready": True,
            "bar5_close_ms": _bar_start_ms(c5[-1]) + 300_000,
            "bar15_close_ms": _bar_start_ms(c15[-1]) + 900_000,
            "bar1h_close_ms": _bar_start_ms(c1h[-1]) + 3_600_000,
            "closed_price": signal_price,
            "structure_direction": structure["direction"],
            "momentum_direction": momentum,
            "direction": selected["direction"] if selected else "neutral",
            "selected_setup": selected["setup"] if selected else None,
            "selected_score": round(selected["arbiter_confidence"], 3) if selected else None,
            "score_threshold": self.arbiter.min_confidence,
            "arbiter_model": "REGIME_WEIGHTED_SUPPORT_V1_1",
            "market_regime": regime,
            "regime_metrics": {
                "ema_gap_atr": round(ema_gap_atr, 3),
                "atr15_expansion_ratio": round(expansion_ratio, 3),
                "range_compression_atr": round(compression_ratio, 3),
            },
            "trend": h1_diag["bias"], "structure": structure["label"],
            "location": selected["module"] if selected else "NO_SETUP",
            "htf_1h": h1_diag,
            "module_status": module_status,
            "module_diagnostics": module_diagnostics,
            "module_candidates": [
                {"module": c["module"], "direction": c["direction"],
                 "confidence": round(c["confidence"], 3), "setup": c["setup"],
                 "trigger": c["trigger"], "rr": c["rr"]}
                for c in candidates
            ],
            "arbiter": arb, "arbiter_reason": arb.get("reason", "SELECTED" if selected else "NO_SIGNAL"),
            "module_errors": module_errors,
            "candles": {"1h": len(c1h), "15m": len(c15), "5m": len(c5)},
            "atr": {"15m": float(atr15[-1]), "5m": float(atr5[-1])},
        }
        self._latest_analysis = analysis
        # Refresh closed-bar diagnostics while open; never emit a new entry.
        if self._open_position is not None:
            return self._ms_hold(px, f"managing open {self._open_position} position", analysis)
        if not selected:
            return self._ms_hold(px, arb["reason"], analysis)

        direction = selected["direction"]
        entry, stop, risk = selected["entry"], selected["stop_loss"], selected["risk"]
        rr = float(selected["rr"])
        target = entry + rr * risk if direction == "long" else entry - rr * risk
        tp1 = entry + self.TP1_R * risk if direction == "long" else entry - self.TP1_R * risk
        self._open_position = direction
        self._pending_entry = True
        self._entry_price, self._entry_sl, self._entry_tp = entry, stop, target
        self._initial_risk, self._tp1_done = risk, False
        setup5 = {
            "market_ready": True, "trigger": selected["trigger"],
            "trigger_candidate": selected["trigger"], "blocks": [],
            "sl_atr": round(risk / max(float(atr5[-1]), 1e-12), 2),
            "reason": selected["trigger"],
        }
        meta = {
            "strategy": "SENTINEL_V9",  # stable position/recovery key
            "engine": "INDEPENDENT_MULTI_STRATEGY",
            "version": self.VERSION,
            "architecture": "INDEPENDENT_TREND_RANGE_BREAKOUT_SMC__ARBITER",
            "entry_tf": "5m_closed", "mtf_used": "1h_15m_5m_closed",
            "analysis_15m": analysis, "setup_5m": setup5,
            "setup_family": selected["setup"], "setup_score": selected["arbiter_confidence"],
            "selected_strategy": selected["module"], "strategy_confidence": selected["arbiter_confidence"],
            "selected_module_confidence": selected["confidence"],
            "market_regime": regime,
            "strategy_candidates": analysis["module_candidates"],
            "arbiter": arb, "entry_trigger": selected["trigger"],
            "stop_loss": round(stop, 8), "take_profit": round(target, 8),
            "tp1_price": round(tp1, 8), "rr_ratio": rr,
            "tp2_r_dynamic": rr, "tp2_source": f"{selected['module']}_MODULE",
            "tp1_r": self.TP1_R, "tp1_close_pct": self.TP1_CLOSE_PCT,
            "tp1_lock_r": self.TP1_LOCK_R, "module_evidence": selected["evidence"],
        }
        confidence = float(selected["arbiter_confidence"])
        sig_type = SignalType.BUY if direction == "long" else SignalType.SELL
        reason = (
            f"{direction.upper()} {selected['module']}/{selected['setup']} "
            f"via Arbiter {confidence:.2f} | {selected['trigger']} | "
            f"confluence={','.join(selected['confluence']) or selected['module']} "
            f"SL={risk / max(entry, 1e-12) * 100:.2f}% TP={rr:.2f}R"
        )
        return Signal(sig_type, self.symbol, entry, 0.0, reason, confidence, meta)

