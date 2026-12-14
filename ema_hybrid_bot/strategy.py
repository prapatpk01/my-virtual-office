"""EMA Hybrid — BeSight Strategy Engine.

15M bias:
- LONG: close > SMA14, RSI14 >= 52, SMA14 slope > 0
- SHORT: close < SMA14, RSI14 <= 48, SMA14 slope < 0

5M setup A:
- fresh EMA8/13 cross
- candle confirms cross direction
- EMA spread is expanding
- ADX >= 15, CHOP <= 60

5M setup B1 RECLAIM:
- EMA8/13 trend intact
- EMA13 slope agrees with direction
- recent candle overlaps the true EMA13 +/- 0.20 ATR pullback zone
- fresh EMA13 reclaim
- ADX >= 15, CHOP <= 60

5M setup B2 MICRO BOS:
- same pullback/trend requirements as B1
- close must clear the prior micro structure by >= 0.10 ATR
- EMA spread must be expanding
- ADX >= 18 and rising
- CHOP <= 55

Risk:
- SL = recent 5M structure +/- 0.25 ATR
- reject if initial SL distance < 0.35% or > 1.00%
- TP1 = +1R; runtime trims 60% and moves remaining SL to BE+0.15R
- TP2 = nearest 5M liquidity/swing target >= 1.3R; fallback 2R
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import strategy_v12 as base

Side = base.Side
EntrySignal = base.EntrySignal
Trend = base.Trend
SetupType = base.SetupType


@dataclass(frozen=True)
class BiasView:
    side: Optional[Side]
    rsi: float
    sma14: float
    close: float
    slope: float
    reason: str


@dataclass(frozen=True)
class TriggerView:
    side: Optional[Side]
    ready: bool
    adx: float
    chop: float
    setup: str
    trigger: str
    reason: str


class EMAHybridProStrategy(base.PrecisionTrendStructureV12):
    """1H EMA200 direction + 15M context + 5M BeSight A/B/C entry routes."""

    SL_BUFFER_ATR = float(os.getenv("EMA_ADV_SL_BUFFER_ATR", "0.25"))
    SL_MIN_PCT = float(os.getenv("EMA_5M_SL_MIN_PCT", "0.0035"))
    SL_MAX_PCT = float(os.getenv("EMA_5M_SL_MAX_PCT", "0.0100"))
    TP2_MIN_RR = float(os.getenv("EMA_ADV_TP2_MIN_RR", "1.60"))
    TP2_FALLBACK_R = float(os.getenv("EMA_ADV_TP2_FALLBACK_R", "2.0"))

    EMA_FAST = int(os.getenv("EMA_5M_FAST", "8"))
    EMA_SLOW = int(os.getenv("EMA_5M_SLOW", "13"))

    RSI_LEN = int(os.getenv("EMA_15M_RSI_LEN", "14"))
    SMA_LEN = int(os.getenv("EMA_15M_SMA_LEN", "14"))
    BIAS_RSI_MID = float(os.getenv("EMA_15M_RSI_MID", "50"))
    BIAS_RSI_LONG_MIN = float(os.getenv("EMA_15M_RSI_LONG_MIN", "52"))
    BIAS_RSI_SHORT_MAX = float(os.getenv("EMA_15M_RSI_SHORT_MAX", "48"))

    PULLBACK_LOOKBACK = max(3, int(os.getenv("EMA_5M_PULLBACK_LOOKBACK", "6")))
    PULLBACK_TOUCH_ATR = float(os.getenv("EMA_5M_PULLBACK_TOUCH_ATR", "0.20"))
    BOS_LOOKBACK = max(2, int(os.getenv("EMA_5M_BOS_LOOKBACK", "3")))

    ADX_MIN = float(os.getenv("EMA_5M_ADX_MIN", "15"))
    CHOP_MAX = float(os.getenv("EMA_5M_CHOP_MAX", "60"))
    SETUP_A_RSI_LONG_MIN = float(os.getenv("EMA_A_RSI_LONG_MIN", "45"))
    SETUP_A_RSI_SHORT_MAX = float(os.getenv("EMA_A_RSI_SHORT_MAX", "55"))
    SETUP_A_RSI_LEN = int(os.getenv("EMA_A_RSI_LEN", "14"))
    SETUP_A_RSI_SMA_LEN = int(os.getenv("EMA_A_RSI_SMA_LEN", "14"))
    MICRO_BOS_ADX_MIN = float(os.getenv("EMA_5M_MICRO_BOS_ADX_MIN", "18"))
    MICRO_BOS_CHOP_MAX = float(os.getenv("EMA_5M_MICRO_BOS_CHOP_MAX", "55"))
    MICRO_BOS_BREAK_ATR = float(os.getenv("EMA_5M_MICRO_BOS_BREAK_ATR", "0.10"))

    SWING_LOOKBACK = max(20, int(os.getenv("EMA_5M_SWING_LOOKBACK", "48")))
    STRUCTURE_LOOKBACK = max(6, int(os.getenv("EMA_5M_STRUCTURE_LOOKBACK", "12")))

    def __init__(self, config=None) -> None:
        super().__init__(config)
        self.stage_locks_enabled = False
        self.correlation_guard: Optional[Callable[[str, Side], bool]] = None
        tz = os.getenv("LIVE_SCHEDULE_TIMEZONE", "Asia/Seoul").strip() or "Asia/Seoul"
        self._live_tz = ZoneInfo(tz)

    def _entry_schedule_open(self) -> bool:
        # Session gating is handled by EMA Hybrid runtime for commodities only.
        # Keep the strategy available 24/7 so crypto is never weekend-blocked.
        return True

    @staticmethod
    def _ema(series: pd.Series, n: int) -> pd.Series:
        return series.astype(float).ewm(span=n, adjust=False).mean()

    @staticmethod
    def _rsi(series: pd.Series, n: int) -> pd.Series:
        s = series.astype(float)
        delta = s.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
        avg_loss = loss.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
        rs = avg_gain / avg_loss.replace(0.0, 1e-12)
        return 100.0 - (100.0 / (1.0 + rs))

    def _prep5(self, frame: pd.DataFrame) -> pd.DataFrame:
        d = frame.copy()
        c = d["close"].astype(float)
        d["ema_fast"] = self._ema(c, self.EMA_FAST)
        d["ema_slow"] = self._ema(c, self.EMA_SLOW)
        d["rsi14"] = self._rsi(c, self.SETUP_A_RSI_LEN)
        d["rsi_sma14"] = d["rsi14"].rolling(self.SETUP_A_RSI_SMA_LEN, min_periods=self.SETUP_A_RSI_SMA_LEN).mean()
        d["atr"] = self._atr(d, self.cfg.atr_len)
        return d

    def _prep15(self, frame: pd.DataFrame) -> pd.DataFrame:
        d = frame.copy()
        c = d["close"].astype(float)
        d["sma14"] = c.rolling(self.SMA_LEN, min_periods=self.SMA_LEN).mean()
        d["rsi14"] = self._rsi(c, self.RSI_LEN)
        return d

    def _quality_values_5m(self, d: pd.DataFrame) -> tuple[float, float]:
        try:
            q = self.quality_state_1h(d)
            return float(q.adx), float(q.chop)
        except Exception:
            return 0.0, 100.0

    def _bias1h(self, df1h: pd.DataFrame) -> BiasView:
        """1H EMA200 sets direction; EMA8/13 and RSI are momentum context, not extra hard gates."""
        if len(df1h) < 220:
            return BiasView(None, 0.0, 0.0, 0.0, 0.0, "1H WARMUP: need 220+ bars")
        d = df1h.copy()
        close = d["close"].astype(float)
        d["ema200"] = self._ema(close, 200)
        d["ema8"] = self._ema(close, 8)
        d["ema13"] = self._ema(close, 13)
        d["rsi14"] = self._rsi(close, 14)
        r = d.iloc[-1]
        px, ema200 = float(r.close), float(r.ema200)
        rsi = float(r.rsi14) if pd.notna(r.rsi14) else 50.0
        momentum = "EMA8>EMA13" if float(r.ema8) > float(r.ema13) else "EMA8<EMA13"
        if px > ema200:
            side = Side.LONG
            note = "MOMENTUM+" if momentum == "EMA8>EMA13" and rsi >= 50 else "MOMENTUM MIXED"
            return BiasView(side, rsi, ema200, px, float(r.ema8-r.ema13), f"1H BULL: Close>EMA200 | {momentum} RSI={rsi:.1f} {note}")
        if px < ema200:
            side = Side.SHORT
            note = "MOMENTUM+" if momentum == "EMA8<EMA13" and rsi <= 50 else "MOMENTUM MIXED"
            return BiasView(side, rsi, ema200, px, float(r.ema8-r.ema13), f"1H BEAR: Close<EMA200 | {momentum} RSI={rsi:.1f} {note}")
        return BiasView(None, rsi, ema200, px, 0.0, "1H NEUTRAL: price at EMA200")

    def _trigger5(self, df5: pd.DataFrame, bias_side: Optional[Side]) -> TriggerView:
        """Three independent 5M entry routes (OR): EMA cross, EMA13 reclaim, Micro BOS retest."""
        if len(df5) < 80 or bias_side is None:
            return TriggerView(None, False, 0.0, 100.0, "NONE", "NONE", "5M WAIT: no 1H direction or insufficient bars")
        d = self._prep5(df5)
        r, p = d.iloc[-1], d.iloc[-2]
        adx, chop = self._quality_values_5m(d)
        fast, slow = float(r.ema_fast), float(r.ema_slow)
        fast_p, slow_p = float(p.ema_fast), float(p.ema_slow)
        atr = max(float(r.atr), 1e-12)
        bull = float(r.close) > float(r.open)
        bear = float(r.close) < float(r.open)
        spread_up = fast > slow and (fast-slow) > (fast_p-slow_p)
        spread_dn = fast < slow and (slow-fast) > (slow_p-fast_p)

        cross_up = fast_p <= slow_p and fast > slow and bull and spread_up
        cross_dn = fast_p >= slow_p and fast < slow and bear and spread_dn

        # EMA13 reclaim after a recent pullback/touch; no additional ADX/CHOP hard gate.
        look = d.iloc[-7:-1]
        touched_long = bool(((look.low <= look.ema_slow + 0.25*look.atr) & (look.high >= look.ema_slow - 0.25*look.atr)).any())
        touched_short = bool(((look.high >= look.ema_slow - 0.25*look.atr) & (look.low <= look.ema_slow + 0.25*look.atr)).any())
        reclaim_long = fast > slow and float(p.close) <= slow_p and float(r.close) > slow and bull and touched_long
        reclaim_short = fast < slow and float(p.close) >= slow_p and float(r.close) < slow and bear and touched_short

        # Micro BOS + retest: break recent 3-bar structure, then current/previous bar retests
        # the broken level and closes back in the trend direction.
        prior = d.iloc[-5:-2]
        prior_high, prior_low = float(prior.high.max()), float(prior.low.min())
        recent_break_long = float(d.close.iloc[-2]) > prior_high
        recent_break_short = float(d.close.iloc[-2]) < prior_low
        retest_long = recent_break_long and float(r.low) <= prior_high + 0.15*atr and float(r.close) > prior_high and bull
        retest_short = recent_break_short and float(r.high) >= prior_low - 0.15*atr and float(r.close) < prior_low and bear

        if bias_side == Side.LONG:
            if cross_up:
                return TriggerView(Side.LONG, True, adx, chop, "A_EMA_CROSS", "BESIGHT_A_CROSS_LONG", "5M READY LONG: A EMA8/13 cross")
            if reclaim_long:
                return TriggerView(Side.LONG, True, adx, chop, "B_EMA13_RECLAIM", "BESIGHT_B_RECLAIM_LONG", "5M READY LONG: B EMA13 reclaim after pullback")
            if retest_long and spread_up:
                return TriggerView(Side.LONG, True, adx, chop, "C_MICRO_BOS_RETEST", "BESIGHT_C_BOS_RETEST_LONG", "5M READY LONG: C Micro BOS + retest")
            return TriggerView(None, False, adx, chop, "NONE", "NONE", f"5M WAIT LONG: no A/B/C trigger | ADX={adx:.1f} CHOP={chop:.1f}")

        if cross_dn:
            return TriggerView(Side.SHORT, True, adx, chop, "A_EMA_CROSS", "BESIGHT_A_CROSS_SHORT", "5M READY SHORT: A EMA8/13 cross")
        if reclaim_short:
            return TriggerView(Side.SHORT, True, adx, chop, "B_EMA13_RECLAIM", "BESIGHT_B_RECLAIM_SHORT", "5M READY SHORT: B EMA13 reclaim after pullback")
        if retest_short and spread_dn:
            return TriggerView(Side.SHORT, True, adx, chop, "C_MICRO_BOS_RETEST", "BESIGHT_C_BOS_RETEST_SHORT", "5M READY SHORT: C Micro BOS + retest")
        return TriggerView(None, False, adx, chop, "NONE", "NONE", f"5M WAIT SHORT: no A/B/C trigger | ADX={adx:.1f} CHOP={chop:.1f}")

    def _structure_stop(self, d: pd.DataFrame, side: Side, entry: float) -> tuple[float, float]:
        atr = max(float(d.atr.iloc[-1]), 1e-12)
        recent = d.iloc[-self.STRUCTURE_LOOKBACK:]
        if side == Side.LONG:
            structure = float(recent.low.min())
            sl = structure - self.SL_BUFFER_ATR * atr
            risk = entry - sl
        else:
            structure = float(recent.high.max())
            sl = structure + self.SL_BUFFER_ATR * atr
            risk = sl - entry
        return sl, risk

    def _pivot_levels(self, d: pd.DataFrame):
        span = 2
        start = max(span, len(d) - self.SWING_LOOKBACK)
        highs, lows = [], []
        for i in range(start, len(d) - span):
            w = d.iloc[i-span:i+span+1]
            if float(d.high.iloc[i]) >= float(w.high.max()):
                highs.append(float(d.high.iloc[i]))
            if float(d.low.iloc[i]) <= float(w.low.min()):
                lows.append(float(d.low.iloc[i]))
        return highs, lows

    def _tp2(self, d: pd.DataFrame, side: Side, entry: float, risk: float) -> tuple[float, float, str]:
        highs, lows = self._pivot_levels(d)
        if side == Side.LONG:
            for target in sorted(set(x for x in highs if x > entry)):
                rr = (target - entry) / risk
                if rr >= self.TP2_MIN_RR:
                    return target, rr, "5M_SWING_HIGH"
            return entry + self.TP2_FALLBACK_R * risk, self.TP2_FALLBACK_R, "FALLBACK_R"

        for target in sorted(set((x for x in lows if x < entry)), reverse=True):
            rr = (entry - target) / risk
            if rr >= self.TP2_MIN_RR:
                return target, rr, "5M_SWING_LOW"
        return entry - self.TP2_FALLBACK_R * risk, self.TP2_FALLBACK_R, "FALLBACK_R"

    def _sl_gate(self, entry: float, risk: float) -> tuple[bool, float]:
        risk_pct = risk / max(abs(entry), 1e-12)
        return self.SL_MIN_PCT <= risk_pct <= self.SL_MAX_PCT, risk_pct

    def generate_entry(self, df4h, df1h, df15, df5, has_open_position=False):
        if has_open_position or not self._entry_schedule_open():
            return None
        bias = self._bias1h(df1h)
        trigger = self._trigger5(df5, bias.side)
        if not trigger.ready or trigger.side is None:
            return None

        # 15M is contextual setup confirmation, not a second hard direction gate.
        d15 = df15.copy()
        d15["ema20"] = self._ema(d15.close.astype(float), 20)
        c15 = float(d15.close.iloc[-1])
        e15 = float(d15.ema20.iloc[-1])
        recent15 = d15.iloc[-6:]
        hhhl = float(recent15.high.iloc[-1]) > float(recent15.high.iloc[0]) and float(recent15.low.iloc[-1]) > float(recent15.low.iloc[0])
        lhll = float(recent15.high.iloc[-1]) < float(recent15.high.iloc[0]) and float(recent15.low.iloc[-1]) < float(recent15.low.iloc[0])
        structure15 = "BULL" if c15 > e15 and hhhl else "BEAR" if c15 < e15 and lhll else "MIXED"

        symbol = str(getattr(df15, "attrs", {}).get("symbol") or getattr(df5, "attrs", {}).get("symbol") or "")
        if symbol and callable(self.correlation_guard) and self.correlation_guard(symbol, trigger.side):
            return None

        d5 = self._prep5(df5)
        entry = float(d5.close.iloc[-1])
        sl, risk = self._structure_stop(d5, trigger.side, entry)
        if risk <= 0:
            return None
        sl_ok, risk_pct = self._sl_gate(entry, risk)
        if not sl_ok:
            return None
        tp2, rr, target_type = self._tp2(d5, trigger.side, entry, risk)
        atr = max(float(d5.atr.iloc[-1]), 1e-12)
        trend = Trend.BULL if trigger.side == Side.LONG else Trend.BEAR
        room_pct = abs(tp2-entry) / max(entry, 1e-12)
        structure_px = sl + self.SL_BUFFER_ATR*atr if trigger.side == Side.LONG else sl-self.SL_BUFFER_ATR*atr
        reason = (
            f"EMA Hybrid BeSight Engine | {bias.reason} | 15M Structure={structure15} "
            f"(context only) | {trigger.setup} {trigger.trigger} | "
            f"ADX5M={trigger.adx:.1f} CHOP5M={trigger.chop:.1f} | "
            f"SL={risk_pct*100:.2f}% | TP1=1.20R trim60% + SL BE+0.15R | TP2={target_type} {rr:.2f}R"
        )
        return EntrySignal(
            trigger.side, entry, sl, tp2, trend, bias.rsi, trigger.adx, trigger.chop,
            SetupType.PULLBACK, trigger.trigger, room_pct, atr, structure_px, reason,
        )

    def entry_status(self, df4h, df1h, df15, df5):
        bias = self._bias1h(df1h)
        trigger = self._trigger5(df5, bias.side)
        paper = bool(getattr(self.cfg, "paper", False))
        open_ = self._entry_schedule_open()
        sched = "24/7 PAPER(OPEN)" if paper else f"24/5 LIVE({'OPEN' if open_ else 'WEEKEND_CLOSED'})"
        direction = bias.side.value if bias.side is not None else "NEUTRAL"
        structure = "MIXED"
        if len(df15) >= 25:
            d15 = df15.copy()
            d15["ema20"] = self._ema(d15.close.astype(float), 20)
            r = d15.iloc[-1]
            structure = "BULL" if float(r.close)>float(r.ema20) else "BEAR" if float(r.close)<float(r.ema20) else "MIXED"
        sl_note = ""
        if trigger.ready and trigger.side is not None and len(df5) >= 80:
            d5 = self._prep5(df5)
            entry = float(d5.close.iloc[-1])
            _, risk = self._structure_stop(d5, trigger.side, entry)
            sl_ok, risk_pct = self._sl_gate(entry, risk)
            sl_note = f" | SL={'PASS' if sl_ok else 'BLOCK'} {risk_pct*100:.2f}%"
        return (
            f"BE SIGHT STRATEGY | 1H Bias={direction} EMA200={bias.sma14:.6g} "
            f"RSI={bias.rsi:.1f} Momentum={bias.reason} | 15M Structure={structure} "
            f"(context) | {trigger.reason} | "
            f"A=EMA8/13 Cross OR B=EMA13 Reclaim OR C=MicroBOS+Retest | "
            f"SL {self.SL_MIN_PCT*100:.2f}-{self.SL_MAX_PCT*100:.2f}% "
            f"TP1=1.20R trim60% BE+0.15R TP2=Liquidity/Swing or 2R | Schedule={sched}{sl_note}"
        )
