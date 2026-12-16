"""SMC + ICT top-down signal planner for EMA Hybrid.

All decisions use closed candles. The planner returns a LIMIT plan; callers must
place a limit order at entry and must never convert this plan to a market order.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class SMCPlan:
    side: str
    entry: float
    stop: float
    target: float
    atr: float
    bias: str
    poi: str
    trigger: str
    reason: str


class SMCICTPlanner:
    """Daily/4H structure -> 1H/15M POI -> 5M/1M sweep and MSS -> OTE limit."""

    def __init__(self, swing: int = 3, atr_len: int = 14,
                 ote_low: float = 0.62, ote_high: float = 0.79,
                 sl_buffer_atr: float = 0.20, max_poi_age: int = 80):
        self.swing = max(2, int(swing))
        self.atr_len = max(5, int(atr_len))
        self.ote_low = float(ote_low)
        self.ote_high = float(ote_high)
        self.sl_buffer_atr = float(sl_buffer_atr)
        self.max_poi_age = max(10, int(max_poi_age))

    @staticmethod
    def _valid(df: Optional[pd.DataFrame], minimum: int = 30) -> bool:
        return (df is not None and len(df) >= minimum
                and {"open", "high", "low", "close"}.issubset(df.columns))

    def _pivots(self, df: pd.DataFrame):
        highs, lows = [], []
        n = self.swing
        for i in range(n, len(df) - n):
            hi = float(df.high.iloc[i])
            lo = float(df.low.iloc[i])
            wh = df.high.iloc[i-n:i+n+1].astype(float)
            wl = df.low.iloc[i-n:i+n+1].astype(float)
            if hi >= float(wh.max()) and int((wh == hi).sum()) == 1:
                highs.append((i, hi))
            if lo <= float(wl.min()) and int((wl == lo).sum()) == 1:
                lows.append((i, lo))
        return highs, lows

    def _structure(self, df: pd.DataFrame):
        highs, lows = self._pivots(df)
        if len(highs) < 2 or len(lows) < 2:
            return None
        h0, h1 = highs[-2][1], highs[-1][1]
        l0, l1 = lows[-2][1], lows[-1][1]
        close = float(df.close.iloc[-1])
        bullish = h1 > h0 and l1 > l0 and close > h0
        bearish = h1 < h0 and l1 < l0 and close < l0
        if bullish:
            return {"side": "long", "high": h1, "low": l1,
                    "bos": h0, "range_high": max(h0, h1), "range_low": min(l0, l1)}
        if bearish:
            return {"side": "short", "high": h1, "low": l1,
                    "bos": l0, "range_high": max(h0, h1), "range_low": min(l0, l1)}
        return None

    @staticmethod
    def _atr(df: pd.DataFrame, n: int) -> float:
        h, l, c = df.high.astype(float), df.low.astype(float), df.close.astype(float)
        pc = c.shift(1)
        tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
        v = tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean().iloc[-1]
        return float(v) if pd.notna(v) else 0.0

    def _poi(self, df1h: pd.DataFrame, df15: pd.DataFrame, side: str):
        """Find recent opposing candle OB and a same-direction 3-candle FVG."""
        candidates = []
        for name, df in (("1H", df1h), ("15M", df15)):
            start = max(2, len(df) - self.max_poi_age)
            for i in range(start, len(df) - 1):
                o, c = float(df.open.iloc[i]), float(df.close.iloc[i])
                nxt = df.iloc[i+1]
                bullish_impulse = float(nxt.close) > float(nxt.open) and float(nxt.close) > float(df.high.iloc[i-1])
                bearish_impulse = float(nxt.close) < float(nxt.open) and float(nxt.close) < float(df.low.iloc[i-1])
                if side == "long" and c < o and bullish_impulse:
                    lo, hi = min(o, c), max(o, c)
                    candidates.append((i, name, "OB", lo, hi))
                elif side == "short" and c > o and bearish_impulse:
                    lo, hi = min(o, c), max(o, c)
                    candidates.append((i, name, "OB", lo, hi))
            for i in range(max(2, len(df)-self.max_poi_age), len(df)):
                if side == "long":
                    lo, hi = float(df.high.iloc[i-2]), float(df.low.iloc[i])
                    if hi > lo:
                        candidates.append((i, name, "FVG", lo, hi))
                else:
                    lo, hi = float(df.high.iloc[i]), float(df.low.iloc[i-2])
                    if hi > lo:
                        candidates.append((i, name, "FVG", lo, hi))
        if not candidates:
            return None
        # Prefer an overlapping OB/FVG confluence; otherwise latest POI.
        obs = [x for x in candidates if x[2] == "OB"]
        fvgs = [x for x in candidates if x[2] == "FVG"]
        overlaps = []
        for ob in obs:
            for fvg in fvgs:
                lo, hi = max(ob[3], fvg[3]), min(ob[4], fvg[4])
                if lo < hi:
                    overlaps.append((max(ob[0], fvg[0]), ob[1]+"/"+fvg[1],
                                     "OB+FVG", lo, hi))
        return max(overlaps or candidates, key=lambda x: x[0])

    def _sweep_and_mss(self, df5: pd.DataFrame, df1m: pd.DataFrame, side: str,
                       previous_day: pd.DataFrame):
        """Require a closed-candle liquidity sweep followed by MSS in bias direction."""
        fast = df1m if self._valid(df1m, 20) else df5
        if len(fast) < 2*self.swing + 8:
            return None
        highs, lows = self._pivots(fast.iloc[:-1])
        if not highs or not lows:
            return None
        last = fast.iloc[-1]
        prev_high = max(x[1] for x in highs[-8:])
        prev_low = min(x[1] for x in lows[-8:])
        pdh = float(previous_day.high.iloc[-1]) if self._valid(previous_day, 2) else prev_high
        pdl = float(previous_day.low.iloc[-1]) if self._valid(previous_day, 2) else prev_low
        if side == "long":
            sweep_level = min(prev_low, pdl)
            swept = float(last.low) < sweep_level and float(last.close) > sweep_level
            mss = float(last.close) > max(x[1] for x in highs[-3:])
            extreme = min(float(last.low), sweep_level)
            return (extreme, "SELLSIDE_SWEEP+MSS") if swept and mss else None
        sweep_level = max(prev_high, pdh)
        swept = float(last.high) > sweep_level and float(last.close) < sweep_level
        mss = float(last.close) < min(x[1] for x in lows[-3:])
        extreme = max(float(last.high), sweep_level)
        return (extreme, "BUYSIDE_SWEEP+MSS") if swept and mss else None

    def build(self, daily: pd.DataFrame, h4: pd.DataFrame, h1: pd.DataFrame,
              m15: pd.DataFrame, m5: pd.DataFrame, m1: pd.DataFrame):
        if not all(self._valid(x, 35) for x in (daily, h4, h1, m15, m5)):
            return None
        d_bias, h_bias = self._structure(daily), self._structure(h4)
        if not d_bias or not h_bias or d_bias["side"] != h_bias["side"]:
            return None
        side = d_bias["side"]
        # Use the 4H dealing range midpoint; buy discount, sell premium only.
        lo, hi = h_bias["range_low"], h_bias["range_high"]
        if hi <= lo:
            return None
        midpoint = (hi + lo) / 2.0
        current = float(m5.close.iloc[-1])
        if (side == "long" and current >= midpoint) or (side == "short" and current <= midpoint):
            return None
        poi = self._poi(h1, m15, side)
        if poi is None:
            return None
        _, tf_name, poi_name, poi_low, poi_high = poi
        # POI must be near/containing current price; do not chase a distant zone.
        atr = self._atr(m5, self.atr_len)
        if atr <= 0 or min(abs(current-poi_low), abs(current-poi_high)) > 2.5*atr:
            return None
        if current < poi_low or current > poi_high:
            return None
        trigger = self._sweep_and_mss(m5, m1, side, daily.iloc[:-1])
        if trigger is None:
            return None
        sweep_extreme, trigger_name = trigger
        # The MSS impulse is measured from the sweep extreme to the latest close.
        impulse_end = float((m1 if self._valid(m1, 20) else m5).close.iloc[-1])
        impulse = abs(impulse_end - sweep_extreme)
        if impulse <= 0:
            return None
        # OTE retracement 62-79%; choose the midpoint of the valid band.
        retrace = (self.ote_low + self.ote_high) / 2.0
        entry = impulse_end - impulse*retrace if side == "long" else impulse_end + impulse*retrace
        entry = min(max(entry, poi_low), poi_high)
        # Require the OTE limit to remain inside the identified POI.
        if not (poi_low <= entry <= poi_high):
            return None
        sl = sweep_extreme - self.sl_buffer_atr*atr if side == "long" else sweep_extreme + self.sl_buffer_atr*atr
        risk = abs(entry-sl)
        if risk <= 0 or risk/entry < 0.001 or risk/entry > 0.02:
            return None
        target = entry + 1.68*risk if side == "long" else entry - 1.68*risk
        return SMCPlan(
            side=side, entry=float(entry), stop=float(sl), target=float(target), atr=float(atr),
            bias=f"Daily+4H {side.upper()} BOS; 4H {'DISCOUNT' if side == 'long' else 'PREMIUM'}",
            poi=f"{tf_name} {poi_name} [{poi_low:.8g}-{poi_high:.8g}]",
            trigger=trigger_name,
            reason=(f"SMC_ICT|LIMIT|{side.upper()}|{tf_name}_{poi_name}|OTE_62_79|"
                    f"{trigger_name}|Daily+4H BOS|Premium/Discount"),
        )
