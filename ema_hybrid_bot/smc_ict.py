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
    """Daily/4H structure -> fresh 1H/15M POI -> 5M sweep/MSS displacement -> OTE limit."""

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

    def _structure_bias(self, df: pd.DataFrame):
        """Use confirmed HH/HL or LH/LL; invalidate a bias after its protected swing breaks."""
        highs, lows = self._pivots(df)
        if len(highs) < 2 or len(lows) < 2:
            return None
        h0, h1 = float(highs[-2][1]), float(highs[-1][1])
        l0, l1 = float(lows[-2][1]), float(lows[-1][1])
        close = float(df.close.iloc[-1])
        if h1 > h0 and l1 > l0 and close > l1:
            return "long"
        if h1 < h0 and l1 < l0 and close < h1:
            return "short"
        return None

    def _poi(self, df1h: pd.DataFrame, df15: pd.DataFrame, side: str,
             current: float, atr: float):
        """Choose a nearby, unmitigated OB/FVG; ignore zones already revisited after formation."""
        candidates = []
        for name, df in (("1H", df1h), ("15M", df15)):
            start = max(2, len(df) - self.max_poi_age)
            for i in range(start, len(df) - 1):
                o, c = float(df.open.iloc[i]), float(df.close.iloc[i])
                nxt = df.iloc[i + 1]
                bullish_impulse = (float(nxt.close) > float(nxt.open)
                                   and float(nxt.close) > float(df.high.iloc[i - 1]))
                bearish_impulse = (float(nxt.close) < float(nxt.open)
                                   and float(nxt.close) < float(df.low.iloc[i - 1]))
                if side == "long" and c < o and bullish_impulse:
                    lo, hi = min(o, c), max(o, c)
                    later = df.iloc[i + 2:]
                    touched = (len(later) > 0 and
                               ((later.low.astype(float) <= hi) &
                                (later.high.astype(float) >= lo)).any())
                    if not touched:
                        candidates.append((i, name, "OB", lo, hi))
                elif side == "short" and c > o and bearish_impulse:
                    lo, hi = min(o, c), max(o, c)
                    later = df.iloc[i + 2:]
                    touched = (len(later) > 0 and
                               ((later.low.astype(float) <= hi) &
                                (later.high.astype(float) >= lo)).any())
                    if not touched:
                        candidates.append((i, name, "OB", lo, hi))

            for i in range(start, len(df)):
                if side == "long":
                    lo, hi = float(df.high.iloc[i - 2]), float(df.low.iloc[i])
                    valid_gap = hi > lo
                else:
                    lo, hi = float(df.high.iloc[i]), float(df.low.iloc[i - 2])
                    valid_gap = hi > lo
                if not valid_gap:
                    continue
                later = df.iloc[i + 1:]
                touched = (len(later) > 0 and
                           ((later.low.astype(float) <= hi) &
                            (later.high.astype(float) >= lo)).any())
                if not touched:
                    candidates.append((i, name, "FVG", lo, hi))

        if not candidates:
            return None
        nearby = []
        for item in candidates:
            lo, hi = item[3], item[4]
            distance = 0.0 if lo <= current <= hi else min(abs(current - lo), abs(current - hi))
            if distance <= 2.0 * atr:
                nearby.append((item, distance))
        if not nearby:
            return None
        # Prefer the nearest fresh zone; freshness breaks equal-distance ties.
        item, _ = min(nearby, key=lambda pair: (pair[1], -pair[0][0]))
        return item

    def _sweep_and_mss(self, df5: pd.DataFrame, df1m: pd.DataFrame, side: str,
                       previous_day: pd.DataFrame):
        """Require a 5M liquidity sweep, then a later confirmed 5M swing break with displacement."""
        if not self._valid(df5, 35):
            return None
        data = df5.copy()  # _frame() already removes the still-forming candle.
        highs, lows = self._pivots(data)
        if not highs or not lows:
            return None

        # Only use confirmed liquidity levels that existed before the sweep candle.
        window = min(24, len(data) - (2 * self.swing + 2))
        start = max(2 * self.swing + 2, len(data) - window)
        sweep_idx = None
        sweep_extreme = None
        sweep_level = None
        for i in range(len(data) - 1, start - 1, -1):
            prior = data.iloc[:i]
            prior_highs, prior_lows = self._pivots(prior)
            if side == "long" and prior_lows:
                levels = [v for _, v in prior_lows[-6:]]
                if self._valid(previous_day, 2):
                    levels.append(float(previous_day.low.iloc[-1]))
                bar = data.iloc[i]
                hit = next((lv for lv in sorted(set(levels), reverse=True)
                            if float(bar.low) < lv and float(bar.close) > lv), None)
                if hit is not None:
                    sweep_idx, sweep_level = i, hit
                    sweep_extreme = float(bar.low)
                    break
            elif side == "short" and prior_highs:
                levels = [v for _, v in prior_highs[-6:]]
                if self._valid(previous_day, 2):
                    levels.append(float(previous_day.high.iloc[-1]))
                bar = data.iloc[i]
                hit = next((lv for lv in sorted(set(levels))
                            if float(bar.high) > lv and float(bar.close) < lv), None)
                if hit is not None:
                    sweep_idx, sweep_level = i, hit
                    sweep_extreme = float(bar.high)
                    break

        if sweep_idx is None or len(data) - sweep_idx > 19:
            return None

        # The MSS pivot must form after the sweep and be confirmed by subsequent closed bars.
        post = data.iloc[sweep_idx + 1:].reset_index(drop=True)
        if len(post) < 2 * self.swing + 3:
            return None
        post_highs, post_lows = self._pivots(post)
        if side == "long":
            if not post_highs:
                return None
            pivot_idx, mss_level = post_highs[-1]
            if pivot_idx >= len(post) - 1:
                return None
            previous_close = float(post.close.iloc[-2])
            current_close = float(post.close.iloc[-1])
            last = post.iloc[-1]
            atr = self._atr(data, self.atr_len)
            body = float(last.close) - float(last.open)
            if not (previous_close <= mss_level < current_close and
                    body > 0 and atr > 0 and body >= 0.20 * atr):
                return None
            return (sweep_extreme, "SELLSIDE_SWEEP_THEN_5M_MSS_DISPLACEMENT")
        if not post_lows:
            return None
        pivot_idx, mss_level = post_lows[-1]
        if pivot_idx >= len(post) - 1:
            return None
        previous_close = float(post.close.iloc[-2])
        current_close = float(post.close.iloc[-1])
        last = post.iloc[-1]
        atr = self._atr(data, self.atr_len)
        body = float(last.open) - float(last.close)
        if not (previous_close >= mss_level > current_close and
                body > 0 and atr > 0 and body >= 0.20 * atr):
            return None
        return (sweep_extreme, "BUYSIDE_SWEEP_THEN_5M_MSS_DISPLACEMENT")

    def build(self, daily: pd.DataFrame, h4: pd.DataFrame, h1: pd.DataFrame,
              m15: pd.DataFrame, m5: pd.DataFrame, m1: pd.DataFrame):
        if not all(self._valid(x, 35) for x in (h4, h1, m15, m5)):
            return None
        # SMC direction comes from 1H swing structure, not MA_CROSS indicators.
        # A confirmed opposite-side liquidity sweep + MSS is allowed to override that bias.
        structure_side = self._structure_bias(h1)
        h_bias = self._structure(h4)
        d_bias = self._structure(daily) if self._valid(daily, 35) else None
        if h_bias:
            lo, hi = h_bias["range_low"], h_bias["range_high"]
            h4_label = f"4H_{h_bias['side'].upper()}_STRUCTURE_CONTEXT"
        else:
            recent = h4.iloc[-30:]
            lo, hi = float(recent.low.min()), float(recent.high.max())
            h4_label = "4H_RANGE_CONTEXT"
        if hi <= lo:
            return None
        midpoint = (hi + lo) / 2.0
        current = float(m5.close.iloc[-1])
        location = "DISCOUNT" if current < midpoint else "PREMIUM" if current > midpoint else "MID"
        atr = self._atr(m5, self.atr_len)
        if atr <= 0:
            return None
        # Input frames are already closed-candle only; keep the latest completed daily bar.
        day_data = daily
        # Prefer a trigger aligned with 1H structure. If it is absent, a fully
        # confirmed opposite-side sweep -> MSS may establish a reversal entry.
        candidate_sides = ([structure_side, "short" if structure_side == "long" else "long"]
                           if structure_side else
                           ([h_bias["side"], "short" if h_bias["side"] == "long" else "long"]
                            if h_bias else ["long", "short"]))
        side, trigger = None, None
        for candidate in candidate_sides:
            found = self._sweep_and_mss(m5, m1, candidate, day_data)
            if found is not None:
                side, trigger = candidate, found
                break
        if side is None or trigger is None:
            return None
        reversal = structure_side is not None and side != structure_side
        poi = self._poi(h1, m15, side, current, atr)
        if poi is None:
            return None
        _, tf_name, poi_name, poi_low, poi_high = poi
        sweep_extreme, trigger_name = trigger
        # Sweep/MSS are confirmed on 5M closed candles; use that same impulse for OTE.
        trigger_df = m5
        impulse_end = float(trigger_df.close.iloc[-1])
        impulse = abs(impulse_end - sweep_extreme)
        if impulse <= 0:
            return None
        retrace = (self.ote_low + self.ote_high) / 2.0
        raw_entry = impulse_end - impulse * retrace if side == "long" else impulse_end + impulse * retrace
        # Entry must be in the POI; reject only if OTE and POI do not overlap.
        entry = min(max(raw_entry, poi_low), poi_high)
        if abs(entry - raw_entry) > 2.5 * atr:
            return None
        sl = sweep_extreme - self.sl_buffer_atr * atr if side == "long" else sweep_extreme + self.sl_buffer_atr * atr
        risk = abs(entry - sl)
        if risk <= 0 or risk / entry < 0.001 or risk / entry > 0.02:
            return None
        target = entry + 1.68 * risk if side == "long" else entry - 1.68 * risk
        daily_label = d_bias["side"].upper() if d_bias else "UNCONFIRMED"
        return SMCPlan(
            side=side, entry=float(entry), stop=float(sl), target=float(target), atr=float(atr),
            bias=f"1H_STRUCTURE={structure_side.upper() if structure_side else 'MIXED'}; "
                 f"{'CONFIRMED_REVERSAL' if reversal else 'STRUCTURE_ALIGNED' if structure_side == side else 'MSS_DIRECTION'}="
                 f"{side.upper()}; {h4_label}; Daily={daily_label}; 4H {location}",
            poi=f"{tf_name} {poi_name} [{poi_low:.8g}-{poi_high:.8g}]",
            trigger=trigger_name,
            reason=(f"SMC_ICT|LIMIT|{side.upper()}|{tf_name}_{poi_name}|OTE_62_79|"
                    f"{trigger_name}|1H_STRUCTURE_BIAS|REVERSAL_OVERRIDE={int(reversal)}|"
                    f"4H_CONTEXT_ONLY|Daily_soft_context|PD_soft_context"),
        )
