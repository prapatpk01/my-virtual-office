"""Adaptive two-engine router: SMC_ICT + MA_CROSS on 15M, shared 1H context."""
from __future__ import annotations
import math
import os
import pandas as pd


class MultiEngineRouter:
    def __init__(self, strategy):
        self.strategy = strategy
        self.last_cross = {}
        self.last_selected = None
        self.last_arbitration = "WAIT"
        self.last_ma_diagnostic = {"state": "WARMUP", "reason": "Not evaluated"}
        self.pending_consensus = {}
        self.last_pending_bar = {}
        from smc_ict import SMCICTPlanner
        self.smc = SMCICTPlanner()

    @staticmethod
    def _ema(s, n):
        return s.astype(float).ewm(span=n, adjust=False).mean()

    @staticmethod
    def _wma(s, n):
        weights = pd.Series(range(1, n + 1), dtype=float)
        return s.astype(float).rolling(n, min_periods=n).apply(
            lambda x: float((x * weights.to_numpy()).sum() / weights.sum()), raw=True
        )

    @classmethod
    def _hma(cls, s, n):
        half, root = max(1, n // 2), max(1, int(round(math.sqrt(n))))
        return cls._wma(2.0 * cls._wma(s, half) - cls._wma(s, n), root)

    @staticmethod
    def _recent_cross(fast, slow, lookback, direction):
        crossed = ((fast > slow) & (fast.shift(1) <= slow.shift(1))) if direction == "up" else (
            (fast < slow) & (fast.shift(1) >= slow.shift(1))
        )
        return crossed.fillna(False).rolling(int(lookback), min_periods=1).max().astype(bool)

    @staticmethod
    def _rsi(s, n=14):
        d = s.astype(float).diff()
        up = d.clip(lower=0).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
        dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False, min_periods=n).mean()
        return 100 - 100 / (1 + up / dn.replace(0, 1e-12))

    @staticmethod
    def _adx_chop(d, n=14):
        h, l, c = d.high.astype(float), d.low.astype(float), d.close.astype(float)
        pc = c.shift()
        tr = pd.concat([h-l, (h-pc).abs(), (l-pc).abs()], axis=1).max(axis=1)
        up, down = h.diff(), -l.diff()
        atr = tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
        pdi = 100 * up.where((up > down) & (up > 0), 0).ewm(alpha=1/n, adjust=False, min_periods=n).mean() / atr.replace(0, 1e-12)
        mdi = 100 * down.where((down > up) & (down > 0), 0).ewm(alpha=1/n, adjust=False, min_periods=n).mean() / atr.replace(0, 1e-12)
        dx = 100 * (pdi-mdi).abs() / (pdi+mdi).replace(0, 1e-12)
        adx = dx.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
        ratio = tr.rolling(n).sum() / (h.rolling(n).max()-l.rolling(n).min()).replace(0, 1e-12)
        chop = 100 * ratio.clip(lower=1e-12).apply(lambda x: math.log10(x)) / math.log10(n)
        return adx, pdi, mdi, chop, atr

    @staticmethod
    def _valid(df, minimum=60):
        return df is not None and len(df) >= minimum and {"open", "high", "low", "close"}.issubset(df.columns)

    def _signal(self, side, entry, sl, tp2, tag, atr, reason, frame):
        import sys
        module = sys.modules.get(type(self.strategy).__module__)
        if module is None:
            raise RuntimeError("EMA Hybrid strategy module is not registered")
        if entry <= 0 or atr <= 0 or (side == "long" and not sl < entry < tp2) or (side == "short" and not tp2 < entry < sl):
            return None
        side_enum = module.Side.LONG if side == "long" else module.Side.SHORT
        trend = module.Trend.BULL if side == "long" else module.Trend.BEAR
        return module.EntrySignal(
            side_enum, float(entry), float(sl), float(tp2), trend, 50.0, 0.0, 50.0,
            module.SetupType.PULLBACK, f"{tag}|ENGINE_TP2",
            abs(tp2-entry)/entry, float(atr), float(sl), reason
        )

    def _ma(self, m15, h1):
        """15M directional alignment (EMA/HMA/WMA); 1H RSI/RSI-SMA, ADX and CHOP quality gate."""
        if not self._valid(m15) or not self._valid(h1):
            self.last_ma_diagnostic = {"state": "DATA_NOT_READY", "reason": "Insufficient or invalid 15M/1H candles"}
            return None
        c = m15.close.astype(float)
        e5, e9 = self._ema(c, 5), self._ema(c, 9)
        h16, h32 = self._hma(c, 16), self._hma(c, 32)
        w10, w20 = self._wma(c, 10), self._wma(c, 20)
        # Relaxed confirmation: all three MA pairs must currently be ordered
        # in the same direction; a fresh/recent crossover is NOT required.
        long_stack = (e5 > e9) & (h16 > h32) & (w10 > w20)
        short_stack = (e5 < e9) & (h16 < h32) & (w10 < w20)

        rsi = self._rsi(h1.close.astype(float), 14)
        rsi_sma = rsi.rolling(14, min_periods=14).mean()
        adx, pdi, mdi, chop, _ = self._adx_chop(h1, 14)
        vals = [e5.iloc[-1],e9.iloc[-1],h16.iloc[-1],h32.iloc[-1],w10.iloc[-1],w20.iloc[-1],
                rsi.iloc[-1],rsi_sma.iloc[-1],adx.iloc[-1],pdi.iloc[-1],mdi.iloc[-1],chop.iloc[-1]]
        if not all(pd.notna(v) for v in vals):
            self.last_ma_diagnostic = {"state": "DATA_NOT_READY", "reason": "Indicator warmup or invalid 1H values"}
            return None

        long_aligned, short_aligned = bool(long_stack.iloc[-1]), bool(short_stack.iloc[-1])
        if not long_aligned and not short_aligned:
            self.last_ma_diagnostic = {"state": "ALIGNMENT_WAIT", "reason": "15M EMA/HMA/WMA are not aligned 3/3"}
            return None

        rsi_now, rsi_avg = float(rsi.iloc[-1]), float(rsi_sma.iloc[-1])
        adx_now, pdi_now, mdi_now, chop_now = float(adx.iloc[-1]), float(pdi.iloc[-1]), float(mdi.iloc[-1]), float(chop.iloc[-1])
        side = "long" if long_aligned else "short"
        if side == "long":
            checks = {"RSI_ABOVE_SMA": rsi_now > rsi_avg, "ADX_ABOVE_20": adx_now > 20,
                      "CHOP_BELOW_58": chop_now < 58, "+DI_ABOVE_-DI": pdi_now > mdi_now}
        else:
            checks = {"RSI_BELOW_SMA": rsi_now < rsi_avg, "ADX_ABOVE_20": adx_now > 20,
                      "CHOP_BELOW_58": chop_now < 58, "-DI_ABOVE_+DI": mdi_now > pdi_now}
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            self.last_ma_diagnostic = {"state": "QUALITY_FAIL", "direction": side.upper(),
                "reason": "1H quality gate failed: " + ", ".join(failed), "rsi": rsi_now,
                "rsi_sma": rsi_avg, "adx": adx_now, "pdi": pdi_now, "mdi": mdi_now, "chop": chop_now}
            return None

        self.last_ma_diagnostic = {"state": "PASS", "direction": side.upper(),
            "reason": "15M alignment 3/3 + 1H quality gate passed", "rsi": rsi_now,
            "rsi_sma": rsi_avg, "adx": adx_now, "pdi": pdi_now, "mdi": mdi_now, "chop": chop_now}
        reason = (
            f"MA_DIRECTIONAL_ALIGNMENT_15M|EMA5/9={e5.iloc[-1]:.6g}/{e9.iloc[-1]:.6g}|"
            f"HMA16/32={h16.iloc[-1]:.6g}/{h32.iloc[-1]:.6g}|WMA10/20={w10.iloc[-1]:.6g}/{w20.iloc[-1]:.6g}|"
            f"ALIGNMENT=3/3|QUALITY_1H|RSI14/SMA14={rsi_now:.1f}/{rsi_avg:.1f}|"
            f"ADX14={adx_now:.1f}>20|+DI/-DI={pdi_now:.1f}/{mdi_now:.1f}|CHOP14={chop_now:.1f}<58|CLOSED"
        )
        return self._structural_signal(m15, side, reason)

    def _structural_signal(self, m15, side, reason):
        n = max(10, int(os.getenv("MA_CROSS_FALLBACK_LOOKBACK", "20")))
        _, _, _, _, atr_s = self._adx_chop(m15, int(os.getenv("MA_CROSS_ATR_LEN", "14")))
        atr = float(atr_s.iloc[-1])
        entry = float(m15.close.iloc[-1])
        if not pd.notna(atr) or atr <= 0:
            return None
        left = max(2, int(os.getenv("MA_CROSS_SWING_LEFT", "3")))
        right = max(2, int(os.getenv("MA_CROSS_SWING_RIGHT", "3")))
        lows, highs = [], []
        for i in range(max(left, len(m15)-100), len(m15)-right):
            w = m15.iloc[i-left:i+right+1]
            if float(m15.low.iloc[i]) <= float(w.low.min()): lows.append(float(m15.low.iloc[i]))
            if float(m15.high.iloc[i]) >= float(w.high.max()): highs.append(float(m15.high.iloc[i]))
        swing = lows[-1] if side == "long" and lows else highs[-1] if side == "short" and highs else (
            float(m15.low.tail(n).min()) if side == "long" else float(m15.high.tail(n).max())
        )
        sl_buffer = float(os.getenv("MA_CROSS_SL_ATR_BUFFER", "0.25"))
        sl = swing - atr*sl_buffer if side == "long" else swing + atr*sl_buffer
        risk = abs(entry-sl)
        if risk <= 0 or (side == "long" and sl >= entry) or (side == "short" and sl <= entry):
            return None
        tp2 = entry + 1.68*risk if side == "long" else entry - 1.68*risk
        return self._signal(side, entry, sl, tp2, "MA_CROSS", atr,
            reason + "|SL=15M_CONFIRMED_SWING|TP1=1.22R_TRIM70|TP2=1.68R", m15)

    def status_text(self, h1, m15):
        smc_text = self.smc.status_text(h1, m15)
        try:
            if not self._valid(h1) or not self._valid(m15):
                ma_text = "MA_CROSS WARMUP: requires closed 15M + 1H candles"
            else:
                c = m15.close.astype(float)
                e5,e9 = self._ema(c,5),self._ema(c,9)
                h16,h32 = self._hma(c,16),self._hma(c,32)
                w10,w20 = self._wma(c,10),self._wma(c,20)
                rsi = self._rsi(h1.close.astype(float),14)
                rs = rsi.rolling(14,min_periods=14).mean()
                adx,pdi,mdi,chop,_ = self._adx_chop(h1,14)
                long_stack = e5.iloc[-1]>e9.iloc[-1] and h16.iloc[-1]>h32.iloc[-1] and w10.iloc[-1]>w20.iloc[-1]
                short_stack = e5.iloc[-1]<e9.iloc[-1] and h16.iloc[-1]<h32.iloc[-1] and w10.iloc[-1]<w20.iloc[-1]
                good = all(pd.notna(v) for v in [rsi.iloc[-1],rs.iloc[-1],adx.iloc[-1],pdi.iloc[-1],mdi.iloc[-1],chop.iloc[-1]])
                lq = good and rsi.iloc[-1]>rs.iloc[-1] and adx.iloc[-1]>20 and chop.iloc[-1]<58 and pdi.iloc[-1]>mdi.iloc[-1]
                sq = good and rsi.iloc[-1]<rs.iloc[-1] and adx.iloc[-1]>20 and chop.iloc[-1]<58 and mdi.iloc[-1]>pdi.iloc[-1]
                state = "ALIGNMENT_WAIT" if not (long_stack or short_stack) else "LONG PASS (DI+)" if long_stack and lq else "SHORT PASS (DI-)" if short_stack and sq else "QUALITY_FAIL"
                ma_text = (f"ENTRY=15M DIRECTIONAL ALIGNMENT | EMA5/9={e5.iloc[-1]:.6g}/{e9.iloc[-1]:.6g} "
                    f"HMA16/32={h16.iloc[-1]:.6g}/{h32.iloc[-1]:.6g} WMA10/20={w10.iloc[-1]:.6g}/{w20.iloc[-1]:.6g} | "
                    f"ALIGN L/S={int(long_stack)}/{int(short_stack)} (3/3) | "
                    f"1H RSI/SMA={rsi.iloc[-1]:.1f}/{rs.iloc[-1]:.1f} ADX={adx.iloc[-1]:.1f} "
                    f"+DI/-DI={pdi.iloc[-1]:.1f}/{mdi.iloc[-1]:.1f} CHOP={chop.iloc[-1]:.1f} | {state}")
        except Exception as exc:
            ma_text = f"MA_CROSS DIAGNOSTIC ERROR ({str(exc)[:80]})"
        return f"[SMC_ICT] {smc_text} || [MA_CROSS] {ma_text} || ARBITRATION={self.last_arbitration}"

    def generate(self, h1, m15):
        self.last_selected = None
        self.last_arbitration = "WAIT"
        self.strategy.last_engine_status = {"selected": None, "arbitration": "WAIT"}
        smc_plan = self.smc.build(h1, m15)
        smc_sig = None
        smc_guard = None
        if smc_plan:
            poi_age_limit = max(1, int(os.getenv("SMC_MAX_POI_AGE_BARS", "24")))
            entry_distance_limit = max(0.1, float(os.getenv("SMC_MAX_ENTRY_DISTANCE_ATR", "1.5")))
            poi_age = int(smc_plan.poi_age_bars)
            entry_distance_atr = abs(float(m15.close.iloc[-1]) - float(smc_plan.entry)) / float(smc_plan.atr)
            if poi_age > poi_age_limit:
                smc_guard = f"SMC_STALE_POI age={poi_age}>{poi_age_limit} bars"
            elif entry_distance_atr > entry_distance_limit:
                smc_guard = f"SMC_ENTRY_TOO_FAR distance={entry_distance_atr:.2f}>{entry_distance_limit:.2f} ATR"
            else:
                smc_sig = self._signal(smc_plan.side, smc_plan.entry, smc_plan.stop, smc_plan.target,
                    "SMC_ICT", smc_plan.atr,
                    f"{smc_plan.reason}|POI_AGE={poi_age}|ENTRY_DISTANCE={entry_distance_atr:.2f}ATR|POI={smc_plan.poi}|BIAS={smc_plan.bias}", m15)
        ma_sig = self._ma(m15, h1)

        # Three-state consensus with a 1-4 closed 15M-bar confirmation window.
        def _direction(signal):
            if signal is None:
                return "NEUTRAL"
            raw = str(getattr(getattr(signal, "side", None), "value", getattr(signal, "side", ""))).strip().lower()
            if raw in ("long", "buy") or raw.endswith(".long") or raw.endswith(".buy"):
                return "LONG"
            if raw in ("short", "sell") or raw.endswith(".short") or raw.endswith(".sell"):
                return "SHORT"
            return "NEUTRAL"

        smc_direction = _direction(smc_sig)
        ma_direction = _direction(ma_sig)
        symbol = str(getattr(self.strategy, "symbol", getattr(self.strategy, "current_symbol", "DEFAULT")))
        bar_key = str(m15.index[-1]) if m15 is not None and len(m15) else "NO_BAR"
        pending = self.pending_consensus.get(symbol)

        status = {
            "selected": None,
            "smc": smc_direction,
            "ma_cross": ma_direction,
            "ma_diagnostic": dict(self.last_ma_diagnostic),
            "smc_guard": smc_guard,
            "bar": bar_key,
        }

        # Opposing fresh directions always cancel any pending confirmation.
        if {smc_direction, ma_direction} == {"LONG", "SHORT"}:
            self.pending_consensus.pop(symbol, None)
            self.last_arbitration = "CONFLICT_BLOCK"
            status.update({
                "arbitration": self.last_arbitration,
                "blocked": f"Direction conflict: SMC_ICT={smc_direction} MA_CROSS={ma_direction}",
            })
            self.strategy.last_engine_status = status
            return None

        # If one engine is neutral, retain the directional engine as the anchor
        # and wait for the neutral engine to confirm on a later closed 15M bar.
        if smc_direction == "NEUTRAL" or ma_direction == "NEUTRAL":
            directional = smc_direction if smc_direction != "NEUTRAL" else ma_direction
            anchor_engine = "SMC_ICT" if smc_direction != "NEUTRAL" else "MA_CROSS"
            # Engine signals can be one-bar events. Preserve an existing pending
            # direction even if its originating engine returns NEUTRAL next bar.
            if directional == "NEUTRAL" and pending is not None:
                directional = pending.get("direction", "NEUTRAL")
                anchor_engine = pending.get("anchor_engine", "PENDING")
            if directional == "NEUTRAL":
                self.last_arbitration = "NEUTRAL_BOTH"
                status.update({
                    "arbitration": self.last_arbitration,
                    "blocked": "Both engines NEUTRAL; no pending directional setup",
                    "confirmation_bars": 0,
                })
                self.strategy.last_engine_status = status
                return None

            if pending is None or pending.get("direction") != directional:
                pending = {
                    "direction": directional,
                    "anchor_engine": anchor_engine,
                    "start_bar": bar_key,
                    "age": 0,
                }
                self.pending_consensus[symbol] = pending
            elif bar_key != pending.get("last_bar", pending.get("start_bar")):
                try:
                    start_pos = m15.index.get_loc(pd.Timestamp(pending["start_bar"]))
                    current_pos = len(m15.index) - 1
                    pending["age"] = max(0, current_pos - int(start_pos))
                except Exception:
                    pending["age"] = int(pending.get("age", 0)) + 1
            pending["last_bar"] = bar_key

            max_wait = max(1, min(4, int(os.getenv("NEUTRAL_CONFIRM_BARS", "4"))))
            age = int(pending.get("age", 0))
            if age >= max_wait:
                self.pending_consensus.pop(symbol, None)
                self.last_arbitration = "NEUTRAL_TIMEOUT"
                status.update({
                    "arbitration": self.last_arbitration,
                    "blocked": f"Neutral confirmation expired after {age} closed 15M bars",
                    "confirmation_bars": age,
                    "confirmation_window": max_wait,
                })
            else:
                self.last_arbitration = "NEUTRAL_WAIT_CONFIRMATION"
                status.update({
                    "arbitration": self.last_arbitration,
                    "blocked": f"Waiting for {pending.get('anchor_engine')} bias confirmation; {age}/{max_wait} bars elapsed",
                    "pending_direction": directional,
                    "pending_engine": pending.get("anchor_engine"),
                    "confirmation_bars": age,
                    "confirmation_window": max_wait,
                })
            self.strategy.last_engine_status = status
            return None

        # Both engines now have fresh, matching directions. If there was a
        # pending setup, ensure it is still within the confirmation window.
        if smc_direction == ma_direction:
            if pending is not None:
                try:
                    start_pos = m15.index.get_loc(pd.Timestamp(pending["start_bar"]))
                    age = max(0, len(m15.index) - 1 - int(start_pos))
                except Exception:
                    age = int(pending.get("age", 0))
                max_wait = max(1, min(4, int(os.getenv("NEUTRAL_CONFIRM_BARS", "4"))))
                if pending.get("direction") != smc_direction or age > max_wait:
                    self.pending_consensus.pop(symbol, None)
                    self.last_arbitration = "NEUTRAL_TIMEOUT"
                    status.update({
                        "arbitration": self.last_arbitration,
                        "blocked": "Pending setup expired or direction changed before dual confirmation",
                        "confirmation_bars": age,
                        "confirmation_window": max_wait,
                    })
                    self.strategy.last_engine_status = status
                    return None

            # SMC_ICT must provide a current executable LIMIT setup; never submit
            # a stale cached entry from the first neutral bar.
            if smc_sig is None:
                self.last_arbitration = "CONFIRMATION_NO_FRESH_SMC_LIMIT"
                status.update({
                    "arbitration": self.last_arbitration,
                    "blocked": "Both engines agree, but no fresh SMC_ICT LIMIT setup is available",
                })
                self.strategy.last_engine_status = status
                return None

            self.pending_consensus.pop(symbol, None)
            selected, engine, order_type = smc_sig, "SMC_ICT", "LIMIT"
            self.last_arbitration = "CONFLUENCE_SMC_LIMIT"
            status.update({
                "selected": engine,
                "order_type": order_type,
                "arbitration": self.last_arbitration,
                "direction": smc_direction,
                "confirmation_bars": age if pending is not None else 0,
            })
            self.strategy.last_engine_status = status
            self.last_selected = engine
            return selected

        self.last_arbitration = "WAIT"
        status["arbitration"] = self.last_arbitration
        self.strategy.last_engine_status = status
        return None
