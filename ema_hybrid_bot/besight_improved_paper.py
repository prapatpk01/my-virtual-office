"""Independent BeSight Improved PAPER observer.

This module never submits orders and never mutates the production strategy,
risk manager, execution client, or position state.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd

import sys


class BeSightImprovedStrategyMixin:
    """HMA16/32 + 1H structure/RSI bias, 15M structure/EMA20/ADX/CHOP quality."""

    CONTEXT_QUALITY_MIN = 60.0

    @staticmethod
    def _wma(series: pd.Series, length: int) -> pd.Series:
        weights = list(range(1, length + 1))
        denom = float(sum(weights))
        return series.astype(float).rolling(length, min_periods=length).apply(
            lambda values: sum(float(v) * w for v, w in zip(values, weights)) / denom,
            raw=True,
        )

    @classmethod
    def _hma(cls, series: pd.Series, length: int) -> pd.Series:
        half = max(1, length // 2)
        root = max(1, int(length ** 0.5))
        raw = 2.0 * cls._wma(series, half) - cls._wma(series, length)
        return cls._wma(raw, root)

    def _bias1h(self, df1h):
        BiasView = self._base_module.BiasView
        Side = self._base_module.Side

        if len(df1h) < 45:
            return BiasView(None, 50, 50, 0, 0, 0, "1H WARMUP")

        d = df1h.copy()
        close = d.close.astype(float)
        hma16 = self._hma(close, 16)
        hma32 = self._hma(close, 32)
        rsi = self._rsi(close, 14)
        fast, slow = float(hma16.iloc[-1]), float(hma32.iloc[-1])
        fast_prev = float(hma16.iloc[-2])
        rv = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0
        price = float(close.iloc[-1])

        # Compare two completed 3-bar structure windows; mixed structure is
        # allowed, but a clearly opposing structure blocks the directional bias.
        prior, recent = d.iloc[-7:-4], d.iloc[-4:-1]
        hh = float(recent.high.max()) > float(prior.high.max())
        hl = float(recent.low.min()) > float(prior.low.min())
        lh = float(recent.high.max()) < float(prior.high.max())
        ll = float(recent.low.min()) < float(prior.low.min())
        structure = "BULL" if hh and hl else "BEAR" if lh and ll else "MIXED"

        if fast > slow and fast > fast_prev and rv > 50 and structure != "BEAR":
            return BiasView(Side.LONG, rv, 50.0, fast, slow, price,
                            f"1H LONG: HMA16>HMA32, HMA16 slope UP, RSI14={rv:.1f}>50, structure={structure}")
        if fast < slow and fast < fast_prev and rv < 50 and structure != "BULL":
            return BiasView(Side.SHORT, rv, 50.0, fast, slow, price,
                            f"1H SHORT: HMA16<HMA32, HMA16 slope DOWN, RSI14={rv:.1f}<50, structure={structure}")
        return BiasView(None, rv, 50.0, fast, slow, price,
                        f"1H NEUTRAL: HMA/RSI/structure not aligned (structure={structure}, RSI={rv:.1f})")

    def entry_status(self, df4h, df1h, df15, df5):
        """Render read-only status for all three engines in /viewlog."""
        bias = self._bias1h(df1h)
        direction = bias.side.value.upper() if bias.side is not None else "NEUTRAL"
        trigger_text = self._trigger5(df5, bias.side).reason if bias.side is not None else "5M WAIT: no 1H directional bias"
        context = self._context15(df15, bias.side) if bias.side is not None else None
        context_text = (
            f"{context.reason} | ENTRY "
            f"{'PASS' if context.score >= self.CONTEXT_QUALITY_MIN and context.confirmed else 'BLOCK'}"
            if context else "15M Q=— (no 1H bias)"
        )
        try:
            from multi_engine import MultiEngineRouter
            router = getattr(self, "_multi_engine_router", None)
            if router is None:
                router = MultiEngineRouter(self)
                self._multi_engine_router = router
            other_engines = router.status_text(df4h, df1h, df5)
        except Exception as exc:
            other_engines = f"MTF_STACK/MA_CROSS status unavailable: {str(exc)[:100]}"
        return (
            f"ENGINE 1 BESIGHT IMPROVED | 1H={direction} "
            f"HMA16={bias.ema5:.6g}/HMA32={bias.ema9:.6g} RSI14={bias.rsi:.1f} | "
            f"{trigger_text} | {context_text} | TP1=1.22R trim70% BE+0.15R TP2=1.68R || "
            f"ENGINE 2/3 {other_engines}"
        )

    def _context15(self, df15, side):
        ContextView = self._base_module.ContextView
        Side = self._base_module.Side

        if len(df15) < 40:
            return ContextView(0, 0, 100, "WARMUP", "WARMUP", 0, 0, 0, 0, False, "15M WARMUP")

        d = df15.copy()
        close = d.close.astype(float)
        high, low = d.high.astype(float), d.low.astype(float)
        ema20 = close.ewm(span=20, adjust=False).mean()
        prev_close = close.shift(1)
        tr = pd.concat([(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
        up, down = high.diff(), -low.diff()
        pdm = up.where((up > down) & (up > 0), 0.0)
        mdm = down.where((down > up) & (down > 0), 0.0)
        n = 14
        atr = tr.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
        pdi = 100 * pdm.ewm(alpha=1/n, adjust=False, min_periods=n).mean() / atr.replace(0, 1e-12)
        mdi = 100 * mdm.ewm(alpha=1/n, adjust=False, min_periods=n).mean() / atr.replace(0, 1e-12)
        dx = 100 * (pdi-mdi).abs() / (pdi+mdi).replace(0, 1e-12)
        adx_s = dx.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
        chop_len = 14
        tr_sum = tr.rolling(chop_len, min_periods=chop_len).sum()
        rng = high.rolling(chop_len, min_periods=chop_len).max() - low.rolling(chop_len, min_periods=chop_len).min()
        ratio = (tr_sum / rng.replace(0, 1e-12)).clip(lower=1e-12)
        chop_s = 100 * ratio.apply(lambda x: __import__("math").log10(x)) / __import__("math").log10(float(chop_len))

        r = d.iloc[-1]
        adx = float(adx_s.iloc[-1]) if pd.notna(adx_s.iloc[-1]) else 0.0
        chop = float(chop_s.iloc[-1]) if pd.notna(chop_s.iloc[-1]) else 100.0
        ema = float(ema20.iloc[-1])
        ema_prev = float(ema20.iloc[-2])
        px = float(close.iloc[-1])

        prior, recent = d.iloc[-6:-3], d.iloc[-3:]
        hh = float(recent.high.max()) > float(prior.high.max())
        hl = float(recent.low.min()) > float(prior.low.min())
        lh = float(recent.high.max()) < float(prior.high.max())
        ll = float(recent.low.min()) < float(prior.low.min())
        structure = "BULL" if hh and hl else "BEAR" if lh and ll else "MIXED"
        wanted = "BULL" if side == Side.LONG else "BEAR"
        opposed = "BEAR" if side == Side.LONG else "BULL"
        aligned = structure == wanted
        structure_score = 40.0 if aligned else 0.0 if structure == opposed else 20.0

        ema_aligned = (px > ema and ema > ema_prev) if side == Side.LONG else (px < ema and ema < ema_prev)
        ema_opposed = (px < ema and ema < ema_prev) if side == Side.LONG else (px > ema and ema > ema_prev)
        ema_score = 20.0 if ema_aligned else 0.0 if ema_opposed else 10.0

        adx_score = 20.0 if adx >= 25 else 15.0 if adx >= 20 else 10.0 if adx >= 15 else 5.0 if adx >= 12 else 0.0
        if pd.notna(adx_s.iloc[-2]) and adx > float(adx_s.iloc[-2]):
            adx_score = min(20.0, adx_score + 2.0)

        if chop <= 38.2:
            chop_score = 20.0
        elif chop <= 50:
            chop_score = 20.0 * (50.0-chop) / (50.0-38.2)
        elif chop < 61.8:
            chop_score = 10.0 * (61.8-chop) / (61.8-50.0)
        else:
            chop_score = 0.0

        score = max(0.0, min(100.0, structure_score + ema_score + adx_score + chop_score))
        confirmed = aligned or ema_aligned
        reason = (f"15M Q={score:.1f}/100 (min 60) | Structure={structure_score:.0f}/40 {structure} "
                  f"| EMA20={ema_score:.0f}/20 ({'aligned' if ema_aligned else 'not aligned'}) "
                  f"| ADX={adx_score:.0f}/20 ({adx:.1f}) | CHOP={chop_score:.0f}/20 ({chop:.1f})")
        return ContextView(score, adx, chop, structure, "EMA20", structure_score,
                           ema_score, chop_score, adx_score, confirmed, reason)

    def generate_improved_entry(self, df4h, df1h, df15, df5):
        signal = self._generate_besight_entry(df4h, df1h, df15, df5, False)
        if signal is None:
            return None
        return replace(signal, reason=str(signal.reason).replace("EMA Hybrid BeSight V2.6", "BeSight Improved PAPER"))


class BeSightImprovedPaperObserver:
    """Closed-bar forward simulator with the current BeSight 1.22R/1.68R plan."""

    TP1_R = 1.22
    TP2_R = 1.68
    TP1_PART = 0.70
    RUNNER_PART = 0.30
    BE_LOCK_R = 0.15
    MAX_BARS = 96  # 8 hours on 5m candles

    def __init__(self, state_dir: str, config=None, base_strategy_class=None):
        if base_strategy_class is None:
            raise TypeError('base_strategy_class is required for isolated PAPER observer')
        improved_class = type('BeSightImprovedStrategy', (BeSightImprovedStrategyMixin, base_strategy_class), {})
        self.strategy = improved_class(config)
        self.strategy._base_module = sys.modules[base_strategy_class.__module__]
        self.state_dir = state_dir
        self.path = os.path.join(state_dir, "besight_improved_paper.jsonl")
        self.pending = {}
        self.last_bar = {}

    def _write(self, row):
        os.makedirs(self.state_dir, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, separators=(",", ":"), default=str) + chr(10))

    def _process_bar(self, symbol, bar, timestamp):
        active = self.pending.get(symbol)
        if not active:
            return
        high, low, close = float(bar.high), float(bar.low), float(bar.close)
        long = active["direction"] == "LONG"
        stop = float(active["active_stop"])
        tp1, tp2 = float(active["tp1"]), float(active["tp2"])
        # Conservative OHLC assumption: if stop and target are both touched
        # in one candle, count the stop first. TP2 is evaluated only after TP1
        # was recorded on an earlier candle.
        stop_hit = low <= stop if long else high >= stop
        target1_hit = high >= tp1 if long else low <= tp1
        target2_hit = high >= tp2 if long else low <= tp2
        active["bars"] += 1

        if stop_hit:
            if active["tp1_done"]:
                active["realized_r"] = self.TP1_PART*self.TP1_R + self.RUNNER_PART*self.BE_LOCK_R
                tag = "TP1_THEN_BE_LOCK"
            else:
                active["realized_r"] = -1.0
                tag = "STOP"
            self._finish(symbol, timestamp, tag)
            return

        if not active["tp1_done"] and target1_hit:
            active["tp1_done"] = True
            active["active_stop"] = (
                active["entry"] + self.BE_LOCK_R*active["risk"] if long
                else active["entry"] - self.BE_LOCK_R*active["risk"]
            )
            active["tp1_timestamp"] = timestamp
            self._write({"type":"milestone","strategy_id":"BESIGHT_IMPROVED","symbol":symbol,
                         "timestamp":timestamp,"event":"TP1","r":self.TP1_R})
            return

        if active["tp1_done"] and target2_hit:
            active["realized_r"] = self.TP1_PART*self.TP1_R + self.RUNNER_PART*self.TP2_R
            self._finish(symbol, timestamp, "TP2")
            return

        if active["bars"] >= self.MAX_BARS:
            move = (close-active["entry"])/active["risk"] if long else (active["entry"]-close)/active["risk"]
            active["realized_r"] = (self.TP1_PART*self.TP1_R + self.RUNNER_PART*max(self.BE_LOCK_R, move)) if active["tp1_done"] else move
            self._finish(symbol, timestamp, "TIME_EXIT")

    def _finish(self, symbol, timestamp, tag):
        row = dict(self.pending.pop(symbol))
        row.update({"type":"closed_trade","strategy_id":"BESIGHT_IMPROVED","close_timestamp":timestamp,
                    "exit_tag":tag,"realized_r":round(float(row.get("realized_r",0.0)),5),
                    "win":float(row.get("realized_r",0.0)) > 0})
        row.pop("active_stop", None)
        self._write(row)

    def observe(self, symbol, df5, df15, df1h, df4h):
        if df5 is None or len(df5) < 60 or df15 is None or len(df15) < 40 or df1h is None or len(df1h) < 45:
            return
        stamp = df5.index[-1].isoformat() if hasattr(df5.index[-1], "isoformat") else str(df5.index[-1])
        if self.last_bar.get(symbol) == stamp:
            return
        self.last_bar[symbol] = stamp
        self._process_bar(symbol, df5.iloc[-1], stamp)
        if symbol in self.pending:
            return
        try:
            sig = self.strategy.generate_improved_entry(df4h, df1h, df15, df5)
        except Exception as exc:
            self._write({"type":"observer_error","strategy_id":"BESIGHT_IMPROVED","symbol":symbol,
                         "timestamp":stamp,"error":str(exc)[:300]})
            return
        if sig is None:
            return
        entry, stop, target = float(sig.entry_price), float(sig.stop_loss), float(sig.take_profit)
        risk = abs(entry-stop)
        if entry <= 0 or risk <= 0:
            return
        long = str(getattr(sig.side,"value",sig.side)).lower() in {"long","buy"}
        tp1 = entry + self.TP1_R*risk if long else entry-self.TP1_R*risk
        direction = "LONG" if long else "SHORT"
        row = {
            "strategy_id":"BESIGHT_IMPROVED","symbol":symbol,"direction":direction,
            "signal_timestamp":stamp,"entry":entry,"initial_stop":stop,"active_stop":stop,
            "tp1":tp1,"tp2":target,"risk":risk,"tp1_done":False,"bars":0,
            "realized_r":0.0,"reason":str(sig.reason)[:1200],
            "rules":"1H HMA16/32+structure+RSI50; 15M structure+EMA20+ADX+CHOP; 5M existing BeSight trigger; TP1 1.22R 70%, BE+0.15R, TP2 1.68R 30%",
        }
        self.pending[symbol] = row
        self._write({"type":"signal", **row})
