"""EMA Hybrid BeSight V2.6 strategy.

1H direction: EMA5/EMA9 + RSI14 versus SMARSI14.
5M entry: dynamic early trigger (RSI/EMA/MACD/Micro Structure/Candle) in the 1H bias direction.
15M context quality: Structure + MACD + CHOP14 + ADX14 dynamic score (60/100 minimum).
Existing structural stop, TP1 trim/BE lock and fixed TP2 risk plan are retained.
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
    smarsi: float
    ema5: float
    ema9: float
    close: float
    reason: str


@dataclass(frozen=True)
class TriggerView:
    side: Optional[Side]
    ready: bool
    setup: str
    trigger: str
    reason: str


@dataclass(frozen=True)
class ContextView:
    score: float
    adx: float
    chop: float
    structure: str
    macd: str
    structure_score: float
    macd_score: float
    chop_score: float
    adx_score: float
    confirmed: bool
    reason: str


class EMAHybridProStrategy(base.PrecisionTrendStructureV12):
    """1H EMA5/9 bias + 5M dynamic early trigger + 15M context-quality filter."""
    SL_BUFFER_ATR = float(os.getenv("EMA_ADV_SL_BUFFER_ATR", "0.25"))
    SL_MIN_PCT = float(os.getenv("EMA_5M_SL_MIN_PCT", "0.0035"))
    SL_MAX_PCT = float(os.getenv("EMA_5M_SL_MAX_PCT", "0.0100"))
    TP2_MIN_RR = float(os.getenv("EMA_ADV_TP2_MIN_RR", "1.60"))
    TP2_R = 1.68
    EMA_FAST = int(os.getenv("EMA_5M_FAST", "8"))
    EMA_SLOW = int(os.getenv("EMA_5M_SLOW", "13"))
    TREND_EMA_FAST = int(os.getenv("EMA_1H_FAST", "5"))
    TREND_EMA_SLOW = int(os.getenv("EMA_1H_SLOW", "9"))
    RSI_LEN = int(os.getenv("EMA_1H_RSI_LEN", "14"))
    RSI_SMA_LEN = int(os.getenv("EMA_1H_RSI_SMA_LEN", "14"))
    CONTEXT_ADX_LEN = int(os.getenv("EMA_15M_ADX_LEN", "14"))
    CONTEXT_CHOP_LEN = int(os.getenv("EMA_15M_CHOP_LEN", "14"))
    CONTEXT_MACD_FAST = int(os.getenv("EMA_15M_MACD_FAST", "12"))
    CONTEXT_MACD_SLOW = int(os.getenv("EMA_15M_MACD_SLOW", "26"))
    CONTEXT_MACD_SIGNAL = int(os.getenv("EMA_15M_MACD_SIGNAL", "9"))
    # User-selected rule: strictly greater than 59 points (60/100 minimum).
    CONTEXT_QUALITY_MIN = 60.0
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
        gain, loss = delta.clip(lower=0.0), -delta.clip(upper=0.0)
        ag = gain.ewm(alpha=1.0/n, adjust=False, min_periods=n).mean()
        al = loss.ewm(alpha=1.0/n, adjust=False, min_periods=n).mean()
        rs = ag / al.replace(0.0, 1e-12)
        return 100.0 - 100.0/(1.0+rs)

    def _prep5(self, frame):
        d=frame.copy(); c=d["close"].astype(float)
        d["ema_fast"]=self._ema(c,self.EMA_FAST); d["ema_slow"]=self._ema(c,self.EMA_SLOW)
        d["atr"]=self._atr(d,self.cfg.atr_len)
        return d

    def _prep1h(self, frame):
        d=frame.copy(); c=d["close"].astype(float)
        d["ema5"]=self._ema(c,self.TREND_EMA_FAST); d["ema9"]=self._ema(c,self.TREND_EMA_SLOW)
        d["rsi14"]=self._rsi(c,self.RSI_LEN)
        d["smarsi14"]=d["rsi14"].rolling(self.RSI_SMA_LEN,min_periods=self.RSI_SMA_LEN).mean()
        return d

    def _prep15(self, frame):
        d=frame.copy()
        h,l,c=d["high"].astype(float),d["low"].astype(float),d["close"].astype(float)
        pc=c.shift(1)
        tr=pd.concat([(h-l),(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1)
        up,down=h.diff(),-l.diff()
        pdm=up.where((up>down)&(up>0),0.0); mdm=down.where((down>up)&(down>0),0.0)
        n=self.CONTEXT_ADX_LEN
        atr=tr.ewm(alpha=1.0/n,adjust=False,min_periods=n).mean()
        pdi=100*pdm.ewm(alpha=1.0/n,adjust=False,min_periods=n).mean()/atr.replace(0,1e-12)
        mdi=100*mdm.ewm(alpha=1.0/n,adjust=False,min_periods=n).mean()/atr.replace(0,1e-12)
        dx=100*(pdi-mdi).abs()/(pdi+mdi).replace(0,1e-12)
        d["adx14"]=dx.ewm(alpha=1.0/n,adjust=False,min_periods=n).mean()
        chop_len=self.CONTEXT_CHOP_LEN
        trsum=tr.rolling(chop_len,min_periods=chop_len).sum()
        rng=h.rolling(chop_len,min_periods=chop_len).max()-l.rolling(chop_len,min_periods=chop_len).min()
        ratio=(trsum/rng.replace(0,1e-12)).clip(lower=1e-12)
        d["chop14"]=100*ratio.apply(lambda x: __import__("math").log10(x))/__import__("math").log10(float(chop_len))
        macd_fast=self._ema(c,self.CONTEXT_MACD_FAST)
        macd_slow=self._ema(c,self.CONTEXT_MACD_SLOW)
        d["macd_line"]=macd_fast-macd_slow
        d["macd_signal"]=d["macd_line"].ewm(span=self.CONTEXT_MACD_SIGNAL,adjust=False).mean()
        d["macd_hist"]=d["macd_line"]-d["macd_signal"]
        return d

    def _bias1h(self, df1h):
        if len(df1h)<max(self.TREND_EMA_SLOW,self.RSI_LEN+self.RSI_SMA_LEN)+2:
            return BiasView(None,50,50,0,0,0,"1H WARMUP")
        r=self._prep1h(df1h).iloc[-1]
        e5,e9=float(r.ema5),float(r.ema9)
        rsi=float(r.rsi14) if pd.notna(r.rsi14) else 50.0
        smarsi=float(r.smarsi14) if pd.notna(r.smarsi14) else 50.0
        close=float(r.close)
        if e5>e9 and rsi>smarsi:
            return BiasView(Side.LONG,rsi,smarsi,e5,e9,close,f"1H LONG: EMA5>EMA9 | RSI14 {rsi:.1f}>SMARSI14 {smarsi:.1f}")
        if e5<e9 and rsi<smarsi:
            return BiasView(Side.SHORT,rsi,smarsi,e5,e9,close,f"1H SHORT: EMA5<EMA9 | RSI14 {rsi:.1f}<SMARSI14 {smarsi:.1f}")
        return BiasView(None,rsi,smarsi,e5,e9,close,f"1H NEUTRAL: EMA5/9 or RSI/SMARSI not aligned")

    def _trigger5(self, df5, bias_side):
        """Dynamic early M5 trigger; all inputs are evaluated on closed candles."""
        if len(df5) < 35 or bias_side is None:
            return TriggerView(None, False, "NONE", "NONE",
                               "5M WAIT: no 1H bias or insufficient bars")

        d = self._prep5(df5)
        close = d["close"].astype(float)
        r, p, p2 = d.iloc[-1], d.iloc[-2], d.iloc[-3]
        side_long = bias_side == Side.LONG

        # RSI momentum: prioritize an early reclaim of the 45/55 zone,
        # then the 50-line cross, while avoiding duplicate score stacking.
        rsi = self._rsi(close, 14)
        rv, rp = float(rsi.iloc[-1]), float(rsi.iloc[-2])
        rpp = float(rsi.iloc[-3])
        if side_long:
            rsi_score = 30 if rp < 50 <= rv else (
                20 if rp < 45 <= rv and rv > rp else
                15 if rv > 50 and rv > rp > rpp else 0
            )
        else:
            rsi_score = 30 if rp > 50 >= rv else (
                20 if rp > 55 >= rv and rv < rp else
                15 if rv < 50 and rv < rp < rpp else 0
            )

        # EMA: a fresh cross gets full weight; an early slope/price reclaim
        # receives partial weight so the engine need not wait for the cross.
        fast, slow = float(r.ema_fast), float(r.ema_slow)
        prev_fast, prev_slow = float(p.ema_fast), float(p.ema_slow)
        if side_long:
            ema_score = 20 if prev_fast <= prev_slow and fast > slow else (
                10 if fast > prev_fast and float(r.close) > fast else 0
            )
        else:
            ema_score = 20 if prev_fast >= prev_slow and fast < slow else (
                10 if fast < prev_fast and float(r.close) < fast else 0
            )

        # MACD histogram acceleration; use a single highest applicable tier.
        macd_line = self._ema(close, 12) - self._ema(close, 26)
        macd_signal = macd_line.ewm(span=9, adjust=False).mean()
        hist = macd_line - macd_signal
        hv, hp, hpp = float(hist.iloc[-1]), float(hist.iloc[-2]), float(hist.iloc[-3])
        if side_long:
            macd_score = 20 if hp <= 0 < hv else (
                15 if hv > hp > hpp else 10 if hv > hp else 0
            )
        else:
            macd_score = 20 if hp >= 0 > hv else (
                15 if hv < hp < hpp else 10 if hv < hp else 0
            )

        # Micro structure uses only already-formed candles before the trigger bar.
        lookback = 5
        prior = d.iloc[-(lookback + 1):-1]
        prior_high = float(prior["high"].max())
        prior_low = float(prior["low"].min())
        current_close = float(r.close)
        prev_high, prev_low = float(p.high), float(p.low)
        prev2_low, prev2_high = float(p2.low), float(p2.high)
        if side_long:
            bos = current_close > prior_high
            higher_low = float(p.low) > prev2_low and current_close > prev_high
            structure_score = 20 if bos else 15 if higher_low else 0
        else:
            bos = current_close < prior_low
            lower_high = float(p.high) < prev2_high and current_close < prev_low
            structure_score = 20 if bos else 15 if lower_high else 0

        # Candle impulse: directional engulfing or a strong body closing near
        # the directional extreme. Compare against the prior 10 completed bars.
        body = abs(float(r.close) - float(r.open))
        prior_bodies = (d["close"].iloc[-11:-1] - d["open"].iloc[-11:-1]).abs()
        avg_body = float(prior_bodies.mean()) if len(prior_bodies) else 0.0
        bar_range = max(float(r.high) - float(r.low), 1e-12)
        close_location = (float(r.close) - float(r.low)) / bar_range
        if side_long:
            engulf = float(r.close) > float(r.open) and float(r.open) <= float(p.close) and float(r.close) >= float(p.open)
            impulse = body >= 1.2 * max(avg_body, 1e-12) and close_location >= 0.75
        else:
            engulf = float(r.close) < float(r.open) and float(r.open) >= float(p.close) and float(r.close) <= float(p.open)
            impulse = body >= 1.2 * max(avg_body, 1e-12) and close_location <= 0.25
        candle_score = 10 if engulf or impulse else 0

        total = float(rsi_score + ema_score + macd_score + structure_score + candle_score)
        has_momentum = any(x > 0 for x in (rsi_score, ema_score, macd_score))
        has_price_confirmation = structure_score > 0 or candle_score > 0

        atr = float(r.atr) if pd.notna(r.atr) else 0.0
        distance_atr = abs(current_close - float(r.ema_slow)) / atr if atr > 0 else float("inf")
        parts = (f"RSI={rsi_score}/30 EMA={ema_score}/20 MACD={macd_score}/20 "
                 f"STRUCT={structure_score}/20 CANDLE={candle_score}/10")
        direction = "LONG" if side_long else "SHORT"

        if distance_atr > 1.0:
            return TriggerView(None, False, "NONE", "NONE",
                               f"5M BLOCK {direction}: late entry distance={distance_atr:.2f} ATR | {parts}")
        if total < 50 or not has_momentum or not has_price_confirmation:
            return TriggerView(None, False, "NONE", "NONE",
                               f"5M WAIT {direction}: score={total:.0f}/100 (min 50) "
                               f"| momentum={'Y' if has_momentum else 'N'} "
                               f"| price_confirm={'Y' if has_price_confirmation else 'N'} | {parts}")

        tag = "BESIGHT_DYN_EARLY_LONG" if side_long else "BESIGHT_DYN_EARLY_SHORT"
        return TriggerView(bias_side, True, "D_DYNAMIC_EARLY", tag,
                           f"5M DYNAMIC EARLY {direction}: score={total:.0f}/100 "
                           f"| distance={distance_atr:.2f} ATR | {parts}")

    def _context15(self, df15, side):
        if len(df15)<max(35,self.CONTEXT_MACD_SLOW+self.CONTEXT_MACD_SIGNAL+5):
            return ContextView(0,0,100,"WARMUP","WARMUP",0,0,0,0,False,"15M WARMUP")

        # Runtime _frame() removes the still-forming candle before strategy evaluation.
        # All context indicators therefore use the latest fully closed 15M candle.
        d=self._prep15(df15)
        r=d.iloc[-1]
        adx=float(r.adx14) if pd.notna(r.adx14) else 0.0
        chop=float(r.chop14) if pd.notna(r.chop14) else 100.0
        macd_line=float(r.macd_line) if pd.notna(r.macd_line) else 0.0
        macd_signal=float(r.macd_signal) if pd.notna(r.macd_signal) else 0.0
        hist=float(r.macd_hist) if pd.notna(r.macd_hist) else 0.0
        prev_hist=float(d.macd_hist.iloc[-2]) if pd.notna(d.macd_hist.iloc[-2]) else hist

        prior,recent=d.iloc[-6:-3],d.iloc[-3:]
        hh=float(recent.high.max())>float(prior.high.max())
        hl=float(recent.low.min())>float(prior.low.min())
        lh=float(recent.high.max())<float(prior.high.max())
        ll=float(recent.low.min())<float(prior.low.min())
        structure="BULL" if hh and hl else "BEAR" if lh and ll else "MIXED"
        wanted="BULL" if side==Side.LONG else "BEAR"
        opposite="BEAR" if side==Side.LONG else "BULL"
        structure_aligned=structure==wanted
        structure_opposed=structure==opposite

        # Structure: 40 points for aligned structure, 20 for mixed, 0 if opposed.
        structure_score=40.0 if structure_aligned else 0.0 if structure_opposed else 20.0

        # MACD: direction, histogram polarity and histogram improvement are scored separately.
        macd_directional=(macd_line>macd_signal) if side==Side.LONG else (macd_line<macd_signal)
        hist_aligned=(hist>=0) if side==Side.LONG else (hist<=0)
        hist_improving=(hist>prev_hist) if side==Side.LONG else (hist<prev_hist)
        macd_score=(18.0 if macd_directional else 0.0)+(6.0 if hist_aligned else 0.0)+(6.0 if hist_improving else 0.0)
        macd_score=max(0.0,min(30.0,macd_score))
        macd_state="BULL" if macd_line>macd_signal else "BEAR" if macd_line<macd_signal else "FLAT"

        # CHOP: lower values indicate cleaner directional movement; score tapers to zero in chop.
        if chop<=38.2:
            chop_score=15.0
        elif chop<=50.0:
            chop_score=15.0-5.0*(chop-38.2)/(50.0-38.2)
        elif chop<61.8:
            chop_score=10.0*(61.8-chop)/(61.8-50.0)
        else:
            chop_score=0.0

        # ADX: trend strength, with a small slope adjustment; capped at its 15-point weight.
        adx_base=15.0 if adx>=25 else 12.0 if adx>=20 else 8.0 if adx>=15 else 4.0 if adx>=12 else 0.0
        prev_adx=float(d.adx14.iloc[-2]) if pd.notna(d.adx14.iloc[-2]) else adx
        adx_score=max(0.0,min(15.0,adx_base+(3.0 if adx>prev_adx else -2.0 if adx<prev_adx else 0.0)))

        score=max(0.0,min(100.0,structure_score+macd_score+chop_score+adx_score))
        # Direction must be confirmed by Structure OR MACD; CHOP/ADX cannot confirm direction.
        confirmed=structure_aligned or macd_directional
        reason=(
            f"15M Q={score:.1f}/100 (min {self.CONTEXT_QUALITY_MIN:.0f}) "
            f"| S={structure_score:.0f}/40 {structure} "
            f"| MACD={macd_score:.0f}/30 {macd_state} "
            f"| CHOP={chop_score:.1f}/15 ({chop:.1f}) "
            f"| ADX={adx_score:.1f}/15 ({adx:.1f}) "
            f"| MinConfirm={'PASS' if confirmed else 'FAIL'}"
        )
        return ContextView(score,adx,chop,structure,macd_state,structure_score,macd_score,
                           chop_score,adx_score,confirmed,reason)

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
            return 0.0, 0.0, "NO_SWING_TARGET"

        for target in sorted(set((x for x in lows if x < entry)), reverse=True):
            rr = (entry - target) / risk
            if rr >= self.TP2_MIN_RR:
                return target, rr, "5M_SWING_LOW"
        return 0.0, 0.0, "NO_SWING_TARGET"

    def _sl_gate(self, entry: float, risk: float) -> tuple[bool, float]:
        risk_pct = risk / max(abs(entry), 1e-12)
        return self.SL_MIN_PCT <= risk_pct <= self.SL_MAX_PCT, risk_pct

    def _generate_besight_entry(self, df4h, df1h, df15, df5, has_open_position=False):
        if has_open_position or not self._entry_schedule_open(): return None
        bias=self._bias1h(df1h); trigger=self._trigger5(df5,bias.side)
        if not trigger.ready or trigger.side is None: return None
        context=self._context15(df15,trigger.side)
        if context.score<self.CONTEXT_QUALITY_MIN or not context.confirmed: return None
        symbol=str(getattr(df15,"attrs",{}).get("symbol") or getattr(df5,"attrs",{}).get("symbol") or "")
        if symbol and callable(self.correlation_guard) and self.correlation_guard(symbol,trigger.side): return None
        d5=self._prep5(df5); entry=float(d5.close.iloc[-1])
        sl,risk=self._structure_stop(d5,trigger.side,entry)
        if risk<=0: return None
        sl_ok,risk_pct=self._sl_gate(entry,risk)
        if not sl_ok: return None
        tp2=entry+self.TP2_R*risk if trigger.side==Side.LONG else entry-self.TP2_R*risk
        rr,target_type=self.TP2_R,"FIXED_1_68R"
        atr=max(float(d5.atr.iloc[-1]),1e-12)
        trend=Trend.BULL if trigger.side==Side.LONG else Trend.BEAR
        room_pct=abs(tp2-entry)/max(entry,1e-12)
        structure_px=sl+self.SL_BUFFER_ATR*atr if trigger.side==Side.LONG else sl-self.SL_BUFFER_ATR*atr
        reason=(f"EMA Hybrid BeSight V2.6 | {bias.reason} | {trigger.reason} | {context.reason} | "
                f"SL={risk_pct*100:.2f}% | TP1=1.22R trim70% + SL BE+0.15R | TP2={target_type} {rr:.2f}R")
        return EntrySignal(trigger.side,entry,sl,tp2,trend,bias.rsi,context.adx,context.chop,
            SetupType.PULLBACK,f"{trigger.trigger}|TP2_1_68R",room_pct,atr,structure_px,reason)

    def generate_entry(self, df4h, df1h, df15, df5, has_open_position=False):
        """Route enabled engines; shared runtime owns sizing, execution and position risk."""
        if has_open_position or not self._entry_schedule_open():
            return None
        mode = os.getenv("STRATEGY_MODE", "multi").strip().lower()
        if mode != "multi":
            self.last_engine_status = {"mode": mode, "active": ["BESIGHT"], "candidates": [], "selected": None}
            return self._generate_besight_entry(df4h, df1h, df15, df5, has_open_position)
        from multi_engine import MultiEngineRouter
        router = getattr(self, "_multi_engine_router", None)
        if router is None:
            router = MultiEngineRouter(self)
            self._multi_engine_router = router
        sig = router.generate(df4h, df1h, df15, df5)
        self.last_engine_status = {
            "mode": "multi", "active": ["BESIGHT", "MTF_STACK", "MA_CROSS"],
            "candidates": list(getattr(router, "last_candidates", [])),
            "selected": getattr(router, "last_selected", None),
        }
        return sig

    def entry_status(self, df4h, df1h, df15, df5):
        status = getattr(self, "last_engine_status", None) or {
            "mode": os.getenv("STRATEGY_MODE", "multi").strip().lower(),
            "active": ["BESIGHT", "MTF_STACK", "MA_CROSS"], "candidates": [], "selected": None
        }
        prefix = "ENGINES[" + status["mode"] + "]:" + ",".join(status["active"]) + " | candidates=" + (",".join(status["candidates"]) or "none") + " | selected=" + (status["selected"] or "none") + " | "
        bias=self._bias1h(df1h); trigger=self._trigger5(df5,bias.side)
        context=self._context15(df15,bias.side) if bias.side is not None else None
        schedule="24/7 PAPER" if bool(getattr(self.cfg,"paper",False)) else "24/5 LIVE"
        direction=bias.side.value if bias.side is not None else "NEUTRAL"
        context_text=(f"{context.reason} | ENTRY {'PASS' if context.score>=self.CONTEXT_QUALITY_MIN and context.confirmed else 'BLOCK'}"
                      if context else "15M Q=— (no 1H bias)")
        return (prefix+f"EMA HYBRID BESIGHT V2.6 | 1H={direction} EMA5={bias.ema5:.6g}/EMA9={bias.ema9:.6g} "
                f"RSI14={bias.rsi:.1f}/SMARSI14={bias.smarsi:.1f} | {trigger.reason} | {context_text} | "
                f"SL {self.SL_MIN_PCT*100:.2f}-{self.SL_MAX_PCT*100:.2f}% "
                f"TP1=1.22R trim70% BE+0.15R TP2=1.68R | Schedule={schedule}")
