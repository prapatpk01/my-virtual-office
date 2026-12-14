"""EMA Hybrid BeSight V2.6 strategy.

1H direction: EMA5/EMA9 + RSI14 versus SMARSI14.
5M entry: fresh EMA8/EMA13 crossover in the 1H bias direction.
15M context quality: price structure, EMA20 and ADX14 adjust a 0-100 score.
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
    ema20: float
    structure: str
    reason: str


class EMAHybridProStrategy(base.PrecisionTrendStructureV12):
    """1H EMA5/9 bias + 5M EMA8/13 cross + 15M context-quality filter."""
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
    CONTEXT_QUALITY_MIN = float(os.getenv("EMA_15M_QUALITY_MIN", "65"))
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
        d["ema20"]=self._ema(c,20)
        trsum=tr.rolling(14,min_periods=14).sum()
        rng=h.rolling(14,min_periods=14).max()-l.rolling(14,min_periods=14).min()
        ratio=(trsum/rng.replace(0,1e-12)).clip(lower=1e-12)
        d["chop14"]=100*ratio.apply(lambda x: __import__("math").log10(x))/__import__("math").log10(14.0)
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
        if len(df5)<30 or bias_side is None:
            return TriggerView(None,False,"NONE","NONE","5M WAIT: no 1H bias or insufficient bars")
        d=self._prep5(df5); r,p=d.iloc[-1],d.iloc[-2]
        f,s=float(r.ema_fast),float(r.ema_slow); fp,sp=float(p.ema_fast),float(p.ema_slow)
        up=fp<=sp and f>s; down=fp>=sp and f<s
        if bias_side==Side.LONG and up:
            return TriggerView(Side.LONG,True,"A_EMA_CROSS","BESIGHT_A_CROSS_LONG","5M fresh EMA8/13 bullish cross aligned with 1H")
        if bias_side==Side.SHORT and down:
            return TriggerView(Side.SHORT,True,"A_EMA_CROSS","BESIGHT_A_CROSS_SHORT","5M fresh EMA8/13 bearish cross aligned with 1H")
        return TriggerView(None,False,"NONE","NONE",f"5M WAIT: no fresh EMA8/13 cross aligned with {bias_side.value}")

    def _context15(self, df15, side):
        if len(df15)<35:
            return ContextView(0,0,100,0,"WARMUP","15M WARMUP")
        d=self._prep15(df15); r=d.iloc[-1]
        adx=float(r.adx14) if pd.notna(r.adx14) else 0.0
        chop=float(r.chop14) if pd.notna(r.chop14) else 100.0
        ema20,close=float(r.ema20),float(r.close)
        prior,recent=d.iloc[-6:-3],d.iloc[-3:]
        hh=float(recent.high.max())>float(prior.high.max())
        hl=float(recent.low.min())>float(prior.low.min())
        lh=float(recent.high.max())<float(prior.high.max())
        ll=float(recent.low.min())<float(prior.low.min())
        structure="BULL" if hh and hl else "BEAR" if lh and ll else "MIXED"
        aligned=structure==("BULL" if side==Side.LONG else "BEAR")
        opposed=structure==("BEAR" if side==Side.LONG else "BULL")
        ema_ok=close>ema20 if side==Side.LONG else close<ema20
        score=70.0+(10 if aligned else -10 if opposed else -3)+(5 if ema_ok else -5)
        score += 8 if adx>=25 else 5 if adx>=18 else 1 if adx>=14 else -8
        prev=float(d.adx14.iloc[-2]) if pd.notna(d.adx14.iloc[-2]) else adx
        score += 2 if adx>=prev else -2
        score=max(0.0,min(100.0,score))
        reason=f"15M Q={score:.0f}/100 (min {self.CONTEXT_QUALITY_MIN:.0f}) | Structure={structure} | Close {'>' if close>ema20 else '<='} EMA20 | ADX14={adx:.1f}"
        return ContextView(score,adx,chop,ema20,structure,reason)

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

    def generate_entry(self, df4h, df1h, df15, df5, has_open_position=False):
        if has_open_position or not self._entry_schedule_open(): return None
        bias=self._bias1h(df1h); trigger=self._trigger5(df5,bias.side)
        if not trigger.ready or trigger.side is None: return None
        context=self._context15(df15,trigger.side)
        if context.score<self.CONTEXT_QUALITY_MIN: return None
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

    def entry_status(self, df4h, df1h, df15, df5):
        bias=self._bias1h(df1h); trigger=self._trigger5(df5,bias.side)
        context=self._context15(df15,bias.side) if bias.side is not None else None
        schedule="24/7 PAPER" if bool(getattr(self.cfg,"paper",False)) else "24/5 LIVE"
        direction=bias.side.value if bias.side is not None else "NEUTRAL"
        context_text=(f"{context.reason} | ENTRY {'PASS' if context.score>=self.CONTEXT_QUALITY_MIN else 'BLOCK'}"
                      if context else "15M Q=— (no 1H bias)")
        return (f"EMA HYBRID BESIGHT V2.6 | 1H={direction} EMA5={bias.ema5:.6g}/EMA9={bias.ema9:.6g} "
                f"RSI14={bias.rsi:.1f}/SMARSI14={bias.smarsi:.1f} | {trigger.reason} | {context_text} | "
                f"SL {self.SL_MIN_PCT*100:.2f}-{self.SL_MAX_PCT*100:.2f}% "
                f"TP1=1.22R trim70% BE+0.15R TP2=1.68R | Schedule={schedule}")
