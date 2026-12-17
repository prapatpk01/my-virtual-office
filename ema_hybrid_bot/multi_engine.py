"""SMC/ICT and MA_CROSS engines sharing the common risk manager."""
from __future__ import annotations
import math
import os
import pandas as pd

class MultiEngineRouter:
    def __init__(self, strategy):
        self.strategy = strategy
        self.besight = strategy
        self.last_cross = {}
        self.last_selected = None
        from smc_ict import SMCICTPlanner
        self.smc = SMCICTPlanner()


    @staticmethod
    def _ema(s, n):
        return s.astype(float).ewm(span=n, adjust=False).mean()

    @staticmethod
    def _wma(s, n):
        weights = pd.Series(range(1, n + 1), dtype=float)
        denom = float(weights.sum())
        return s.astype(float).rolling(n, min_periods=n).apply(
            lambda x: float((x * weights.to_numpy()).sum() / denom), raw=True
        )

    @classmethod
    def _hma(cls, s, n):
        n = int(n)
        half = max(1, n // 2)
        root = max(1, int(round(math.sqrt(n))))
        return cls._wma(2.0 * cls._wma(s, half) - cls._wma(s, n), root)

    @staticmethod
    def _recent_cross(fast, slow, lookback, direction):
        if direction == "up":
            crossed = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        else:
            crossed = (fast < slow) & (fast.shift(1) >= slow.shift(1))
        return crossed.fillna(False).rolling(int(lookback), min_periods=1).max().astype(bool)

    @staticmethod
    def _rsi(s, n=14):
        d=s.astype(float).diff()
        up=d.clip(lower=0).ewm(alpha=1/n,adjust=False,min_periods=n).mean()
        dn=(-d.clip(upper=0)).ewm(alpha=1/n,adjust=False,min_periods=n).mean()
        return 100-100/(1+up/dn.replace(0,1e-12))

    @staticmethod
    def _adx_chop(d, n=14):
        h,l,c=d.high.astype(float),d.low.astype(float),d.close.astype(float)
        pc=c.shift()
        tr=pd.concat([h-l,(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1)
        up,down=h.diff(),-l.diff()
        atr=tr.ewm(alpha=1/n,adjust=False,min_periods=n).mean()
        pdi=100*up.where((up>down)&(up>0),0).ewm(alpha=1/n,adjust=False,min_periods=n).mean()/atr.replace(0,1e-12)
        mdi=100*down.where((down>up)&(down>0),0).ewm(alpha=1/n,adjust=False,min_periods=n).mean()/atr.replace(0,1e-12)
        dx=100*(pdi-mdi).abs()/(pdi+mdi).replace(0,1e-12)
        adx=dx.ewm(alpha=1/n,adjust=False,min_periods=n).mean()
        chop=100*(tr.rolling(n).sum()/(h.rolling(n).max()-l.rolling(n).min()).replace(0,1e-12)).apply(lambda x: math.log10(max(x,1e-12)))/math.log10(n)
        return adx,pdi,mdi,chop,atr

    @staticmethod
    def _closed(d, minimum=60):
        return d is not None and len(d)>=minimum and {"open","high","low","close"}.issubset(d.columns)

    def _signal(self, side, entry, sl, tp2, tag, atr, reason, df5, score=0):
        # Resolve signal types from this strategy instance: HMA may own sys.modules['strategy'].
        import sys
        strategy_module = sys.modules.get(type(self.strategy).__module__)
        if strategy_module is None:
            raise RuntimeError("EMA Hybrid strategy module is not registered")
        EntrySignal = strategy_module.EntrySignal
        Trend = strategy_module.Trend
        SetupType = strategy_module.SetupType
        Side = strategy_module.Side
        if entry<=0 or atr<=0 or (side=="long" and not (sl<entry<tp2)) or (side=="short" and not (tp2<entry<sl)):
            return None
        s=Side.LONG if side=="long" else Side.SHORT
        trend=Trend.BULL if side=="long" else Trend.BEAR
        risk=abs(entry-sl)
        return EntrySignal(s,float(entry),float(sl),float(tp2),trend,50.0,0.0,50.0,
            SetupType.PULLBACK,f"{tag}|ENGINE_TP2",abs(tp2-entry)/entry,atr,sl,reason)

    def _mtf(self, df4h, df1h, df5):
        if not all(self._closed(x,60) for x in (df4h,df1h,df5)): return None
        h4=df4h.close.astype(float); ema200=self._ema(h4,200).iloc[-1]; c4=h4.iloc[-1]
        if c4>ema200: side="long"
        elif c4<ema200: side="short"
        else: return None
        adx,pdi,mdi,chop,_=self._adx_chop(df1h)
        rsi=self._rsi(df1h.close)
        rsima=rsi.rolling(14,min_periods=14).mean()
        a=float(adx.iloc[-1]); ch=float(chop.iloc[-1]); rv=float(rsi.iloc[-1]); rm=float(rsima.iloc[-1])
        if not all(pd.notna(x) for x in (a,ch,rv,rm)): return None
        aligned=(float(pdi.iloc[-1])>float(mdi.iloc[-1])) if side=="long" else (float(mdi.iloc[-1])>float(pdi.iloc[-1]))
        r_ok=(rv>rm and 38<rv<72) if side=="long" else (rv<rm and 28<rv<62)
        if a<18 or ch>55 or not aligned or not r_ok: return None
        f,s=self._ema(df5.close,8),self._ema(df5.close,13)
        cross=(f.iloc[-2]<=s.iloc[-2] and f.iloc[-1]>s.iloc[-1]) if side=="long" else (f.iloc[-2]>=s.iloc[-2] and f.iloc[-1]<s.iloc[-1])
        if not cross: return None
        key=("MTF_STACK",str(df5.index[-1]))
        if self.last_cross.get("MTF_STACK")==key: return None
        self.last_cross["MTF_STACK"]=key
        return self._structural_signal(df5,side,"MTF_STACK","MTF Stack 4H EMA200 + 1H ADX/DI/CHOP/RSI + 5M EMA8/13 fresh cross")

    def _ma(self, df5, df1h):
        """5M triple-MA cross trigger with 1H RSI/ADX/CHOP quality context; closed candles only."""
        if not self._closed(df5, 60) or not self._closed(df1h, 60):
            return None

        # Entry trigger: 5-minute chart
        close5 = df5.close.astype(float)
        ema5, ema9 = self._ema(close5, 5), self._ema(close5, 9)
        hma16, hma32 = self._hma(close5, 16), self._hma(close5, 32)
        wma10, wma20 = self._wma(close5, 10), self._wma(close5, 20)

        long_stack = (ema5 > ema9) & (hma16 > hma32) & (wma10 > wma20)
        short_stack = (ema5 < ema9) & (hma16 < hma32) & (wma10 < wma20)

        long_crossed = (
            self._recent_cross(ema5, ema9, 6, "up")
            & self._recent_cross(hma16, hma32, 6, "up")
            & self._recent_cross(wma10, wma20, 6, "up")
        )
        short_crossed = (
            self._recent_cross(ema5, ema9, 6, "down")
            & self._recent_cross(hma16, hma32, 6, "down")
            & self._recent_cross(wma10, wma20, 6, "down")
        )

        # Quality context: 1-hour chart. These filters qualify the 5M trigger;
        # they do not generate the entry direction independently.
        rsi1h = self._rsi(df1h.close.astype(float), 14)
        rsi_sma1h = rsi1h.rolling(14, min_periods=14).mean()
        adx1h, _, _, chop1h, _ = self._adx_chop(df1h, 14)

        long_quality = ((rsi1h > rsi_sma1h) & (adx1h > 20) & (chop1h < 58))
        short_quality = ((rsi1h < rsi_sma1h) & (adx1h > 20) & (chop1h < 58))

        long_ok = (long_stack & long_crossed & long_quality.reindex(df5.index, method="ffill")).fillna(False)
        short_ok = (short_stack & short_crossed & short_quality.reindex(df5.index, method="ffill")).fillna(False)

        # First CLOSED 5M bar where the complete setup becomes true.
        long_signal = long_ok & ~long_ok.shift(1, fill_value=False)
        short_signal = short_ok & ~short_ok.shift(1, fill_value=False)
        side = "long" if bool(long_signal.iloc[-1]) else "short" if bool(short_signal.iloc[-1]) else None
        if side is None:
            return None

        bar_key = str(df5.index[-1])
        if self.last_cross.get("MA_CROSS") == bar_key:
            return None
        self.last_cross["MA_CROSS"] = bar_key

        vals = [ema5.iloc[-1], ema9.iloc[-1], hma16.iloc[-1], hma32.iloc[-1],
                wma10.iloc[-1], wma20.iloc[-1], rsi1h.iloc[-1], rsi_sma1h.iloc[-1],
                adx1h.iloc[-1], chop1h.iloc[-1]]
        if not all(pd.notna(v) for v in vals):
            return None
        reason = (
            f"MA_TRIPLE_CROSS_5M|EMA5/9={ema5.iloc[-1]:.6g}/{ema9.iloc[-1]:.6g}|"
            f"HMA16/32={hma16.iloc[-1]:.6g}/{hma32.iloc[-1]:.6g}|"
            f"WMA10/20={wma10.iloc[-1]:.6g}/{wma20.iloc[-1]:.6g}|"
            f"QUALITY_1H|RSI14/SMA14={rsi1h.iloc[-1]:.1f}/{rsi_sma1h.iloc[-1]:.1f}|"
            f"ADX14={adx1h.iloc[-1]:.1f}>20|CHOP14={chop1h.iloc[-1]:.1f}<58|"
            f"CROSS_LOOKBACK=6x5M|CLOSED_BARS_ONLY"
        )
        return self._structural_signal(df5, side, "MA_CROSS", reason)

    def _structural_signal(self, df5, side, engine, reason):
        n=int(os.getenv("MA_CROSS_FALLBACK_LOOKBACK","20")) if engine=="MA_CROSS" else 20
        atr_len=int(os.getenv("MA_CROSS_ATR_LEN","14"))
        _,_,_,_,atr_s=self._adx_chop(df5,atr_len)
        atr=float(atr_s.iloc[-1]); entry=float(df5.close.iloc[-1])
        if not pd.notna(atr) or atr<=0: return None
        if engine=="MA_CROSS":
            left=int(os.getenv("MA_CROSS_SWING_LEFT","3")); right=int(os.getenv("MA_CROSS_SWING_RIGHT","3"))
            # Confirmed pivots only: right-side candles must already have closed.
            lows=[]; highs=[]
            for i in range(max(left,len(df5)-100),len(df5)-right):
                w=df5.iloc[i-left:i+right+1]
                if float(df5.low.iloc[i])<=float(w.low.min()): lows.append(float(df5.low.iloc[i]))
                if float(df5.high.iloc[i])>=float(w.high.max()): highs.append(float(df5.high.iloc[i]))
            buffer=float(os.getenv("MA_CROSS_SL_ATR_BUFFER","0.25"))
            swing=(lows[-1] if side=="long" and lows else highs[-1] if side=="short" and highs else float(df5.low.tail(n).min()) if side=="long" else float(df5.high.tail(n).max()))
            sl=swing-(atr*buffer) if side=="long" else swing+(atr*buffer)
            risk=abs(entry-sl)
            if risk<=0 or (side=="long" and sl>=entry) or (side=="short" and sl<=entry):
                return None
            # MA_CROSS uses the same shared 2-stage R plan as the risk manager:
            # TP1=1.22R (70% trim), TP2=1.68R (remaining 30%).
            # Never use an absolute 2-point/2-ATR TP2 here: it can sit before TP1.
            tp2=entry+(1.68*risk if side=="long" else -1.68*risk)
            return self._signal(
                side,entry,sl,tp2,"MA_CROSS",atr,
                reason+" | SL pivot/fallback | TP1=1.22R TP2=1.68R shared risk plan",df5
            )
        sl=float(df5.low.tail(n).min())-0.25*atr if side=="long" else float(df5.high.tail(n).max())+0.25*atr
        risk=abs(entry-sl); tp2=entry+(1.68*risk if side=="long" else -1.68*risk)
        return self._signal(side,entry,sl,tp2,engine,atr,reason+f" | shared SL structural | TP2=1.68R",df5)

    def _smc_status(self, daily, df4h, df1h, df15, df5, df1m):
        """Diagnostics aligned with the relaxed SMC_ICT planner gates."""
        try:
            if not all(self.smc._valid(x, 35) for x in (df4h, df1h, df15, df5)):
                return "SMC_ICT WARMUP: insufficient 4H/1H/15M/5M candles"
            structure_side = self.smc._structure_bias(df1h)
            h = self.smc._structure(df4h)
            h4_state = f"{h['side'].upper()}_CONTEXT" if h else "RANGE_CONTEXT"
            px = float(df5.close.iloc[-1])
            mid = ((h["range_low"] + h["range_high"]) / 2.0 if h else
                  (float(df4h.low.tail(30).min()) + float(df4h.high.tail(30).max())) / 2.0)
            location = "DISCOUNT" if px < mid else "PREMIUM" if px > mid else "MID"
            atr = self.smc._atr(df5, self.smc.atr_len)
            if atr <= 0:
                return "SMC_ICT BLOCK: 5M ATR invalid"
            day_data = daily  # all fetched frames already contain closed candles
            candidates = ([structure_side, "short" if structure_side == "long" else "long"]
                          if structure_side else
                          ([h["side"], "short" if h["side"] == "long" else "long"] if h else ["long", "short"]))
            side, trigger = None, None
            for candidate in candidates:
                found = self.smc._sweep_and_mss(df5, df1m, candidate, day_data)
                if found is not None:
                    side, trigger = candidate, found
                    break
            if side is None:
                return (f"SMC_ICT STRUCTURE={structure_side.upper() if structure_side else 'MIXED'} | "
                        f"4H={h4_state} | PD={location} CONTEXT ONLY | WAIT SWEEP THEN MSS")
            reversal = structure_side is not None and side != structure_side
            poi = self.smc._poi(df1h, df15, side, px, atr)
            if poi is None:
                return (f"SMC_ICT {side.upper()} | 1H_STRUCTURE={structure_side or 'MIXED'} | "
                        f"4H={h4_state} | FRESH POI NOT FOUND WITHIN 2.0 ATR")
            _, tf_name, poi_name, poi_low, poi_high = poi
            return (f"SMC_ICT {side.upper()} | 1H_STRUCTURE={structure_side or 'MIXED'} | "
                    f"4H={h4_state} CONTEXT | {tf_name} {poi_name} PASS | "
                    f"PD={location} CONTEXT | {trigger[1]} PASS | "
                    f"{'REVERSAL_OVERRIDE' if reversal else 'STRUCTURE_DIRECTION'}")
        except Exception as exc:
            return f"SMC_ICT DIAGNOSTIC ERROR ({str(exc)[:80]})"

    def status_text(self, df4h, df1h, df5, daily=None, df15=None, df1m=None):
        """Read-only diagnostics: SMC context plus MA_CROSS 5M trigger / 1H quality."""
        smc_text = self._smc_status(daily, df4h, df1h, df15, df5, df1m)
        try:
            if not self._closed(df5, 60) or not self._closed(df1h, 60):
                ma_text = "MA_CROSS: WARMUP requires 5M trigger + 1H quality candles"
            else:
                c5 = df5.close.astype(float)
                e5, e9 = self._ema(c5, 5), self._ema(c5, 9)
                h16, h32 = self._hma(c5, 16), self._hma(c5, 32)
                w10, w20 = self._wma(c5, 10), self._wma(c5, 20)
                r = self._rsi(df1h.close.astype(float), 14)
                rs = r.rolling(14, min_periods=14).mean()
                adx_s, _, _, chop_s, _ = self._adx_chop(df1h, 14)
                vals = [e5.iloc[-1], e9.iloc[-1], h16.iloc[-1], h32.iloc[-1],
                        w10.iloc[-1], w20.iloc[-1], r.iloc[-1], rs.iloc[-1],
                        adx_s.iloc[-1], chop_s.iloc[-1]]
                if not all(pd.notna(v) for v in vals):
                    ma_text = "MA_CROSS: WARMUP indicators not ready"
                else:
                    long_stack = e5.iloc[-1] > e9.iloc[-1] and h16.iloc[-1] > h32.iloc[-1] and w10.iloc[-1] > w20.iloc[-1]
                    short_stack = e5.iloc[-1] < e9.iloc[-1] and h16.iloc[-1] < h32.iloc[-1] and w10.iloc[-1] < w20.iloc[-1]
                    bull_x = [self._recent_cross(e5,e9,6,"up").iloc[-1],
                              self._recent_cross(h16,h32,6,"up").iloc[-1],
                              self._recent_cross(w10,w20,6,"up").iloc[-1]]
                    bear_x = [self._recent_cross(e5,e9,6,"down").iloc[-1],
                              self._recent_cross(h16,h32,6,"down").iloc[-1],
                              self._recent_cross(w10,w20,6,"down").iloc[-1]]
                    quality = float(adx_s.iloc[-1]) > 20 and float(chop_s.iloc[-1]) < 58
                    long_ready = long_stack and all(bull_x) and float(r.iloc[-1]) > float(rs.iloc[-1]) and quality
                    short_ready = short_stack and all(bear_x) and float(r.iloc[-1]) < float(rs.iloc[-1]) and quality
                    state = "LONG READY" if long_ready else "SHORT READY" if short_ready else "WAIT"
                    ma_text = (
                        f"MA_CROSS: ENTRY=5M TRIPLE CROSS | EMA5/9={float(e5.iloc[-1]):.6g}/{float(e9.iloc[-1]):.6g} "
                        f"HMA16/32={float(h16.iloc[-1]):.6g}/{float(h32.iloc[-1]):.6g} "
                        f"WMA10/20={float(w10.iloc[-1]):.6g}/{float(w20.iloc[-1]):.6g} | "
                        f"CrossRecent6 L/S={int(all(bull_x))}/{int(all(bear_x))} | "
                        f"QUALITY=1H RSI14/SMA14={float(r.iloc[-1]):.1f}/{float(rs.iloc[-1]):.1f} | "
                        f"ADX14={float(adx_s.iloc[-1]):.1f} {'PASS' if float(adx_s.iloc[-1])>20 else 'BLOCK'} "
                        f"CHOP14={float(chop_s.iloc[-1]):.1f} {'PASS' if float(chop_s.iloc[-1])<58 else 'BLOCK'} | {state}"
                    )
        except Exception as exc:
            ma_text = f"MA_CROSS: DIAGNOSTIC ERROR ({str(exc)[:80]})"
        return f"[SMC_ICT] {smc_text} || [MA_CROSS] {ma_text}"

    def generate(self, df4h, df1h, df15, df5, daily=None, df1m=None):
        self._df1h = df1h
        self.last_selected = None
        self.strategy.last_engine_status = {"selected": None}
        plan = self.smc.build(daily, df4h, df1h, df15, df5, df1m) if daily is not None else None
        if plan is not None:
            sig = self._signal(plan.side, plan.entry, plan.stop, plan.target, "SMC_ICT",
                plan.atr, f"{plan.reason}|POI={plan.poi}|BIAS={plan.bias}", df5)
            if sig is not None:
                self.last_selected = "SMC_ICT"
                self.strategy.last_engine_status = {"selected": "SMC_ICT", "order_type": "LIMIT",
                    "poi": plan.poi, "trigger": plan.trigger}
                return sig
        # MTF_STACK is intentionally disabled. Only SMC_ICT and MA_CROSS are routed.
        for engine, fn in (("MA_CROSS", lambda: self._ma(df5, df1h)),):
            sig = fn()
            if sig is not None:
                self.last_selected = engine
                self.strategy.last_engine_status = {"selected": engine, "order_type": "MARKET"}
                return sig
        return None
