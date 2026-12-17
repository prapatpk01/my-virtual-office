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

    def _ma(self, df5):
        # Fresh 5M EMA8/13 cross; 1H ADX/CHOP is context quality only.
        if not self._closed(df5, 30):
            return None
        d1 = getattr(self, "_df1h", None)
        if not self._closed(d1, 40):
            return None
        fast = self._ema(df5.close.astype(float), 8)
        slow = self._ema(df5.close.astype(float), 13)
        side = ("long" if fast.iloc[-2] <= slow.iloc[-2] and fast.iloc[-1] > slow.iloc[-1]
                else "short" if fast.iloc[-2] >= slow.iloc[-2] and fast.iloc[-1] < slow.iloc[-1]
                else None)
        if side is None:
            return None
        # 1H direction: WMA8/15 + RSI14/SMARSI14, evaluated on closed candles.
        close1h = d1.close.astype(float)
        wma8, wma15 = self._wma(close1h, 8), self._wma(close1h, 15)
        rsi1h = self._rsi(close1h, 14)
        smarsi1h = rsi1h.rolling(14, min_periods=14).mean()
        vals = (wma8.iloc[-1], wma15.iloc[-1], rsi1h.iloc[-1], smarsi1h.iloc[-1])
        if not all(pd.notna(x) for x in vals):
            return None
        w8, w15, rv, rm = map(float, vals)
        direction_ok = (w8 > w15 and rv > rm) if side == "long" else (w8 < w15 and rv < rm)
        if not direction_ok:
            return None
        adx, _, _, chop, _ = self._adx_chop(d1, 14)
        adx_now, chop_now = float(adx.iloc[-1]), float(chop.iloc[-1])
        if not (pd.notna(adx_now) and pd.notna(chop_now) and adx_now > 18 and chop_now < 58):
            return None
        key = ("MA_CROSS", str(df5.index[-1]))
        if self.last_cross.get("MA_CROSS") == key:
            return None
        self.last_cross["MA_CROSS"] = key
        return self._structural_signal(df5, side, "MA_CROSS",
            f"Fresh 5M EMA8/13 cross | 1H WMA8/15={w8:.6g}/{w15:.6g} RSI14/SMARSI14={rv:.1f}/{rm:.1f} | ADX={adx_now:.1f}>18 CHOP={chop_now:.1f}<58 PASS")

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
        """Explain SMC_ICT's sequential gates without consuming or changing signals."""
        try:
            if not all(self.smc._valid(x, 35) for x in (daily, df4h, df1h, df15, df5)):
                return "SMC_ICT WARMUP: insufficient D/4H/1H/15M/5M candles"
            d = self.smc._structure(daily)
            h = self.smc._structure(df4h)
            if not d:
                return "SMC_ICT BLOCK: Daily structure/BOS not confirmed"
            if not h:
                return f"SMC_ICT BLOCK: 4H structure/BOS not confirmed | Daily={d['side'].upper()}"
            if d["side"] != h["side"]:
                return f"SMC_ICT BLOCK: D/4H bias conflict | D={d['side'].upper()} 4H={h['side'].upper()}"
            side = d["side"]
            lo, hi = h["range_low"], h["range_high"]
            mid = (lo + hi) / 2.0
            px = float(df5.close.iloc[-1])
            location = "DISCOUNT" if px < mid else "PREMIUM" if px > mid else "MID"
            if (side == "long" and px >= mid) or (side == "short" and px <= mid):
                return f"SMC_ICT {side.upper()} | D+4H BOS PASS | 4H {location} BLOCK (needs {'DISCOUNT' if side == 'long' else 'PREMIUM'})"
            poi = self.smc._poi(df1h, df15, side)
            if poi is None:
                return f"SMC_ICT {side.upper()} | D+4H BOS PASS | 4H {location} PASS | POI OB/FVG NOT FOUND"
            _, tf_name, poi_name, poi_low, poi_high = poi
            atr = self.smc._atr(df5, self.smc.atr_len)
            if atr <= 0:
                return f"SMC_ICT {side.upper()} | D+4H BOS PASS | {tf_name} {poi_name} FOUND | 5M ATR INVALID"
            if min(abs(px-poi_low), abs(px-poi_high)) > 2.5*atr:
                return f"SMC_ICT {side.upper()} | D+4H BOS PASS | {tf_name} {poi_name} FOUND [{poi_low:.8g}-{poi_high:.8g}] | PRICE TOO FAR (>2.5 ATR)"
            if not (poi_low <= px <= poi_high):
                return f"SMC_ICT {side.upper()} | D+4H BOS PASS | {tf_name} {poi_name} FOUND [{poi_low:.8g}-{poi_high:.8g}] | WAIT PRICE IN POI"
            trigger = self.smc._sweep_and_mss(df5, df1m, side, daily.iloc[:-1])
            if trigger is None:
                return f"SMC_ICT {side.upper()} | D+4H BOS PASS | 4H {location} PASS | POI={tf_name} {poi_name} IN ZONE | WAIT LIQUIDITY SWEEP + MSS (5M/1M)"
            extreme, trigger_name = trigger
            impulse_end = float((df1m if self.smc._valid(df1m, 20) else df5).close.iloc[-1])
            impulse = abs(impulse_end-extreme)
            if impulse <= 0:
                return f"SMC_ICT {side.upper()} | SWEEP+MSS PASS | OTE INVALID"
            retrace=(self.smc.ote_low+self.smc.ote_high)/2.0
            entry=impulse_end-impulse*retrace if side=="long" else impulse_end+impulse*retrace
            entry=min(max(entry,poi_low),poi_high)
            return (f"SMC_ICT {side.upper()} | D+4H BOS PASS | 4H {location} PASS | "
                    f"POI={tf_name} {poi_name} PASS [{poi_low:.8g}-{poi_high:.8g}] | "
                    f"{trigger_name} PASS | OTE LIMIT={entry:.8g} READY")
        except Exception as exc:
            return f"SMC_ICT DIAGNOSTIC ERROR ({str(exc)[:80]})"

    def status_text(self, df4h, df1h, df5, daily=None, df15=None, df1m=None):
        """Read-only per-engine diagnostics. Does not consume cross keys or create orders."""
        smc_text = self._smc_status(daily, df4h, df1h, df15, df5, df1m)
        try:
            fast, slow = self._ema(df5.close.astype(float), 8), self._ema(df5.close.astype(float), 13)
            side = "LONG" if fast.iloc[-2] <= slow.iloc[-2] and fast.iloc[-1] > slow.iloc[-1] else "SHORT" if fast.iloc[-2] >= slow.iloc[-2] and fast.iloc[-1] < slow.iloc[-1] else "NEUTRAL"
            adx, _, _, chop, _ = self._adx_chop(df1h, 14)
            a, ch = float(adx.iloc[-1]), float(chop.iloc[-1])
            c1 = df1h.close.astype(float)
            w8, w15 = self._wma(c1, 8).iloc[-1], self._wma(c1, 15).iloc[-1]
            r = self._rsi(c1, 14)
            rv, rm = r.iloc[-1], r.rolling(14, min_periods=14).mean().iloc[-1]
            dir_side = "LONG" if pd.notna(w8) and pd.notna(w15) and pd.notna(rv) and pd.notna(rm) and w8>w15 and rv>rm else "SHORT" if pd.notna(w8) and pd.notna(w15) and pd.notna(rv) and pd.notna(rm) and w8<w15 and rv<rm else "NEUTRAL"
            direction_ok = side == dir_side
            adx_ok = a > 18
            chop_ok = ch < 58
            quality = "PASS" if direction_ok and adx_ok and chop_ok else "BLOCK"
            cross_state = "FRESH CROSS" if side != "NEUTRAL" else "WAIT FRESH CROSS"
            entry_state = "READY TO TRIGGER" if side != "NEUTRAL" and direction_ok and adx_ok and chop_ok else "NO ENTRY"
            ma_text = (
                f"MA_CROSS: 5M EMA8/13={cross_state} side={side} | "
                f"1H WMA8/15={float(w8):.6g}/{float(w15):.6g} RSI14/SMARSI14={float(rv):.1f}/{float(rm):.1f} DIR={dir_side} {'PASS' if direction_ok else 'BLOCK'} | "
                f"ADX14={a:.1f} {'PASS(>18)' if adx_ok else 'BLOCK(<=18)'} | "
                f"CHOP14={ch:.1f} {'PASS(<58)' if chop_ok else 'BLOCK(>=58)'} | "
                f"QUALITY={quality} | {entry_state}"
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
        for engine, fn in (("MA_CROSS", lambda: self._ma(df5)),):
            sig = fn()
            if sig is not None:
                self.last_selected = engine
                self.strategy.last_engine_status = {"selected": engine, "order_type": "MARKET"}
                return sig
        return None
