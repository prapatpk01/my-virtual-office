"""SMC/ICT, MTF_STACK and MA_CROSS engines sharing the common risk manager."""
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
        from strategy import EntrySignal, Trend, SetupType, Side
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
        if not self._closed(df5,80): return None
        short=int(os.getenv("MA_CROSS_SHORT_LEN","9")); long=int(os.getenv("MA_CROSS_LONG_LEN","21"))
        if short<2 or long<=short: return None
        typ=os.getenv("MA_CROSS_TYPE","EMA").upper()
        src=os.getenv("MA_CROSS_SOURCE","close")
        if src not in df5.columns: src="close"
        x=df5[src].astype(float)
        def ma(n):
            if typ=="SMA": return x.rolling(n).mean()
            if typ=="WMA": return x.rolling(n).apply(lambda z: sum((i+1)*v for i,v in enumerate(z))/sum(range(1,n+1)),raw=True)
            if typ=="RMA": return x.ewm(alpha=1/n,adjust=False,min_periods=n).mean()
            if typ=="VWMA": return (x*df5.volume.astype(float)).rolling(n).sum()/df5.volume.astype(float).rolling(n).sum().replace(0,1e-12)
            return self._ema(x,n)
        fast,slow=ma(short),ma(long)
        side="long" if fast.iloc[-2]<=slow.iloc[-2] and fast.iloc[-1]>slow.iloc[-1] else "short" if fast.iloc[-2]>=slow.iloc[-2] and fast.iloc[-1]<slow.iloc[-1] else None
        if side is None: return None
        if os.getenv("MA_CROSS_HTF_FILTER","true").lower() in ("1","true","yes"):
            htf_len=int(os.getenv("MA_CROSS_HTF_EMA_LEN","200"))
            # Closed 1H candle is the HTF confirmation timeframe by default.
            htf=self._ema(self.besight._ema(df5.close,1) if False else df5.close, htf_len)
            # Use 1H closed frame supplied by caller via cached attribute.
            d1=getattr(self,"_df1h",None)
            if d1 is None or len(d1)<htf_len+2: return None
            htf=self._ema(d1.close,htf_len).iloc[-1]
            if (side=="long" and float(d1.close.iloc[-1])<=htf) or (side=="short" and float(d1.close.iloc[-1])>=htf): return None
        key=("MA_CROSS",str(df5.index[-1]))
        if self.last_cross.get("MA_CROSS")==key: return None
        self.last_cross["MA_CROSS"]=key
        return self._structural_signal(df5,side,"MA_CROSS",f"MA Crossover {typ} {short}/{long}")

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
            mode=os.getenv("MA_CROSS_TP_MODE","AUTO").upper()
            tf=os.getenv("MA_CROSS_TF","5m").lower()
            fixed_max=int(os.getenv("MA_CROSS_AUTO_FIXED_MAX_TF_MINUTES","5"))
            tfmins={"1m":1,"3m":3,"5m":5,"15m":15,"30m":30,"1h":60,"4h":240}.get(tf,5)
            mode=("FIXED" if tfmins<=fixed_max else "ATR") if mode=="AUTO" else mode
            risk=abs(entry-sl)
            tp1d=float(os.getenv("MA_CROSS_TP1_DIST","1.0")); tp2d=float(os.getenv("MA_CROSS_TP2_DIST","2.0"))
            d1=tp1d if mode=="FIXED" else atr*tp1d
            d2=tp2d if mode=="FIXED" else atr*tp2d
            if d2<=d1: return None
            tp2=entry+d2 if side=="long" else entry-d2
            if (side=="long" and sl>=entry) or (side=="short" and sl<=entry): return None
            return self._signal(side,entry,sl,tp2,"MA_CROSS",atr,reason+f" | SL pivot/fallback | TP mode={mode} TP1={d1:g} TP2={d2:g}",df5)
        sl=float(df5.low.tail(n).min())-0.25*atr if side=="long" else float(df5.high.tail(n).max())+0.25*atr
        risk=abs(entry-sl); tp2=entry+(1.68*risk if side=="long" else -1.68*risk)
        return self._signal(side,entry,sl,tp2,engine,atr,reason+f" | shared SL structural | TP2=1.68R",df5)

    def status_text(self, df4h, df1h, df5):
        """Read-only diagnostics for the two non-BeSight engines; never consumes cross keys."""
        out = []
        # MTF_STACK diagnostics mirror _mtf gates without changing last_cross.
        try:
            if not all(self._closed(x, 60) for x in (df4h, df1h, df5)):
                out.append("MTF_STACK=WAIT (need >=60 closed candles on 4H/1H/5M)")
            else:
                h4 = df4h.close.astype(float)
                ema200 = float(self._ema(h4, 200).iloc[-1])
                c4 = float(h4.iloc[-1])
                side = "LONG" if c4 > ema200 else "SHORT" if c4 < ema200 else "NEUTRAL"
                adx, pdi, mdi, chop, _ = self._adx_chop(df1h)
                rsi = self._rsi(df1h.close)
                rsima = rsi.rolling(14, min_periods=14).mean()
                a, ch, rv, rm = [float(x.iloc[-1]) for x in (adx, chop, rsi, rsima)]
                aligned = float(pdi.iloc[-1]) > float(mdi.iloc[-1]) if side == "LONG" else float(mdi.iloc[-1]) > float(pdi.iloc[-1])
                r_ok = (rv > rm and 38 < rv < 72) if side == "LONG" else (rv < rm and 28 < rv < 62)
                f, s = self._ema(df5.close, 8), self._ema(df5.close, 13)
                cross = (f.iloc[-2] <= s.iloc[-2] and f.iloc[-1] > s.iloc[-1]) if side == "LONG" else (f.iloc[-2] >= s.iloc[-2] and f.iloc[-1] < s.iloc[-1]) if side == "SHORT" else False
                failed = []
                if side == "NEUTRAL": failed.append("4H EMA200")
                if a < 18: failed.append("ADX<18")
                if ch > 55: failed.append("CHOP>55")
                if not aligned: failed.append("DI")
                if not r_ok: failed.append("RSI")
                if not cross: failed.append("no fresh 5M EMA8/13 cross")
                out.append(f"MTF_STACK={side} | 4H close/EMA200={c4:.6g}/{ema200:.6g} | 1H ADX={a:.1f} DI={'+' if aligned else '-'} CHOP={ch:.1f} RSI={rv:.1f}/{rm:.1f} | 5M EMA8/13={'CROSS' if cross else 'WAIT'} | {'READY' if not failed else 'BLOCK: '+', '.join(failed)}")
        except Exception as exc:
            out.append(f"MTF_STACK=ERROR ({str(exc)[:90]})")

        # MA_CROSS diagnostics use the configured MA calculation, but do not consume a cross.
        try:
            short = int(os.getenv("MA_CROSS_SHORT_LEN", "9"))
            long = int(os.getenv("MA_CROSS_LONG_LEN", "21"))
            typ = os.getenv("MA_CROSS_TYPE", "EMA").upper()
            src = os.getenv("MA_CROSS_SOURCE", "close")
            if not self._closed(df5, max(80, long + 2)):
                out.append(f"MA_CROSS=WAIT (need >= {max(80, long + 2)} closed 5M candles)")
            elif short < 2 or long <= short:
                out.append(f"MA_CROSS=CONFIG ERROR ({typ} {short}/{long})")
            else:
                x = (df5[src] if src in df5.columns else df5.close).astype(float)
                def ma(n):
                    if typ == "SMA": return x.rolling(n).mean()
                    if typ == "WMA": return x.rolling(n).apply(lambda z: sum((i+1)*v for i,v in enumerate(z))/sum(range(1,n+1)), raw=True)
                    if typ == "RMA": return x.ewm(alpha=1/n, adjust=False, min_periods=n).mean()
                    if typ == "VWMA": return (x*df5.volume.astype(float)).rolling(n).sum()/df5.volume.astype(float).rolling(n).sum().replace(0, 1e-12)
                    return self._ema(x, n)
                fast, slow = ma(short), ma(long)
                side = "LONG" if fast.iloc[-2] <= slow.iloc[-2] and fast.iloc[-1] > slow.iloc[-1] else "SHORT" if fast.iloc[-2] >= slow.iloc[-2] and fast.iloc[-1] < slow.iloc[-1] else "NEUTRAL"
                htf_state = "OFF"
                blocked = False
                if os.getenv("MA_CROSS_HTF_FILTER", "true").lower() in ("1", "true", "yes"):
                    htf_len = int(os.getenv("MA_CROSS_HTF_EMA_LEN", "200"))
                    if df1h is None or len(df1h) < htf_len + 2:
                        htf_state, blocked = f"WAIT {htf_len}x1H", True
                    else:
                        htf = float(self._ema(df1h.close.astype(float), htf_len).iloc[-1])
                        htf_close = float(df1h.close.iloc[-1])
                        htf_state = f"{htf_close:.6g}/EMA{htf_len} { 'PASS' if (side == 'LONG' and htf_close > htf) or (side == 'SHORT' and htf_close < htf) else 'BLOCK' }"
                        blocked = side == "NEUTRAL" or not ((side == "LONG" and htf_close > htf) or (side == "SHORT" and htf_close < htf))
                out.append(f"MA_CROSS={side} | {typ}({short}/{long})={float(fast.iloc[-1]):.6g}/{float(slow.iloc[-1]):.6g} | HTF={htf_state} | {'READY' if side != 'NEUTRAL' and not blocked else 'WAIT/BLOCK'}")
        except Exception as exc:
            out.append(f"MA_CROSS=ERROR ({str(exc)[:90]})")
        return " | ".join(out)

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
        for engine, fn in (("MTF_STACK", lambda: self._mtf(df4h, df1h, df5)),
                           ("MA_CROSS", lambda: self._ma(df5))):
            sig = fn()
            if sig is not None:
                self.last_selected = engine
                self.strategy.last_engine_status = {"selected": engine, "order_type": "MARKET"}
                return sig
        return None
