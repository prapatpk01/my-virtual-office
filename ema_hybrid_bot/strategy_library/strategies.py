"""Closed-candle research-only strategies. No exchange or execution dependencies."""
import numpy as np
import pandas as pd
from .models import StrategySignal
from .indicators import hma

def _ready(df, minimum=40):
    return isinstance(df, pd.DataFrame) and len(df) >= minimum and all(c in df.columns for c in ("open","high","low","close","volume"))
def _ts(df):
    x=df.index[-1]
    return x.isoformat() if hasattr(x,"isoformat") else str(x)

def hull_trend(symbol, df5, df1h):
    if not _ready(df1h,70) or not _ready(df5,35): return None
    c=df1h.close.astype(float); fast,slow=hma(c,16),hma(c,32)
    if pd.isna(fast.iloc[-2]) or pd.isna(slow.iloc[-2]): return None
    slope=float(fast.iloc[-1]-fast.iloc[-2])
    side="LONG" if fast.iloc[-1]>slow.iloc[-1] and slope>0 else "SHORT" if fast.iloc[-1]<slow.iloc[-1] and slope<0 else None
    if not side: return None
    return StrategySignal("HULL_TREND",symbol,"1h+5m",side,65.0,_ts(df5),float(df5.close.iloc[-1]),f"HMA16 {'>' if side=='LONG' else '<'} HMA32; slope={slope:.8g}; closed candles only")

def liquidity_sweep(symbol, df5, df15):
    if not _ready(df5,35): return None
    prior=df5.iloc[-21:-1]
    if len(prior)<20: return None
    lo,hi=float(prior.low.min()),float(prior.high.max()); last=df5.iloc[-1]
    rng=max(float(last.high)-float(last.low),1e-12); close_pos=(float(last.close)-float(last.low))/rng
    if float(last.low)<lo and float(last.close)>lo and close_pos>=0.60: side,level="LONG",lo
    elif float(last.high)>hi and float(last.close)<hi and close_pos<=0.40: side,level="SHORT",hi
    else: return None
    return StrategySignal("LIQUIDITY_SWEEP",symbol,"5m",side,72.0,_ts(df5),float(last.close),f"Sweep and close back inside prior 20-bar range; level={level:.8g}",reference_level=level)

def cvd_divergence(symbol, df5, df15):
    if not _ready(df5,50): return None
    if "taker_buy_base_volume" in df5.columns:
        buy=df5.taker_buy_base_volume.astype(float).fillna(0).clip(lower=0)
        sell=(df5.volume.astype(float)-buy).clip(lower=0); cvd=(buy-sell).cumsum(); quality="TRUE_AGGRESSOR_VOLUME"
    elif "cvd" in df5.columns:
        cvd=df5.cvd.astype(float); quality="PROVIDER_CVD"
    else: return None
    def pivots(series, low=True):
        vals=series.astype(float).to_numpy(); out=[]
        for i in range(2,len(vals)-2):
            w=vals[i-2:i+3]
            if np.isfinite(vals[i]) and ((vals[i]<=np.min(w)) if low else (vals[i]>=np.max(w))): out.append(i)
        return out
    lows,highs=pivots(df5.low,True),pivots(df5.high,False)
    cvd_lows,cvd_highs=pivots(cvd,True),pivots(cvd,False)
    if len(lows)>=2 and len(cvd_lows)>=2:
        p1,p2=lows[-2:]; v1,v2=cvd_lows[-2:]
        if abs(v1-p1)<=4 and abs(v2-p2)<=4 and df5.low.iloc[p2]<df5.low.iloc[p1] and cvd.iloc[v2]>cvd.iloc[v1] and len(df5)-1-p2<=3:
            return StrategySignal("CVD_DIVERGENCE",symbol,"5m","LONG",70.0,_ts(df5),float(df5.close.iloc[-1]),"Price lower-low / CVD higher-low; confirmed pivots",quality)
    if len(highs)>=2 and len(cvd_highs)>=2:
        p1,p2=highs[-2:]; v1,v2=cvd_highs[-2:]
        if abs(v1-p1)<=4 and abs(v2-p2)<=4 and df5.high.iloc[p2]>df5.high.iloc[p1] and cvd.iloc[v2]<cvd.iloc[v1] and len(df5)-1-p2<=3:
            return StrategySignal("CVD_DIVERGENCE",symbol,"5m","SHORT",70.0,_ts(df5),float(df5.close.iloc[-1]),"Price higher-high / CVD lower-high; confirmed pivots",quality)
    return None

def vwap_reversion(symbol, df5, df15):
    if not _ready(df5,50): return None
    d=df5.copy(); idx=pd.to_datetime(d.index,utc=True,errors="coerce")
    if idx.isna().any(): return None
    typical=(d.high.astype(float)+d.low.astype(float)+d.close.astype(float))/3; vol=d.volume.astype(float).clip(lower=0)
    day=idx.date; vwap=(typical*vol).groupby(day).cumsum()/vol.groupby(day).cumsum().replace(0,np.nan)
    dev=typical-vwap; sd=dev.groupby(day).transform(lambda x:x.expanding(min_periods=20).std())
    upper,lower=vwap+2*sd,vwap-2*sd
    if pd.isna(lower.iloc[-2]) or pd.isna(upper.iloc[-2]): return None
    prev,last=d.iloc[-2],d.iloc[-1]
    if float(prev.close)<float(lower.iloc[-2]) and float(last.close)>float(lower.iloc[-1]): side="LONG"
    elif float(prev.close)>float(upper.iloc[-2]) and float(last.close)<float(upper.iloc[-1]): side="SHORT"
    else: return None
    return StrategySignal("VWAP_REVERSION",symbol,"5m",side,62.0,_ts(d),float(last.close),f"Close re-entered 2σ session VWAP band; VWAP={float(vwap.iloc[-1]):.8g}; standalone mean-reversion setup")
