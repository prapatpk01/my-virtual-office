"""Frozen Special K Quality PAPER signal functions (user supplied V2 + tested gates). No order/API calls."""

from __future__ import annotations

from dataclasses import dataclass

import math

import numpy as np

import pandas as pd

from .strategies.base import BaseStrategy

@dataclass
class Config:
    symbol: str = "BTC/USDT:USDT"
    timeframe: str = "1h"
    bars: int = 3000                 # history to load (Special K needs ~1000 bars warm-up)

    # Special K
    signal_len1: int = 100
    signal_len2: int = 100
    fast_len: int = 10
    pivot_len: int = 15
    confirm_window: int = 40

    # Signal Logic
    rsi_len: int = 14
    rsi_smooth: int = 14
    di_len: int = 14
    adx_smooth: int = 14
    chop_len: int = 14
    roc_len: int = 9
    adx_min: float = 18.0
    chop_max: float = 55.0

    # Strategy
    trend_mode: str = "primary"          # primary | confirmed
    entry_mode: str = "hybrid"            # hybrid | signal_logic | sk_timing | either
    allow_long: bool = True
    allow_short: bool = True
    pullback_lookback: int = 3
    pullback_atr_tolerance: float = 0.35  # EMA13 touch zone
    max_extension_atr: float = 0.80      # avoid chasing far from EMA8

    # Exits / risk
    atr_len: int = 14
    stop_atr_mult: float = 1.5
    tp1_r: float = 1.0
    tp2_r: float = 2.0
    tp1_close_frac: float = 0.50         # close 50% at TP1; TP2 closes the remainder
    move_be_after_tp1: bool = True
    exit_on_trend_flip: bool = False
    risk_pct: float = 0.75               # % of equity risked per trade
    max_leverage: float = 20.0
    max_positions: int = 3
    max_portfolio_risk_pct: float = 2.0

    # Backtest costs
    start_equity: float = 10_000.0
    fee_pct: float = 0.05                # per side, % of notional
    slippage_pct: float = 0.02           # on entries / stops, %

    # Exchange (live)
    leverage: int = 20
    margin_mode: str = "isolated"
    pos_mode: str = "net"                # net | long_short

def rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()

def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()

def roc(s: pd.Series, n: int) -> pd.Series:
    return 100.0 * (s / s.shift(n) - 1.0)

def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1
    ).max(axis=1)

def special_k(close: pd.Series) -> pd.Series:
    def w(length, smooth, weight):
        return sma(roc(close, length), smooth) * weight

    short = w(10, 10, 1) + w(15, 10, 2) + w(20, 10, 3) + w(30, 15, 4)
    inter = w(40, 50, 1) + w(65, 65, 2) + w(75, 75, 3) + w(100, 100, 4)
    long_ = w(195, 130, 1) + w(265, 130, 2) + w(390, 130, 3) + w(530, 195, 4)
    return short + inter + long_

def signal_logic(df: pd.DataFrame, c: Config) -> pd.DataFrame:
    """Hybrid entry: momentum continuation OR EMA13 pullback/reclaim.

    Each setup has its own rising-edge trigger, so an already-active momentum
    condition cannot suppress a fresh pullback entry.
    """
    close, high, low = df["close"], df["high"], df["low"]
    ema8 = close.ewm(span=8, adjust=False).mean()
    ema13 = close.ewm(span=13, adjust=False).mean()

    delta = close.diff()
    up = rma(delta.clip(lower=0), c.rsi_len)
    dn = rma((-delta).clip(lower=0), c.rsi_len)
    rs = up / dn.replace(0, np.nan)
    rsi = (100 - 100 / (1 + rs)).where(dn != 0, 100.0)
    rsi_s = sma(rsi, c.rsi_smooth)

    up_move, down_move = high.diff(), -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    tr = true_range(df)
    tr_s = rma(tr, c.di_len)
    plus_di = 100 * rma(plus_dm, c.di_len) / tr_s
    minus_di = 100 * rma(minus_dm, c.di_len) / tr_s
    dsum = (plus_di + minus_di).replace(0, 1.0)
    dx = 100 * (plus_di - minus_di).abs() / dsum
    adx = rma(dx, c.adx_smooth)

    rng = high.rolling(c.chop_len).max() - low.rolling(c.chop_len).min()
    chop_ratio = tr.rolling(c.chop_len).sum() / rng.where(rng > 0)
    chop = 100 * np.log10(chop_ratio) / np.log10(c.chop_len)
    roc_value = roc(close, c.roc_len)
    atr = rma(tr, c.atr_len)

    quality = (adx > c.adx_min) & (chop < c.chop_max)
    long_bias = (ema8 > ema13)
    short_bias = (ema8 < ema13)
    extension = (close - ema8).abs() / atr.replace(0, np.nan)
    not_chasing = extension <= c.max_extension_atr

    # Momentum continuation: at least one momentum confirmation, not all three.
    long_mom = long_bias & quality & ((rsi > rsi_s) | (roc_value > 0)) & not_chasing
    short_mom = short_bias & quality & ((rsi < rsi_s) | (roc_value < 0)) & not_chasing

    # Pullback: price approached EMA13 recently, then reclaimed EMA8 on close.
    tol = c.pullback_atr_tolerance * atr
    near_ema13_long = ((low - ema13).abs() <= tol).rolling(c.pullback_lookback).max().fillna(0).astype(bool)
    near_ema13_short = ((high - ema13).abs() <= tol).rolling(c.pullback_lookback).max().fillna(0).astype(bool)
    reclaim_long = (close > ema8) & (close.shift(1) <= ema8.shift(1))
    reclaim_short = (close < ema8) & (close.shift(1) >= ema8.shift(1))
    long_pb = long_bias & quality & near_ema13_long & reclaim_long & (roc_value > 0)
    short_pb = short_bias & quality & near_ema13_short & reclaim_short & (roc_value < 0)

    # Rising edge independently for each setup, then combine.
    long_mom_fire = long_mom & ~long_mom.shift(1, fill_value=False)
    short_mom_fire = short_mom & ~short_mom.shift(1, fill_value=False)
    long_pb_fire = long_pb & ~long_pb.shift(1, fill_value=False)
    short_pb_fire = short_pb & ~short_pb.shift(1, fill_value=False)
    buy = long_mom_fire | long_pb_fire
    sell = short_mom_fire | short_pb_fire
    return pd.DataFrame({
        "buy_signal": buy,
        "sell_signal": sell,
        "momentum_long": long_mom_fire,
        "momentum_short": short_mom_fire,
        "pullback_long": long_pb_fire,
        "pullback_short": short_pb_fire,
    }, index=df.index)

STYLE="SPECIAL_K_QUALITY"
# Frozen selected reward targets for NEW SOL/XAU positions only.
TP1_R=1.5
TP2_R=2.5
TP1_FRACTION=.5
# Use identical reference indicator values as research; primary mode never uses pivot state.
MIN_H1=924
HISTORY_H1=1600
RULES={"SOL":{"macro":True,"adx":22.,"chop":50.,"cost_r":.20},
       "XAU":{"macro":True,"rvol":1.10,"cost_r":.22}}
def primary_signals(df):
    c=Config()
    kval=special_k(df["close"]);sig=sma(sma(kval,c.signal_len1),c.signal_len2)
    sl=signal_logic(df,c)
    atr=rma(true_range(df),c.atr_len)
    return pd.DataFrame(dict(sk=kval,sk_signal=sig,atr=atr,
        long_entry=(kval>sig)&sl.buy_signal&atr.notna(),
        short_entry=(kval<=sig)&sig.notna()&sl.sell_signal&atr.notna()),index=df.index)
def features(df):
    sig=primary_signals(df)
    o=df.resample("4h",label="left",closed="left")
    f=o.agg({"open":"first","high":"max","low":"min","close":"last","volume":"sum"})
    f=f[o.close.count()==4]
    e20=BaseStrategy.ema(f.close.tolist(),20);e50=BaseStrategy.ema(f.close.tolist(),50)
    macro=pd.Series(np.select([(e20>e50)&(f.close>e20),(e20<e50)&(f.close<e20)],[1,-1],default=0),index=f.index+pd.Timedelta(hours=4))
    # H1 index is candle open; macro uses only 4H blocks finished at its close.
    ix=df.index+pd.Timedelta(hours=1)
    sig["macro"]=macro.reindex(ix,method="ffill").fillna(0).to_numpy()
    sig["rvol"]=df.volume/df.volume.rolling(20).mean().shift(1).replace(0,np.nan)
    u=df.high.diff();d=-df.low.diff()
    pdm=u.where((u>d)&(u>0),0.);mdm=d.where((d>u)&(d>0),0.)
    tr=true_range(df);ts=rma(tr,14);p=100*rma(pdm,14)/ts;m=100*rma(mdm,14)/ts
    sig["adx"]=rma(100*(p-m).abs()/(p+m).replace(0,1),14)
    sig["chop"]=100*np.log10(tr.rolling(14).sum()/(df.high.rolling(14).max()-df.low.rolling(14).min()).replace(0,np.nan))/np.log10(14)
    return sig
def normalized_frame(rows,closed_at):
    # Candle timestamp is open milliseconds; normalize and explicitly exclude forming bars.
    out={}
    for r in rows:
        if hasattr(r,"timestamp"):v=[r.timestamp,r.open,r.high,r.low,r.close,r.volume]
        elif isinstance(r,dict):v=[r[k] for k in ("timestamp","open","high","low","close","volume")]
        else:v=r[:6]
        t,o,h,l,c,vol=map(float,v)
        if t>1e11:t/=1000
        if t%3600 or t+3600>closed_at:continue
        if not all(math.isfinite(i) for i in (t,o,h,l,c,vol)) or min(o,h,l,c)<=0 or h<max(o,c) or l>min(o,c) or vol<0:
            raise ValueError("Invalid SK H1 candle")
        out[int(t)]=(o,h,l,c,vol)
    keys=sorted(out)
    return pd.DataFrame([out[t] for t in keys],columns=["open","high","low","close","volume"],index=pd.to_datetime(keys,unit="s",utc=True))
def diagnose(symbol,rows,closed_at,price,fee=.0006,slip=.0001):
    asset=symbol.split("/")[0].replace("USDT","").upper()
    rules=RULES.get(asset)
    d=dict(status="WAIT",reason="ROUTE_DISABLED",symbol=symbol,bar_id=int(closed_at))
    if not rules:return d
    if not math.isfinite(price) or price<=0:return dict(d,reason="INVALID_PRICE")
    if not all(math.isfinite(x) and 0<=x<=.01 for x in (fee,slip)):return dict(d,reason="INVALID_COST")
    f=normalized_frame(rows,closed_at)
    if len(f)<MIN_H1:return dict(d,reason="SK_WARMUP",bars=len(f),required=MIN_H1)
    if int(f.index[-1].timestamp())+3600!=int(closed_at):return dict(d,reason="STALE_H1",bars=len(f))
    # SOL perpetual should be contiguous. XAU may have scheduled commodity gaps.
    if asset=="SOL" and not (np.diff(f.index.to_numpy(dtype="datetime64[s]").astype("int64"))==3600).all():
        return dict(d,reason="SK_H1_DATA_GAP",bars=len(f))
    r=features(f).iloc[-1]
    vals={k:float(r[k]) if np.isfinite(r[k]) else None for k in ("sk","sk_signal","atr","adx","chop","rvol")}
    d.update(vals,bars=len(f),macro=int(r.macro),side=None)
    if not all(vals[k] is not None for k in ("sk","sk_signal","atr")) or vals["atr"]<=0:return dict(d,reason="SK_WARMUP")
    if bool(r.long_entry)==bool(r.short_entry):return dict(d,reason="WAIT_NEW_H1_TRIGGER")
    sg=1 if r.long_entry else -1;side="LONG" if sg==1 else "SHORT";risk=1.5*vals["atr"]
    cost=2*(fee+slip)*price/risk
    d.update(side=side,cost_r=cost,entry=price,sl=price-sg*risk,tp1=price+sg*TP1_R*risk,tp2=price+sg*TP2_R*risk,tp1_r=TP1_R,tp2_r=TP2_R)
    if int(r.macro)!=sg:return dict(d,reason="4H_BIAS")
    if "rvol" in rules and (vals["rvol"] is None or vals["rvol"]<rules["rvol"]):return dict(d,reason="RVOL_GATE")
    if "adx" in rules and (vals["adx"] is None or vals["adx"]<rules["adx"] or vals["chop"] is None or vals["chop"]>rules["chop"]):return dict(d,reason="ADX_CHOP_GATE")
    if cost>rules["cost_r"]:return dict(d,reason="COST_R_GATE")
    return dict(d,status="CANDIDATE",reason="PASS")
