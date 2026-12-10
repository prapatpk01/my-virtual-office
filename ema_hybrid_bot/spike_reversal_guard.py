"""Reusable spike-reversal analyzer.

Standalone module: depends only on pandas and accepts OHLCV DataFrames.
The analyzer combines three independent confirmations:
1) Trend divergence on 15M (price makes a fresh extreme while RSI fails to confirm).
2) Momentum reversal on 5M (EMA13 reclaim/loss, RSI threshold and MACD histogram turn).
3) Abnormal 15M volume accompanying an ATR-sized spike.

Example:
    from spike_reversal_guard import analyze_spike_reversal
    result = analyze_spike_reversal(df15, df5, "long")
    if result["confirmed"]:
        ...
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class GuardConfig:
    atr_len: int = 14
    divergence_lookback: int = 24
    divergence_min_atr: float = 0.15
    spike_atr_mult: float = 2.0
    volume_lookback: int = 20
    volume_ratio_min: float = 1.5
    momentum_rsi_long: float = 45.0
    momentum_rsi_short: float = 55.0
    require_spike: bool = True


def _rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1 / length, adjust=False, min_periods=length).mean()
    rs = gain / loss.replace(0.0, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def _atr(frame: pd.DataFrame, length: int) -> pd.Series:
    high, low, close = (frame[k].astype(float) for k in ("high", "low", "close"))
    prev = close.shift(1)
    tr = pd.concat([(high - low), (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(length, min_periods=length).mean()


def _trend_divergence(frame: pd.DataFrame, side: str, lookback: int, min_move: float) -> tuple[bool, str]:
    if frame is None or len(frame) < max(lookback + 16, 40):
        return False, "trend-divergence warmup"
    d = frame.tail(lookback + 16)
    rsi = _rsi(d["close"])
    recent = d.tail(lookback)
    recent_rsi = rsi.tail(lookback)
    half = max(4, lookback // 2)
    old, new = recent.iloc[:-half], recent.iloc[-half:]
    old_rsi, new_rsi = recent_rsi.iloc[:-half], recent_rsi.iloc[-half:]
    # For a LONG position, look for bearish divergence (higher price high,
    # weaker RSI). For a SHORT position, look for bullish divergence.
    if side == "long":
        price_extends = float(new["high"].max()) > float(old["high"].max()) + min_move
        rsi_fails = float(new_rsi.max()) < float(old_rsi.max())
        ok = price_extends and rsi_fails
        return ok, f"bearish divergence={'YES' if ok else 'NO'}"
    price_extends = float(new["low"].min()) < float(old["low"].min()) - min_move
    rsi_fails = float(new_rsi.min()) > float(old_rsi.min())
    ok = price_extends and rsi_fails
    return ok, f"bullish divergence={'YES' if ok else 'NO'}"


def _momentum_reversal(frame: pd.DataFrame, side: str, cfg: GuardConfig) -> tuple[bool, str]:
    if frame is None or len(frame) < 60:
        return False, "momentum warmup"
    close = frame["close"].astype(float)
    ema13 = close.ewm(span=13, adjust=False).mean()
    rsi = _rsi(close)
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    if side == "long":
        ok = (close.iloc[-1] < ema13.iloc[-1] and close.iloc[-2] < ema13.iloc[-2]
              and rsi.iloc[-1] < cfg.momentum_rsi_long and hist.iloc[-1] < hist.iloc[-2] < 0)
    else:
        ok = (close.iloc[-1] > ema13.iloc[-1] and close.iloc[-2] > ema13.iloc[-2]
              and rsi.iloc[-1] > cfg.momentum_rsi_short and hist.iloc[-1] > hist.iloc[-2] > 0)
    return bool(ok), f"momentum={'REVERSAL' if ok else 'not-confirmed'} RSI={float(rsi.iloc[-1]):.1f}"


def _spike_volume(frame: pd.DataFrame, cfg: GuardConfig) -> tuple[bool, str]:
    if frame is None or len(frame) < max(cfg.volume_lookback + 2, cfg.atr_len + 2):
        return False, "spike/volume warmup"
    atr = _atr(frame, cfg.atr_len)
    row = frame.iloc[-1]
    candle_range = max(float(row["high"]) - float(row["low"]), 1e-12)
    atr_now = float(atr.iloc[-1]) if pd.notna(atr.iloc[-1]) else 0.0
    baseline = float(frame["volume"].astype(float).rolling(cfg.volume_lookback).mean().shift(1).iloc[-1])
    if atr_now <= 0 or baseline <= 0:
        return False, "spike/volume baseline unavailable"
    range_atr = candle_range / atr_now
    volume_ratio = float(row["volume"]) / baseline
    spike = range_atr >= cfg.spike_atr_mult
    volume_ok = volume_ratio >= cfg.volume_ratio_min
    return bool(spike and volume_ok), f"spike={range_atr:.2f}ATR volume={volume_ratio:.2f}x"


def analyze_spike_reversal(
    frame15: pd.DataFrame,
    frame5: pd.DataFrame,
    side: str,
    config: GuardConfig | None = None,
) -> dict[str, Any]:
    """Analyze reversal against an open/intended side ('long' or 'short')."""
    cfg = config or GuardConfig()
    side = str(getattr(side, "value", side)).lower()
    if side not in {"long", "short"}:
        raise ValueError("side must be 'long' or 'short'")
    atr = _atr(frame15, cfg.atr_len) if frame15 is not None and len(frame15) else pd.Series(dtype=float)
    atr_now = float(atr.iloc[-1]) if len(atr) and pd.notna(atr.iloc[-1]) else 0.0
    divergence, div_detail = _trend_divergence(frame15, side, cfg.divergence_lookback, cfg.divergence_min_atr * max(atr_now, 1e-12))
    momentum, mom_detail = _momentum_reversal(frame5, side, cfg)
    spike_volume, vol_detail = _spike_volume(frame15, cfg)
    confirmed = divergence and momentum and spike_volume
    return {
        "confirmed": bool(confirmed),
        "trend_divergence": bool(divergence),
        "momentum": bool(momentum),
        "spike_volume": bool(spike_volume),
        "side": side,
        "detail": f"{div_detail} | {mom_detail} | {vol_detail}",
    }
