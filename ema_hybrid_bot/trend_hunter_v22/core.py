"""Internal indicator/risk helpers for Trend Hunter V2.2."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from math import isfinite
from typing import Literal, Sequence

Side = Literal["LONG", "SHORT", "FLAT"]
Engine = Literal["TREND", "BREAKOUT", "PULLBACK"]


@dataclass(frozen=True)
class Candle:
    ts: int  # UTC Unix seconds, close timestamp
    open: float
    high: float
    low: float
    close: float


@dataclass(frozen=True)
class Config:
    fast: int = 9
    exit_ema: int = 30
    signal: int = 50
    context_fast: int = 21
    context_slow: int = 55
    adx_period: int = 14
    adx_min: float = 18.0
    atr_period: int = 14
    box_length: int = 20
    box_max_atr: float = 3.5
    swing: int = 5
    bos_valid: int = 12
    crossover_window: int = 6
    cooldown_bars: int = 3
    min_breakout_body_atr: float = 0.35
    sl_atr: float = 1.8
    tp1_r: float = 1.22
    tp2_r: float = 1.68
    tp1_fraction: float = 0.70
    be_r: float = 0.15
    enable_trend: bool = True
    enable_breakout: bool = True
    enable_pullback: bool = True
    ema_exit_enabled: bool = False  # optional advisory exit, not execution

    def __post_init__(self):
        if not 0 < self.fast < self.exit_ema < self.signal:
            raise ValueError("Expected fast < exit_ema < signal")
        if not 0 < self.context_fast < self.context_slow:
            raise ValueError("Expected context_fast < context_slow")
        if min(self.adx_period, self.atr_period, self.swing, self.bos_valid) < 1:
            raise ValueError("Indicator periods must be positive")
        if self.box_length < 5 or min(self.crossover_window, self.cooldown_bars) < 0:
            raise ValueError("Invalid lookback/cooldown")
        vals = (self.adx_min, self.box_max_atr, self.min_breakout_body_atr,
                self.sl_atr, self.tp1_r, self.tp2_r, self.tp1_fraction, self.be_r)
        if not all(isfinite(x) for x in vals):
            raise ValueError("Parameters must be finite")
        if not 0 <= self.adx_min <= 100 or self.box_max_atr <= 0 or self.min_breakout_body_atr < 0:
            raise ValueError("Invalid filters")
        if not (self.sl_atr > 0 and 0 < self.tp1_r < self.tp2_r
                and 0 < self.tp1_fraction < 1 and 0 <= self.be_r < self.tp1_r):
            raise ValueError("Invalid illustrative risk levels")


@dataclass(frozen=True)
class Levels:
    entry_reference: float
    stop: float
    tp1: float
    tp2: float
    after_tp1_stop: float
    tp1_fraction: float
    runner_fraction: float


@dataclass(frozen=True)
class Decision:
    ts: int | None
    action: Literal["WAIT", "ENTER", "HOLD", "EXIT_SIGNAL"]
    side: Side = "FLAT"
    engine: Engine | None = None
    reason: str = ""
    levels: Levels | None = None
    diagnostics: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _validate(bars: Sequence[Candle], step: int) -> None:
    prev = None
    for b in bars:
        if not isinstance(b.ts, int) or b.ts <= 0 or b.ts % step:
            raise ValueError("Expected aligned UTC candle CLOSE timestamps")
        if prev is not None and b.ts <= prev:
            raise ValueError("Candles must be sorted and unique")
        if not all(isfinite(x) and x > 0 for x in (b.open,b.high,b.low,b.close)):
            raise ValueError("OHLC must be finite and positive")
        if b.high < max(b.open,b.low,b.close) or b.low > min(b.open,b.high,b.close):
            raise ValueError("Invalid OHLC envelope")
        prev = b.ts


def _ema(xs: Sequence[float], n: int) -> list[float]:
    out = [xs[0]]
    a = 2 / (n + 1)
    for x in xs[1:]:
        out.append(a*x + (1-a)*out[-1])
    return out


def _rma(xs: Sequence[float | None], n: int) -> list[float | None]:
    """Wilder smoothing with SMA seed; skips leading missing values."""
    out, seed = [], []
    last = None
    for x in xs:
        if x is None:
            out.append(None)
        elif last is None:
            seed.append(x)
            if len(seed) == n:
                last = sum(seed)/n
            out.append(last)
        else:
            last = (last*(n-1)+x)/n
            out.append(last)
    return out


def _atr_adx(bars: Sequence[Candle], cfg: Config):
    tr, plus, minus = [bars[0].high-bars[0].low], [None], [None]
    for p,b in zip(bars,bars[1:]):
        tr.append(max(b.high-b.low, abs(b.high-p.close), abs(b.low-p.close)))
        up, dn = b.high-p.high, p.low-b.low
        plus.append(up if up > max(dn,0) else 0.0)
        minus.append(dn if dn > max(up,0) else 0.0)
    atr = _rma(tr,cfg.atr_period)
    # Match directional movement and TR sampling from the second candle.
    tr_dmi = _rma([None]+tr[1:],cfg.adx_period)
    pdm, mdm = _rma(plus,cfg.adx_period), _rma(minus,cfg.adx_period)
    dx = []
    for t,p,m in zip(tr_dmi,pdm,mdm):
        if t is None or p is None or m is None:
            dx.append(None)
        else:
            dx.append(100*abs(p-m)/(p+m) if t>0 and p+m>0 else 0.0)
    return atr,_rma(dx,cfg.adx_period)


def _cross(a,b,i,d):
    return (a[i-1] <= b[i-1] and a[i] > b[i]) if d==1 else (
        a[i-1] >= b[i-1] and a[i] < b[i])


def _structure(bars: Sequence[Candle], swing: int):
    """Confirm pivots only after 'swing' right-hand candles; consume on close break."""
    hi = lo = None
    direction, last = 0, None
    events = [0]*len(bars)
    for i,b in enumerate(bars):
        if i >= 2*swing:
            j = i-swing
            p = bars[j]
            peers = list(bars[j-swing:j])+list(bars[j+1:i+1])
            if all(p.high > x.high for x in peers):
                hi = p.high
            if all(p.low < x.low for x in peers):
                lo = p.low
        if hi is not None and b.close > hi:
            direction, last, hi = 1,i,None
            events[i] = 1
        elif lo is not None and b.close < lo:
            direction, last, lo = -1,i,None
            events[i] = -1
    return direction,last,events


def _choose(cfg: Config, trend: bool, breakout: bool, pullback: bool) -> Engine | None:
    # A single entry even when engines overlap; keep all candidates in diagnostics.
    if cfg.enable_breakout and breakout:
        return "BREAKOUT"
    if cfg.enable_trend and trend:
        return "TREND"
    if cfg.enable_pullback and pullback:
        return "PULLBACK"
    return None


def _levels(price: float, atr: float, d: int, cfg: Config) -> Levels:
    risk = cfg.sl_atr*atr
    return Levels(price, price-d*risk, price+d*risk*cfg.tp1_r,
                  price+d*risk*cfg.tp2_r,price+d*risk*cfg.be_r,
                  cfg.tp1_fraction,1-cfg.tp1_fraction)

