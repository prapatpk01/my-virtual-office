"""V1 evaluation adapted only for configurable bar intervals."""
from __future__ import annotations
from typing import Sequence
from .core import Config,Candle,Decision,Side,Engine,Levels,_validate,_ema,_atr_adx,_structure,_cross,_choose,_levels
def evaluate(bars15: Sequence[Candle], bars1h: Sequence[Candle], *,
             as_of: int, position: Side = "FLAT",
             last_evaluated_ts: int | None = None,
             last_entry_ts: int | None = None,
             last_exit_ts: int | None = None,
             cfg: Config = Config(), entry_seconds: int = 900, context_seconds: int = 3600) -> Decision:
    """Evaluate only the newest completed 15m bar, using completed 1H context.

    Example host integration (not an exchange adapter):
        result = evaluate(m15, h1, as_of=now_utc_seconds,
                          position=position_side, last_evaluated_ts=last_scan,
                          last_entry_ts=last_entry, last_exit_ts=last_exit)
        print(result.to_dict())
    Store result.ts after processing the decision; update entry/exit timestamps
    only when fills are acknowledged. Use market-specific session and freshness
    checks in the host. Gaps in historical OHLC may represent session closures;
    no synthetic candles are inserted. Input open timestamps must be converted.
    """
    if position not in ("LONG","SHORT","FLAT"):
        raise ValueError("Invalid position")
    if not isinstance(as_of,int) or as_of <= 0:
        raise ValueError("as_of must be UTC Unix seconds")
    _validate(bars15,entry_seconds)
    _validate(bars1h,context_seconds)
    m = [b for b in bars15 if b.ts <= as_of]
    if not m:
        return Decision(None,"WAIT",reason="NO_CLOSED_15M")
    b = m[-1]
    if as_of-b.ts >= entry_seconds:
        return Decision(b.ts,"WAIT",reason="STALE_15M")
    if last_evaluated_ts is not None and b.ts <= last_evaluated_ts:
        return Decision(b.ts,"WAIT",reason="ALREADY_EVALUATED")
    if any(x is not None and x > b.ts for x in (last_entry_ts,last_exit_ts)):
        return Decision(b.ts,"WAIT",reason="STATE_TIMESTAMP_AHEAD")
    h = [x for x in bars1h if x.ts <= b.ts]
    if not h or b.ts-h[-1].ts >= context_seconds:
        return Decision(b.ts,"WAIT",reason="STALE_OR_MISSING_1H")
    need15 = max(3*cfg.signal, 3*cfg.atr_period, 3*cfg.adx_period,
                 cfg.box_length+2, 2*cfg.swing+cfg.bos_valid+2,
                 cfg.crossover_window+2)
    if len(m)<need15 or len(h)<3*cfg.context_slow:
        return Decision(b.ts,"WAIT",reason="WARMUP",
                        diagnostics={"15m_required":need15,"1h_required":3*cfg.context_slow})
    f,e,s = (_ema([x.close for x in m],n) for n in (cfg.fast,cfg.exit_ema,cfg.signal))
    hf,hs = (_ema([x.close for x in h],n) for n in (cfg.context_fast,cfg.context_slow))
    context = 1 if hf[-1]>hs[-1] else -1 if hf[-1]<hs[-1] else 0
    atr_series,adx_series = _atr_adx(m,cfg)
    atr,adx = atr_series[-1],adx_series[-1]
    i = len(m)-1
    box = m[-cfg.box_length-1:-1]
    high,low = max(x.high for x in box),min(x.low for x in box)
    bos_dir,bos_i,events = _structure(m,cfg.swing)
    fresh = bos_i is not None and i-bos_i <= cfg.bos_valid
    compressed = atr is not None and high-low < cfg.box_max_atr*atr
    diag = {"context": "BULLISH" if context==1 else "BEARISH" if context==-1 else "NEUTRAL",
            "context_close_ts":h[-1].ts,"context_ema21":hf[-1],"context_ema55":hs[-1],"ema_fast":f[-1],"ema_exit":e[-1],
            "ema_signal":s[-1],"adx":adx,"atr":atr,"box_high":high,"box_low":low,
            "compressed":compressed,"bos_direction":bos_dir if fresh else 0,
            "bos_event":events[-1]}
    if position != "FLAT":
        d = 1 if position=="LONG" else -1
        exit_cross = _cross(f,e,i,-d)
        diag["ema_exit_cross"] = exit_cross
        action = "EXIT_SIGNAL" if cfg.ema_exit_enabled and exit_cross else "HOLD"
        return Decision(b.ts,action,position,reason="EMA_EXIT" if action=="EXIT_SIGNAL" else "HOST_MANAGES_POSITION",diagnostics=diag)
    if last_exit_ts is not None and sum(x.ts > last_exit_ts for x in m) <= cfg.cooldown_bars:
        return Decision(b.ts,"WAIT",reason="COOLDOWN",diagnostics=diag)
    if atr is None or atr <= 0 or adx is None or adx < cfg.adx_min:
        return Decision(b.ts,"WAIT",reason="LOW_ADX_OR_INVALID_ATR",diagnostics=diag)
    if not context:
        return Decision(b.ts,"WAIT",reason="NEUTRAL_CONTEXT",diagnostics=diag)
    d= context
    side: Side = "LONG" if d==1 else "SHORT"
    aligned = d*(f[-1]-s[-1])>0 and d*(b.close-s[-1])>0
    if not aligned:
        return Decision(b.ts,"WAIT",reason="EMA_DIRECTION_MISMATCH",diagnostics=diag)
    # Trend: crossover is armed for N subsequent bars, not forever.
    arm = next((j for j in range(i,max(0,i-cfg.crossover_window)-1,-1)
                if j>0 and _cross(f,s,j,d)),None)
    arm_ok = arm is not None and (last_entry_ts is None or m[arm].ts>last_entry_ts)
    box_break = b.close>high if d==1 else b.close<low
    # A compressed box blocks crossover unless price actually exits the box.
    trend = arm_ok and (not compressed or box_break)
    candle_impulse = d*(b.close-b.open) >= cfg.min_breakout_body_atr*atr
    breakout = (box_break or events[-1]==d) and candle_impulse
    # Pullback: close back beyond EMA30 with directional candle and EMA stack.
    p=m[-2]
    if d==1:
        touch=b.low<=e[-1] and b.close>e[-1] and b.close>b.open
        new_touch=p.low>e[-2] or p.close<=e[-2]
        stack=f[-1]>e[-1]>s[-1]
    else:
        touch=b.high>=e[-1] and b.close<e[-1] and b.close<b.open
        new_touch=p.high<e[-2] or p.close>=e[-2]
        stack=f[-1]<e[-1]<s[-1]
    pullback=stack and touch and new_touch and not (fresh and bos_dir==-d)
    diag.update({"trend_candidate":trend,"breakout_candidate":breakout,
                 "pullback_candidate":pullback,"armed_cross_ts":m[arm].ts if arm is not None else None})
    engine=_choose(cfg,trend,breakout,pullback)
    if not engine:
        return Decision(b.ts,"WAIT",reason="NO_VALID_TRIGGER",diagnostics=diag)
    levels=_levels(b.close,atr,d,cfg)
    if min(levels.stop,levels.tp1,levels.tp2,levels.after_tp1_stop)<=0:
        return Decision(b.ts,"WAIT",reason="INVALID_REFERENCE_LEVELS",diagnostics=diag)
    return Decision(b.ts,"ENTER",side,engine,"SIGNAL_CONFIRMED",levels,diag)

