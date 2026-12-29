"""V2.2 EMA8/13 with mandatory 1H quality, SMC confirmation and per-symbol waves."""
from __future__ import annotations
import math
from dataclasses import replace
import pandas as pd
from adaptive_v2 import AdaptiveV2Router, risk_ok

LIVE_COST_CAP = 0.25
LIVE_MIN_NET_RR = 1.05

def execution_quality(ticker, entry, stop, side, fee_rate, trim=0.7, tp2_r=1.68):
    """Expected weighted TP1+TP2 net reward / full-stop net loss, excluding funding/slippage."""
    try:
        bid, ask = float(ticker["bid"]), float(ticker["ask"])
        risk = abs(entry-stop)
        sign = 1 if side == "long" else -1
        if not all(math.isfinite(v) for v in (bid,ask,entry,stop,fee_rate,trim)) or not (
            0 < bid <= ask and entry > 0 and stop > 0 and sign*(entry-stop)>0
            and 0 <= fee_rate < 1 and 0 <= trim <= 1
        ):
            return None, "SPREAD_UNAVAILABLE"
        spread = ask-bid
        if spread > min(0.001*entry, 0.1*risk):
            return None, "SPREAD_BLOCK"
        weighted_r = trim*1.22+(1-trim)*tp2_r
        target = entry+sign*weighted_r*risk
        gain = weighted_r*risk-fee_rate*(entry+target)
        loss = risk+fee_rate*(entry+stop)
        if tp2_r==2.0:
            # Same spread reserve as live sizing, in addition to fees.
            reserve=max(spread,.0002*entry)
            if (2*fee_rate*max(entry,stop)+reserve)/risk>LIVE_COST_CAP:
                return None,'COST_R'
            gain-=reserve
            loss+=reserve
        net_rr = gain/loss
        return net_rr, "PASS" if net_rr >= (LIVE_MIN_NET_RR if tp2_r==2.0 else 1.0) else "NET_RR_BLOCK"
    except (TypeError, ValueError, KeyError, ZeroDivisionError):
        return None, "SPREAD_UNAVAILABLE"


class AdaptiveV22Router(AdaptiveV2Router):
    def __init__(self, strategy):
        super().__init__(strategy)
        self.states = {}

    def _state(self, m15):
        symbol = str(m15.attrs.get("symbol", "DEFAULT")) if m15 is not None else "DEFAULT"
        return self.states.setdefault(symbol, {})

    def _evaluate(self, h1, m15, state):
        status = {"selected": None, "strategy_version": "V2.2", "arbitration": "WAIT",
                  "smc": "NOT_EVALUATED", "ma_cross": "NEUTRAL", "score": 0,
                  "bar": str(m15.index[-1]) if m15 is not None and len(m15) else "NO_BAR"}

        def wait(reason):
            status["arbitration"] = reason
            status["blocked"] = reason
            return None, status

        if not self._valid_frame(h1) or not self._valid_frame(m15):
            return wait("DATA_NOT_READY")
        close = m15.close.astype(float)
        e8, e13, h16 = self._ema(close,8), self._ema(close,13), self._hma(close,16)
        fast, slow = self._hma(h1.close,16), self._hma(h1.close,32)
        _, _, _, _, atrs = self._adx_chop(m15)
        adx, pdi, mdi, chop, _ = self._adx_chop(h1)
        rsi = self._rsi(h1.close)
        avg = rsi.rolling(14).mean()
        atr, entry, ema13 = float(atrs.iloc[-1]), float(close.iloc[-1]), float(e13.iloc[-1])
        vals = [atr, entry, ema13, fast.iloc[-1], slow.iloc[-1], fast.iloc[-2],
                adx.iloc[-1], pdi.iloc[-1], mdi.iloc[-1], chop.iloc[-1], rsi.iloc[-1], avg.iloc[-1]]
        if not all(math.isfinite(v) for v in vals) or atr <= 0:
            return wait("DATA_NOT_READY")
        side = "long" if fast.iloc[-1] > slow.iloc[-1] else "short" if fast.iloc[-1] < slow.iloc[-1] else None
        if side is None:
            return wait("HMA_BIAS_NEUTRAL")
        sign = 1 if side == "long" else -1
        status.update(ma_cross=side.upper(), direction=side.upper(), ema13=ema13, atr=atr,
                      hma16=float(fast.iloc[-1]), hma32=float(slow.iloc[-1]),
                      rsi=float(rsi.iloc[-1]), rsi_sma=float(avg.iloc[-1]),
                      adx=float(adx.iloc[-1]), chop=float(chop.iloc[-1]))
        checks = {"RSI": sign*(rsi.iloc[-1]-avg.iloc[-1]) > 0,
                  "ADX": adx.iloc[-1] > 20, "CHOP": chop.iloc[-1] < 58,
                  "DI": sign*(pdi.iloc[-1]-mdi.iloc[-1]) > 0}
        status.update(pdi=float(pdi.iloc[-1]), mdi=float(mdi.iloc[-1]),
                      quality_failed=[k for k,v in checks.items() if not v])
        if not all(checks.values()):
            if state.get("pending"):
                state["expired_wave"] = state.pop("pending")["wave"]
            return wait("QUALITY_BLOCK")
        # SMC plan, when available, takes priority over the structural bias.
        # No setup with valid structure analysis is neutral, not unavailable.
        try:
            bias = self.smc._structure_bias(m15)
            plan = self.smc.build(h1, m15)
            highs, lows = self.smc._pivots(m15)
            if plan is None and (len(highs) < 2 or len(lows) < 2):
                status["smc"] = "INSUFFICIENT_STRUCTURE"
                return wait("SMC_UNAVAILABLE")
            plan_side = plan.side if plan is not None else None
            if plan_side not in {None, "long", "short"} or bias not in {None, "long", "short"}:
                status["smc"] = "DATA_ERROR"
                status["smc_error"] = "INVALID_DIRECTION"
                return wait("SMC_UNAVAILABLE")
            if (plan_side is not None and plan_side != side) or (bias is not None and bias != side):
                if state.get("pending"):
                    state["expired_wave"] = state.pop("pending")["wave"]
                status["smc"] = "OPPOSITE"
                return wait("CONFLICT_BLOCK")
            fresh_plan = (plan is not None and plan.poi_age_bars <= 24
                          and plan.atr > 0 and abs(entry-plan.entry)/plan.atr <= 1.5)
            confirmed = (plan_side == side and fresh_plan) or bias == side
            status["smc"] = "CONFIRMED" if confirmed else "NEUTRAL"
        except Exception as exc:
            status["smc"] = "DATA_ERROR"
            status["smc_error"] = type(exc).__name__
            return wait("SMC_UNAVAILABLE")
        # A wave is the last closed EMA8/13 cross in the current direction.
        # Persist per-symbol state across process restarts; no cross -> no trade.
        diff = (e8-e13)*sign
        crosses = diff[(diff > 0) & (diff.shift(1) <= 0)]
        if diff.iloc[-1] <= 0 or crosses.empty:
            state.pop("pending", None)
            return wait("WAIT_MOMENTUM_RESET")
        wave = side + "|" + crosses.index[-1].isoformat()
        status["wave"] = wave
        closed = state.get("last_close") or {}
        if state.get("consumed_wave") == wave or (
            closed.get("side") == side and closed.get("time_ms", 0) >=
            (crosses.index[-1] + pd.Timedelta(minutes=15)).timestamp()*1000
        ):
            return wait("WAIT_MOMENTUM_RESET")
        pending = state.get("pending")
        if pending and pending.get("wave") != wave:
            state.pop("pending", None)
            pending = None
        elapsed = None
        if pending:
            elapsed = int((m15.index[-1]-pd.Timestamp(pending["bar"])).total_seconds()//900)
            if elapsed > 4 or elapsed < 0:
                state.pop("pending", None)
                state["expired_wave"] = wave
                return wait("CONFIRMATION_EXPIRED")
        if state.get("expired_wave") == wave:
            return wait("CONFIRMATION_EXPIRED")
        age = self._cross_age(e8,e13,side)
        pullback = self._pullback(m15,e8,e13,h16,atr,side)
        status.update(cross_age=age, trigger="FRESH_EMA_CROSS" if age else "PULLBACK_REJECTION" if pullback else "NONE")
        distance = abs(entry-ema13)/atr
        candle = float(m15.high.iloc[-1]-m15.low.iloc[-1])/atr
        status.update(distance_atr=distance, candle_atr=candle)
        if not age and not pullback:
            return wait("WAIT_FRESH_TRIGGER")
        # Require directional close on the correct side of EMA13 for both triggers.
        if sign*(entry-ema13) <= 0 or sign*(entry-float(m15.open.iloc[-1])) <= 0:
            return wait("WAIT_DIRECTIONAL_CLOSE")
        if distance > 0.8:
            return wait("ANTI_CHASE")
        if candle > 1.8:
            return wait("OVERSIZE_CANDLE")
        if not confirmed:
            if not pending:
                state["pending"] = {"wave": wave, "bar": m15.index[-1].isoformat()}
                elapsed = 0
            status.update(pending_direction=side.upper(), confirmation_bars=elapsed,
                          confirmation_window=4)
            return wait("NEUTRAL_WAIT_CONFIRMATION")
        if pending and elapsed < 1:
            return wait("NEUTRAL_WAIT_CONFIRMATION")
        # Mandatory quality gates cannot be compensated by a total score.
        trend = 10 + 15*int(sign*(fast.iloc[-1]-fast.iloc[-2]) > 0)
        structure, momentum = 25, 25
        quality = 10 + 7*int(distance <= 0.4) + 8*int(candle <= 1.2)
        score = trend+structure+momentum+quality
        threshold = 80
        status.update(score=score, threshold=threshold,
                      components=dict(trend=trend, structure=structure, momentum=momentum, entry=quality))
        if score < threshold:
            return wait("WAIT_SCORE")
        sig = self._structural_signal(m15, side, "V2.2")
        if sig is None or not risk_ok(entry, float(sig.stop_loss), atr, side):
            return wait("STRUCTURAL_SL_BLOCK")
        reason = (f"V2.2|{status['trigger']}|SMC={status['smc']}|SCORE={score}/{threshold}|"
                  f"CHASE={distance:.2f}ATR|CANDLE={candle:.2f}ATR|SL=15M_SWING")
        sig = replace(sig, trigger="MA_CROSS|V2.2|ENGINE_TP2", reason=reason,
                      q_1h=float(score), adx_1h=float(adx.iloc[-1]), chop_1h=float(chop.iloc[-1]))
        state.pop("pending", None)
        status.update(selected="MA_CROSS", arbitration="MA_TRIGGER_SMC_"+status["smc"], order_type="MARKET")
        return sig, status


    def generate(self, h1, m15):
        sig, status = self._evaluate(h1, m15, self._state(m15))
        self.last_arbitration = status["arbitration"]
        self.last_selected = status["selected"]
        self.strategy.last_engine_status = status
        return sig

    def status_text(self, h1, m15):
        # Monitoring must never mutate the persistent decision state.
        import copy
        symbol = str(m15.attrs.get("symbol", "DEFAULT")) if m15 is not None else "DEFAULT"
        _, s = self._evaluate(h1, m15, copy.deepcopy(self.states.get(symbol, {})))
        from monitoring_v221 import compact_decision
        return compact_decision(s)
