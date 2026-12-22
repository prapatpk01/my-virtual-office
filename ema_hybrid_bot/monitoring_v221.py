"""Read-only EMA Hybrid V2.2.1 monitoring. No order/exit/state decisions."""
from collections import Counter, OrderedDict
from datetime import datetime, timezone
import math
import time
from adaptive_v2 import AdaptiveV2Router
from smc_ict import SMCICTPlanner

MONITOR_VERSION = "V2.2.1"


def _num(v, digits=2):
    try:
        return f"{float(v):.{digits}f}" if math.isfinite(float(v)) else "N/A"
    except (ValueError, TypeError):
        return "N/A"


# Keep each V3 decision as one Railway event: no multiline stdout fragments.
# Ordered labels and denominators replace raw Python dictionaries.
_V3_POINTS = (("trend", "Trend", 30), ("momentum", "Momentum", 15),
              ("volume", "Volume", 15), ("location", "Location", 20),
              ("trigger", "Trigger", 20))


_V31B_POINTS = (("trend","Trend",30),("momentum","Momentum",20),("volume","Volume",5),("location","Location",15),("trigger","Trigger",30))

def _bar_label(value):
    try:
        dt = datetime.fromisoformat(str(value))
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    except (TypeError, ValueError):
        pass
    return str(value or "N/A")


def _display_value(value, digits=2, suffix="", signed=False):
    result = _num(value, digits)
    if result == "N/A":
        return result
    if signed and float(value) >= 0:
        result = "+" + result
    return result + suffix


def _v3_decision(s):
    state = "CANDIDATE" if s.get("selected") else "WAIT"
    reason = s.get("arbitration") or "UNKNOWN"
    score = s.get("score")
    threshold = s.get("threshold")
    score_label = f"{score}/100" if score is not None else "N/E"
    if threshold is not None:
        score_label += f" (min {threshold})"
    parts = s.get("components") or {}
    points = " · ".join(f"{label} {parts[key]}/{weight}" if parts.get(key) is not None
                        else f"{label} N/E" for key, label, weight in (_V31B_POINTS if s.get("strategy_version")=="V3.1B" else _V3_POINTS))
    return (
        f"15M | {state} [{reason}] | Score={score_label}"
        f" | Bias={str(s.get('direction') or 'N/E').upper()}"
        f" · Regime={s.get('regime') or 'N/E'}"
        f" | Setup={s.get('trigger') or 'N/E'} · Structure={str(s.get('structure') or 'N/E').upper()}"
        f" | Points: {points}"
        f" | ROC={_display_value(s.get('roc'),3,'%',signed=True)} · RVOL={_display_value(s.get('rvol'),2,'x')}"
        f" | ADX={_num(s.get('adx'))} · CHOP={_num(s.get('chop'))}"
        f" | Bar={_bar_label(s.get('bar'))}"
    )


def compact_decision(s):
    if s.get("strategy_version") in {"V3.0","V3.1B"}:
        return _v3_decision(s)
    failed = s.get("quality_failed")
    quality = "N/E" if failed is None else f"{4-len(failed)}/4"
    failures = f" fail={','.join(failed)}" if failed else ""
    trigger = s.get("trigger", "NOT_EVALUATED")
    score = f"{s['score']}/{s['threshold']}" if s.get("threshold") is not None else "N/E"
    reason = s.get("arbitration", "UNKNOWN")
    pending = f" | confirm={s.get('confirmation_bars')}/{s.get('confirmation_window')}" if s.get("confirmation_bars") is not None else ""
    details = f" | RSI={_num(s.get('rsi'))}/{_num(s.get('rsi_sma'))} ADX={_num(s.get('adx'))} CHOP={_num(s.get('chop'))} DI+/-={_num(s.get('pdi'))}/{_num(s.get('mdi'))}"
    if s.get("distance_atr") is not None:
        details += f" | dist={_num(s.get('distance_atr'))}ATR range={_num(s.get('candle_atr'))}ATR"
    return (f"15M {s.get('bar','N/A')} | HMA1H={s.get('direction','N/E')} | Q={quality}{failures}"
            f" | SMC={s.get('smc','NOT_EVALUATED')}" + (f"({s['smc_error']})" if s.get("smc_error") else "") + f" | EMA8/13={trigger} | SCORE={score}"
            f" | {'CANDIDATE' if s.get('selected') else 'WAIT'}:{reason}{pending}{details}")


class DecisionHistory:
    """Bounded in-memory window: one actual evaluation per symbol/closed bar, not heartbeat."""
    def __init__(self, clock=time.time):
        self.clock = clock
        self.started = clock()
        self.rows = OrderedDict()

    def _prune(self):
        cutoff = self.clock()-86400
        while self.rows and (len(self.rows)>4096 or next(iter(self.rows.values()))[0]<cutoff):
            self.rows.popitem(last=False)

    def record(self, symbol, bar, status):
        key = (symbol,bar)
        if key not in self.rows:
            self.rows[key] = (self.clock(), status.get("arbitration","UNKNOWN"),
                              tuple(status.get("quality_failed") or ()), bool(status.get("selected")), None)
        self._prune()

    def outcome(self, symbol, bar, outcome):
        key = (symbol,bar)
        if key in self.rows:
            self.rows[key] = (*self.rows[key][:4], outcome)

    def latest(self, symbol):
        self._prune()
        return next((v[4] or v[1] for k,v in reversed(self.rows.items()) if k[0]==symbol), None)

    def report(self):
        self._prune()
        start = datetime.fromtimestamp(max(self.started,self.clock()-86400),timezone.utc).strftime("%m-%d %H:%MZ")
        rs = Counter(r[1] for r in self.rows.values())
        gates = Counter(k for r in self.rows.values() for k in r[2])
        outcomes = Counter(r[4] or "NO_OUTCOME_YET" for r in self.rows.values() if r[3])
        lines = [f"EMA Hybrid Monitoring {MONITOR_VERSION} | from {start} (in-memory, max 24h)",
                 f"Actual closed-bar decisions: {len(self.rows)} | candidates: {sum(r[3] for r in self.rows.values())}",
                 "Arbitration: "+(", ".join(f"{k}={v}" for k,v in rs.most_common()) or "none"),
                 "Quality failures (overlap): "+(", ".join(f"{k}={v}" for k,v in gates.most_common()) or "none"),
                 "Candidate outcomes: "+(", ".join(f"{k}={v}" for k,v in outcomes.most_common()) or "none")]
        for sym in sorted({k[0] for k in self.rows}):
            vals = [r for k,r in self.rows.items() if k[0]==sym]
            blocks = Counter(r[1] for r in vals)
            lines.append(f"{sym.split('/')[0]}: {len(vals)} evaluated | "+", ".join(f"{k}={v}" for k,v in blocks.most_common()))
        return "\n".join(lines)


def trend_health(h1, m15, side, version=None):
    """Follow V2.2 indicators, diagnostic weights only (not the entry score)."""
    if side not in {"long","short"} or not all(AdaptiveV2Router._valid_frame(d) for d in (h1,m15)):
        return None, {}, "NOT_AVAILABLE"
    sign = 1 if side=="long" else -1
    r = AdaptiveV2Router
    if version in {"V3.0","V3.1B"}:
        h16,h32 = (r._wma(h1.close,10),r._wma(h1.close,20)) if version=="V3.1B" else (r._ema(h1.close,21),r._ema(h1.close,55))
    else:
        h16,h32 = r._hma(h1.close,16),r._hma(h1.close,32)
    e8,e13 = r._ema(m15.close,8),r._ema(m15.close,13)
    adx,pdi,mdi,chop,_ = r._adx_chop(h1)
    if version in {"V3.0","V3.1B"}:
        from adaptive_v3 import volume_ok
        if not volume_ok(m15):
            return None, {}, "NOT_AVAILABLE"
        rsi = m15.close.pct_change(9)*100
        avg = rsi.shift(1)
    else:
        rsi = r._rsi(h1.close)
        avg = rsi.rolling(14).mean()
    values = [float(x.iloc[-1]) for x in (h16,h32,e8,e13,adx,pdi,mdi,chop,rsi,avg)]
    if not all(math.isfinite(v) for v in values):
        return None, {}, "NOT_AVAILABLE"
    h,s,e,f,a,p,m,c,ri,ra = values
    checks = {"HMA1H":(25,sign*(h-s)>0),"EMA15M":(25,sign*(e-f)>0),
              "RSI1H":(15,sign*(ri-ra)>0),"DI1H":(15,sign*(p-m)>0),
              "ADX1H":(10,a>20),"CHOP1H":(10,c<58)}
    if version in {"V3.0","V3.1B"}:
        checks.pop("RSI1H")
        checks.pop("HMA1H")
        checks.update(EMA1H=(25,sign*(h-s)>0), ROC15M=(10,sign*ri>0), RVOL15M=(5,m15.volume.iloc[-1]>=m15.volume.iloc[-21:-1].mean()))
    if version=="V3.1B":
        checks["WMA1H"]=checks.pop("EMA1H")
    score = sum(w for w,ok in checks.values() if ok)
    # Structure is a separate diagnostic, never evaluated as an entry plan.
    try:
        planner = SMCICTPlanner()
        highs,lows = planner._pivots(m15)
        structure = planner._structure_bias(m15)
        label = "INSUFFICIENT_STRUCTURE" if len(highs)<2 or len(lows)<2 else "NEUTRAL" if structure is None else "ALIGNED" if structure==side else "OPPOSITE"
    except Exception:
        label = "DATA_ERROR"
    return score, {k:ok for k,(_,ok) in checks.items()},label


def position_risk(side,entry,price,initial_risk,active_sl,structure):
    """Heuristic stop proximity / structure warning; not probability or liquidation risk."""
    if side not in {"long","short"} or not all(math.isfinite(v) and v>0 for v in (entry,price,initial_risk,active_sl)):
        return None,"UNKNOWN",None
    sign = 1 if side=="long" else -1
    buffer_r = sign*(price-active_sl)/initial_risk
    progress = sign*(price-entry)/initial_risk
    score = round(100*max(0,min(1,1-buffer_r)))
    if buffer_r<=0.25:
        score = max(score,80)
    if progress<=-0.5:
        score = max(score,50)
    if structure=="OPPOSITE":
        score = max(score,60)
    label = "CRITICAL" if score>=80 else "HIGH" if score>=60 else "CAUTION" if score>=35 else "LOW"
    return score,label,buffer_r
