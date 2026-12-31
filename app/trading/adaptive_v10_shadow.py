"""Observation only. No order callbacks or writes to execution state."""
from .aegis import candle
from .adaptive_council import entry

def inspect(ops, emergency, rows, plan):
    vote=entry(ops,require_independent=True)
    if vote.action!="PASS":return vote.reason
    if emergency.mode=="CRITICAL":return "CRITICAL"
    if len(rows)<25 or not plan:return "INCOMPLETE"
    bars=[candle(r) for r in rows[-25:]]
    if any(b[0]-a[0]!=300 for a,b in zip(bars,bars[1:])):return "GAP"
    _,o,h,l,c,_=bars[-1]
    prior=bars[:-1]
    width=sum(x[2]-x[3] for x in prior)/len(prior)
    if width<=0:return "INCOMPLETE"
    sign=1 if vote.side=="LONG" else -1
    highs=[x[2] for x in prior]; lows=[x[3] for x in prior]
    breakout=c>max(highs) or c<min(lows)
    regime="BREAKOUT" if breakout else "TREND" if abs(c-prior[0][1])>3*width else "RANGE"
    target=float(plan["tp2"]); price=float(plan["entry"])
    levels=highs if sign==1 else lows
    obstructed=any(0<sign*(level-price)<sign*(target-price) for level in levels)
    flags=[]
    if emergency.elevated:flags.append("WAIT_M5")
    if sign*(c-o)>1.5*width:flags.append("EXTENDED")
    if obstructed:flags.append("PRIOR_LEVEL")
    return regime+" "+(",".join(flags) or "CLEAR")

def diagnostics(trades):
    opens={t.get("position_id"):t for t in trades if t.get("event")=="OPEN" and t.get("position_id")}
    for t in trades:
        if t.get("event")!="CLOSE" or t.get("mode")!="LIVE":continue
        origin=opens.get(t.get("position_id"),{}).get("council_origin") or t.get("council_origin")
        v=t.get("exchange_round_trip") or {}
        yield dict(symbol=t.get("symbol"),side=t.get("direction"),engine=origin,
                   reason=t.get("reason"),closed=t.get("timestamp"),mfe=t.get("mfe_r"),mae=t.get("mae_r"),
                   **{k:v.get(k) for k in ("gross_pnl","fees_usdt","funding_usdt","net_pnl")})
