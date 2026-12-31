"""Additional LIVE entry vetoes only. Never reuse a previous order plan."""
import math
from dataclasses import replace
from .adaptive_v10_shadow import inspect
from .aegis import candle

class Gate:
    def __init__(self):
        self.waiting={}

    def check(self,symbol,bar,ops,emergency,rows,plan,vote):
        if vote.action!="PASS":
            return vote
        def hold(reason):
            return replace(vote,action="WATCH",reason="V10_"+reason)
        if symbol.split("/")[0]=="SOL" and vote.origin=="V8.4":
            families={o.family for o in ops if o.fresh and o.side==vote.side
                      and (o.candidate or o.strong)}
            if len(families)<2:
                return hold("SOL84_WAIT_STRONG_CONFIRMATION")
        if not plan or len(rows)<25:
            return hold("INCOMPLETE")
        bars=[candle(x) for x in rows[-25:]]
        if (bars[-1][0]+300!=bar or any(not all(map(math.isfinite,x)) for x in bars)
            or not all(math.isfinite(float(plan[k])) and float(plan[k])>0 for k in ("entry","tp2"))):
            return hold("INVALID_DATA")
        observation=inspect(ops,emergency,rows,plan)
        if " " not in observation:
            return hold(observation)
        regime,flags=observation.split()
        if "EXTENDED" in flags or "PRIOR_LEVEL" in flags:
            return hold(regime+"_"+flags)
        previous=self.waiting.get(symbol)
        key=(vote.origin,vote.side)
        if previous and previous[:2]==(bar-300,key):
            _,o,h,l,c,_=bars[-1]
            ref=previous[2]
            confirmed=(l<=ref and c>max(ref,o)) if vote.side=="LONG" else (h>=ref and c<min(ref,o))
            if not confirmed:
                return hold("RETEST_FAILED")
        elif emergency.elevated:
            self.waiting[symbol]=(bar,key,bars[-1][4])
            return hold("WAIT_M5_RETEST")
        return replace(vote,reason="V10_"+regime+"_"+vote.reason)
