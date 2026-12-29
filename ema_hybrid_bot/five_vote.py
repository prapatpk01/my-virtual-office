"""One directional ballot per engine. No exchange mutations."""
import asyncio
from dataclasses import dataclass
from math import isfinite
import numpy as np
import pandas as pd
import hybrid_regime_v1_1 as regime
import ema_fibonacci_v5_2 as fib
import smc_reversal_v1_2 as smc

NAMES = ('EMA_V31B','TH_V22','REGIME','FIB','SMC')
SIGN = {'LONG':1,'SHORT':-1}

@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    selected: str = ''
    side: int = 0
    stop: float = 0.

def decide(votes, plans, held=0, veto=''):
    if veto or set(votes)!=set(NAMES) or any(x not in (-1,0,1) for x in votes.values()):
        return Decision('WAIT',veto or 'INVALID_BALLOT')
    count = list(votes.values()).count
    if held:
        if count(-held)>=3:
            return Decision('EXIT','OPPOSITE_MAJORITY')
        return Decision('HOLD','SUPPORTED' if count(held)>=3 else 'WATCH')
    for side in (1,-1):
        if count(side)<3:
            continue
        # Keep historical TH priority only for a tie between valid plans.
        for name in ('TH_V22','EMA_V31B','REGIME','FIB','SMC'):
            if votes[name]==side and name in plans:
                return Decision('ENTER','MAJORITY',name,side,plans[name])
    return Decision('WAIT','NO_CONFIRMED_MAJORITY')

def closed(frame, minutes, ts, minimum, session=False):
    step=minutes*60
    x=frame[['open','high','low','close','volume']].astype(float).copy()
    x.index=x.index.tz_convert('UTC')+pd.Timedelta(seconds=step)
    x=x[x.index<=pd.Timestamp(ts,unit='s',tz='UTC')]
    if (len(x)<minimum or x.index[-1].timestamp()!=ts//step*step
        or not x.index.is_monotonic_increasing or not x.index.is_unique
        or not np.isfinite(x.values).all() or (x.close<=0).any()
        or (x.high<x[['open','close','low']].max(axis=1)).any()
        or (x.low>x[['open','close']].min(axis=1)).any()
        or (not session and not x.index.to_series().diff().tail(minimum-1).eq(pd.Timedelta(seconds=step)).all())):
        raise ValueError('invalid or stale candle series '+str(minutes))
    return x

def evaluate(pair, symbol, frames, ts, bid, ask, held=0):
    m5,m,h,h4=[closed(x,n,ts,k,symbol in ("CLUSDT","XAUUSDT")) for x,n,k in zip(frames,(5,15,60,240),(80,202,203,40))]
    if not 0<bid<=ask or not isfinite(ask) or ts%900:
        raise ValueError('invalid quote or time')
    def fb(x,step):
        return [fib.Bar(int(t.timestamp()-step)*1000,*row) for t,*row in x.itertuples(name=None)]
    def sb(x):
        return [smc.Bar(int(t.timestamp()),*row) for t,*row in x.itertuples(name=None)]
    fd,fc=fib.evaluate(fb(m,900),fb(h,3600))
    rd,rc=regime.evaluate(m,h,symbol,m.index[-1])
    bars=list(map(sb,(m5,m,h,h4)))
    setups=smc.scan_sentinel(*bars,start=ts,asof=ts)
    votes={}
    plans={}
    def add(name,bias,side=0,stop=None):
        votes[name]=bias
        if side in (-1,1) and stop and isfinite(stop) and stop>0:
            price=ask if side==1 else bid
            risk=side*(price-stop)
            if risk>0 and (.0012*price+max(ask-bid,.0002*price))<=.20*risk:
                votes[name]=side
                plans[name]=float(stop)
    nv,hv=pair.votes
    n,hunter=pair.native_signal,pair.hunter_signal
    ns=pair.native_status or {}
    valid=n and ns.get('event') and ns.get('score',0)>=80
    add(NAMES[0],nv.bias if nv.ready else 0,nv.candidate if nv.ready and valid else 0,n.stop_loss if valid else None)
    valid=hunter and hunter.levels and hunter.action=='ENTER' and hunter.diagnostics.get('quality_score',0)>=85
    stop=None
    if valid and hv.candidate:
        stop=(ask if hv.candidate==1 else bid)-hv.candidate*abs(hunter.levels.entry_reference-hunter.levels.stop)
    add(NAMES[1],hv.bias if hv.ready else 0,hv.candidate if hv.ready else 0,stop)
    rp=regime.plan(symbol,rc,ask if rc['side']==1 else bid)[0] if rc else None
    add('REGIME',rd.get('bias',0),rc['side'] if rp else 0,rp and rp['sl'])
    fp=fib.entry_at_open(fc,ask if fc['sign']==1 else bid)[0] if fc else None
    add('FIB',SIGN.get(fd.get('regime'),0),fc['sign'] if fp else 0,fp and fp['sl'])
    sp=None
    if setups and setups[-1]['asof']==ts:
        setup=setups[-1]
        price=ask if setup['side']=='LONG' else bid
        _,sp=smc.price_plan_sentinel(setup,entry=price,cost_price=.0012*price+max(ask-bid,.0002*price))
    add('SMC',SIGN.get(smc._bias(bars[1]),0),SIGN[setup['side']] if sp else 0,sp and sp['sl'])
    veto=''
    if not nv.ready or not hv.ready or fd['reason']=='VOLATILITY_OR_DATA' or ('bias' not in rd and rd['reason']!='WAIT_GAP'):
        veto='DATA_OR_SHOCK'
    votes={name:int(side) for name,side in votes.items()}
    return decide(votes,plans,held,veto),votes,plans

async def poll(bot,s,data,pair,ts,q,held=0):
    m5,h4=await asyncio.gather(bot._frame(s,'5m',5),bot._frame(s,'4h',240))
    return await asyncio.to_thread(evaluate,pair,s.split('/')[0].removesuffix('USDT')+'USDT',
                                   (m5,data[0],data[1],h4),ts,q[1],q[2],held)
