"""One directional ballot per engine. No exchange mutations."""
from adaptive_v22 import execution_quality
import asyncio
import os
import live_single_tp as single
import live_log
import engine_v52
import trade_journal
from council_policy import CHIEF, EXIT_MIN, entry_required
import logging
LOG=logging.getLogger("ema_bitget_live")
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

def _price(symbol, value):
    """Diagnostic display only."""
    if value is None or not isfinite(value):
        return '-'
    return format(value, '.2f' if symbol in ('BTCUSDT','XAUUSDT') else '.3f')

def _zone(symbol, low, high):
    a,b=_price(symbol,low),_price(symbol,high)
    return '-' if '-' in (a,b) else f'{a}–{b}'

def decide(votes, plans, held=0, veto=''):
    if veto or set(votes)!=set(NAMES) or any(x not in (-1,0,1) for x in votes.values()):
        return Decision('WAIT',veto or 'INVALID_BALLOT')
    count = list(votes.values()).count
    if held:
        if count(-held)>=EXIT_MIN:
            return Decision('EXIT','OPPOSITE_MAJORITY')
        return Decision('HOLD','SUPPORTED' if count(held)>=EXIT_MIN else 'WATCH')
    # Every candidate needs 3/5 and an executable plan.
    # If several candidates qualify, the chief owns the plan, never an
    # auxiliary engine with a competing plan.
    for name in (CHIEF,'TH_V22','REGIME','FIB','SMC'):
        side=votes[name]
        if side in (-1,1) and name in plans and count(side)>=entry_required(name):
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

@dataclass(frozen=True)
class ShockWatch:
    state: str
    adverse: int = 0
    threshold: float = 0.
    atr: float = 0.
    range_atr: float = 0.
    volume_ratio: float = 0.

    def still_adverse(self,q):
        if self.state!='CONFIRMED' or not q:
            return False
        last,bid,ask=q
        return (all(isfinite(x) for x in q) and 0<bid<=ask and last>0
                and ask-bid<=0.15*self.atr
                and min(self.adverse*x for x in q)>=self.threshold)


def reversal_watch(frame, ts, opened_at, held):
    """Two consecutive CLOSED M5 bars, using only pre-shock baselines.
    A transient wick/reclaim is never a fast-exit signal. No order action here.
    """
    if held not in (-1,1) or ts%300 or ts-300<opened_at:
        return ShockWatch('NONE')
    x=closed(frame,5,ts,40)
    if (x.volume<0).any():
        raise ValueError('invalid M5 volume')
    adverse=-held

    def impulse(i):
        bar=x.iloc[i]
        pre=x.iloc[:len(x)+i]
        prev=pre.close.shift()
        tr=pd.concat([pre.high-pre.low,(pre.high-prev).abs(),(pre.low-prev).abs()],axis=1).max(axis=1)
        atr=float(tr.tail(14).mean())
        vol=float(pre.volume.tail(20).median())
        if not atr>0 or not vol>0:
            return None
        level=float((-pre.low if adverse==-1 else pre.high).tail(8).max())
        body=adverse*(bar.close-bar.open)
        extent=bar.high-bar.low
        extreme=adverse*(bar.low if adverse==-1 else bar.high)
        close=adverse*bar.close
        if (extent>=1.8*atr and body>=1.0*atr and bar.volume>=1.8*vol
            and extreme-close<=0.25*extent and close>=level+0.10*atr):
            return atr,level,body,close,extent/atr,float(bar.volume/vol)
        return None

    # Only a shock whose entire bar was after the fill can accelerate voting.
    prior=impulse(-2) if ts-600>=opened_at else None
    if prior:
        atr,level,body,close,ra,vr=prior
        c=x.iloc[-1]
        nxt=adverse*c.close
        # No structural reclaim; continued adverse close or adverse real body.
        if (nxt>=max(level+0.10*atr,close-0.25*body)
            and (nxt>=close+0.05*atr or adverse*(c.close-c.open)>=0.20*atr)):
            return ShockWatch('CONFIRMED',adverse,max(level+0.10*atr,nxt-0.25*body),atr,ra,vr)
        return ShockWatch('RECOVERED',adverse,atr=atr,range_atr=ra,volume_ratio=vr)
    latest=impulse(-1)
    if latest:
        atr,_,_,_,ra,vr=latest
        return ShockWatch('WATCH',adverse,atr=atr,range_atr=ra,volume_ratio=vr)
    return ShockWatch('NONE')


def evaluate(pair, symbol, frames, ts, bid, ask, held=0, *, hunter_frames=None):
    m5,m,h,h4=[closed(x,n,ts,k,symbol in ("CLUSDT","XAUUSDT")) for x,n,k in zip(frames,(5,15,60,240),(80,202,203,40))]
    if not 0<bid<=ask or not isfinite(ask) or ts%(300 if held else 900):
        raise ValueError('invalid quote or time')
    def fb(x,step):
        return [fib.Bar(int(t.timestamp()-step)*1000,*row) for t,*row in x.itertuples(name=None)]
    def sb(x):
        return [smc.Bar(int(t.timestamp()),*row) for t,*row in x.itertuples(name=None)]
    fd,fc=fib.evaluate(fb(m,900),fb(h,3600),symbol=symbol,shared=True)
    rd,rc=regime.evaluate(m,h,symbol,m.index[-1])
    bars=list(map(sb,(m5,m,h,h4)))
    trace={}
    setups=smc.scan_sentinel(*bars,start=ts,asof=ts,trace=trace)
    votes={}
    plans=live_log.Plans()
    filters={}
    plans.single_plans={}
    latest=engine_v52.feature_frame(m).iloc[-1]
    preferred=single.preferred(float(latest.adx),float(latest.chop))
    def add(name,bias,side=0,anchor=None,atr=None,*,tf='15M',floor_atr=0.,max_atr=5.,hatr_floor=0.,max_pct=None,room=None):
        votes[name]=bias
        if held or side not in (-1,1) or anchor is None or atr is None:return
        try:
            price=ask if side==1 else bid
            direction='long' if side==1 else 'short'
            stop,meta=single.make_stop(price,direction,float(anchor),float(atr),engine=name,tf=tf,
                floor_atr=floor_atr,max_atr=max_atr,hatr_floor=hatr_floor,max_pct=max_pct)
            local_room=single.opposing_room(m,price,direction)
            levels=[float(x) for x in (local_room,room) if x is not None and isfinite(float(x))]
            meta.update(preferred_r=preferred,room=min(levels,key=lambda x:side*(x-price)) if levels else None)
            tp_r,rr,why=single.choose_target(((bid+ask)/2,bid,ask),price,stop,direction,meta)
            filters[name]=(why,round(rr,4) if rr is not None else None)
            if why=='PASS':
                votes[name]=side
                plans[name]=stop
                plans.single_plans[name]=dict(meta,tp_r=tp_r,net_rr=rr)
        except (ValueError,TypeError,ArithmeticError,KeyError) as exc:
            filters[name]=(str(exc) if isinstance(exc,ValueError) else 'INVALID_STRUCTURAL_PLAN',None)
    nv,hv=pair.votes
    n,hunter=pair.native_signal,pair.hunter_signal
    ns=pair.native_status or {}
    valid=n and ns.get('event') and ns.get('score',0)>=75
    sg=nv.candidate if nv.ready and valid else 0
    a=float(n.atr15) if sg else None
    anchor=float(n.stop_loss)+sg*a*float(os.getenv("MA_CROSS_SL_ATR_BUFFER","0.25")) if sg else None
    add(NAMES[0],nv.bias if nv.ready else 0,sg,anchor,a,max_atr=single.EMA_MAX_ATR,max_pct=single.EMA_MAX_PCT)
    valid=hunter and hunter.levels and hunter.action=='ENTER' and hunter.diagnostics.get('quality_score',0)>=80
    sg=hv.candidate if hv.ready and valid else 0
    a=hunter.diagnostics.get('atr') if sg else None
    hm=hunter_frames[0] if hunter_frames is not None else m
    anchor=float(hm.low.tail(5).min() if sg==1 else hm.high.tail(5).max()) if sg else None
    add(NAMES[1],hv.bias if hv.ready else 0,sg,anchor,a,tf='30M' if hunter_frames is not None else '15M',
        floor_atr=1.8,max_atr=3.)
    rp,rwhy=regime.plan(symbol,rc,ask if rc['side']==1 else bid) if rc else (None,rd['reason'])
    sg=rc['side'] if rp else 0
    add('REGIME',rd.get('bias',0),sg,rc['sl']+sg*.5*rc['atr'] if sg else None,rc['atr'] if sg else None,
        floor_atr=.4,max_atr=5.,room=rc['room'] if sg and rc['mode']=='RANGE' else None)
    fp,fwhy=fib.entry_at_open(fc,ask if fc['sign']==1 else bid,shared=True) if fc else (None,fd['reason'])
    sg=fc['sign'] if fp else 0
    add('FIB',SIGN.get(fd.get('regime'),0),sg,fc['structural_stop']+sg*.15*fc['atr'] if sg else None,
        fc['atr'] if sg else None,floor_atr=1.5,hatr_floor=.75*fc['hatr'] if sg else 0.,
        max_atr=max(5.,.025*(ask if sg==1 else bid)/fc['atr']) if sg else 5.,max_pct=.025)
    sp=None; swhy='NO_CONFIRMED_SETUP'
    if setups and setups[-1]['asof']==ts:
        setup=setups[-1]
        price=ask if setup['side']=='LONG' else bid
        swhy,sp=smc.price_plan_sentinel(setup,entry=price,cost_price=.0012*price+max(ask-bid,.0002*price))
    add('SMC',SIGN.get(smc._bias(bars[1]),0),SIGN[setup['side']] if sp else 0,
        setup['extreme'] if sp else None,setup['atr'] if sp else None,tf='5M',floor_atr=3.,max_atr=5.)
    if held and sp:
        # Preserve the previous SMC directional input for position health.
        # New entry-only SL/TP filters must not change the 3/5 exit vote.
        side=SIGN[setup['side']]
        price=ask if side==1 else bid
        _,reason=execution_quality(dict(bid=bid,ask=ask),price,sp['sl'],
                                   'long' if side==1 else 'short',.0006,.60,2.)
        if reason=='PASS':votes['SMC']=side
    # Upgrade the five engines' ballots and quality confirmation, retaining
    # mandatory candidate setups and independent evidence.
    evidence,new_shock=engine_v52.evaluate(m5,m,h,h4,hunter_frames=hunter_frames,
                   regime_diag=rd,fib_diag=fd,
                   smc_setup=setups[-1] if setups and setups[-1]['asof']==ts else None,
                   legacy_votes=votes)
    old_plans=dict(plans)
    votes=engine_v52.apply(votes,plans,evidence,held)
    plans.single_plans={k:v for k,v in plans.single_plans.items() if k in plans}
    for name in old_plans:
        if name not in plans and not held:
            filters[name]=(evidence[name].reason,None)
    veto=''
    if not nv.ready or not hv.ready or fd['reason']=='VOLATILITY_OR_DATA' or ('bias' not in rd and rd['reason']!='WAIT_GAP'):
        veto='DATA_OR_SHOCK'
    if new_shock and not held:
        veto='SHOCK_VETO'
    votes={name:int(side) for name,side in votes.items()}
    # Keep valid candidate plans visible even when the council threshold
    # is not met. The decision function enforces the origin-specific quorum.
    decision=decide(votes,plans,held,veto)
    try:
        reasons=dict(EMA_V31B=ns.get('arbitration'),TH_V22=(pair.hunter_status or {}).get('reason'),
                     REGIME=rwhy,FIB=fwhy,SMC=swhy)
        gaps=(regime.missing_bars(m.index[-202:],15,symbol),regime.missing_bars(h.index[-203:],60,symbol))
        plans.details=live_log.details(symbol,pair,rd,fd,trace,reasons,filters,plans,gaps)
        lines,_,_=plans.details
        plans.details=([(k,engine_v52.VERSIONS[k]+' · '+evidence[k].reason+' | '+line)
                        for k,line in lines],gaps,filters)
        plans.engine_versions=dict(engine_v52.VERSIONS)
        plans.details=([(k,line+(f' · TP {plans.single_plans[k]["tp_r"]:.2f}R · SL {_price(symbol,plans[k])}' if k in plans.single_plans else '')) for k,line in plans.details[0]],gaps,filters)
        plans.journal_diagnostics=trade_journal.diagnostic(pair,rd,fd,trace,reasons)
        for k,e in evidence.items():
            plans.journal_diagnostics[k].update(engine_version=engine_v52.VERSIONS[k],
                upgraded_bias=e.bias,quality_confirmed=e.allow_candidate,quality_reason=e.reason,
                **e.indicators)
        for k,meta in plans.single_plans.items():
            plans.journal_diagnostics[k].update(sl_anchor=meta['anchor'],sl_atr=meta['atr'],sl_buffer_atr=meta['buffer_atr'],target_r=meta['tp_r'],opposing_room=meta['room'])
        if rc:
            plans.journal_diagnostics['REGIME'].update(trade_journal.pick(rc,'mode signal atr sl room tp2r'))
        if fc:
            plans.journal_diagnostics['FIB'].update(trade_journal.pick(fc,'structural_stop signal_close atr hatr'))
        if setups and setups[-1]['asof']==ts:
            setup=setups[-1]
            info=plans.journal_diagnostics['SMC']
            info.update(trade_journal.pick(setup,'trigger zone h1 m15 h4 extreme atr shock'))
            info['quality_score']=trade_journal.scalar((setup.get('quality') or {}).get('score'))
            for key in ('fib','zone_bounds'):
                bounds=setup.get(key)
                if bounds and len(bounds)==2:
                    info[key+'_low'],info[key+'_high']=map(trade_journal.scalar,bounds)
        plans.journal_bars={tf:dict(close_ts=int(frame.index[-1].timestamp()),
                  **{k:trade_journal.scalar(frame.iloc[-1][k]) for k in ('open','high','low','close','volume')})
                            for tf,frame in zip(('5M','15M','1H','4H'),(m5,m,h,h4))}
    except Exception as exc:
        LOG.warning('[EMA LOG] %s details unavailable %s',symbol,type(exc).__name__)
    return decision,votes,plans

async def poll(bot,s,data,pair,ts,q,held=0,*,m5=None):
    if m5 is None:
        m5,h4=await asyncio.gather(bot._frame(s,'5m',5),bot._frame(s,'4h',240))
    else:
        h4=await bot._frame(s,'4h',240)
    symbol=s.split('/')[0].removesuffix('USDT')+'USDT'
    hunter_frames=None
    if symbol=='CLUSDT':
        hunter_frames=(closed(data[2],data[4],ts,150,True),closed(data[3],data[5],ts,165,True))
    return await asyncio.to_thread(evaluate,pair,symbol,
                                   (m5,data[0],data[1],h4),ts,q[1],q[2],held,hunter_frames=hunter_frames)
