"""Closed-bar candidate adapter for research/shadow only. No order or persistence."""
from dataclasses import dataclass
from copy import deepcopy
import math
from dual_engine import Vote,arbitrate
from engine_catalog import evaluate_native_candidate,evaluate_trend_hunter
from adaptive_v2 import quote_ok
from adaptive_v22 import execution_quality
from adaptive_v31b import quote_distance_limit
from trend_hunter_v22.core import _ema,_atr_adx,Config
from trend_hunter_v22.quality import structure_series

@dataclass(frozen=True)
class PairResult:
    decision: object
    votes: tuple
    native_signal: object=None
    hunter_signal: object=None
    native_status: object=None
    hunter_status: object=None

def _sign(v):
    return 1 if v in ('LONG','long') else -1 if v in ('SHORT','short') else 0

def _frame_fresh(frame,as_of,seconds):
    if frame is None or len(frame)<60 or getattr(frame.index,'tz',None) is None:return False
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:return False
    return int(frame.index[-1].timestamp())+seconds==(as_of//seconds)*seconds

def _candles_fresh(b,as_of,seconds,n):
    return bool(len(b)>=n and b[-1].ts==(as_of//seconds)*seconds and all(x.ts<=as_of for x in b))

def evaluate_pair(strategy,symbol,native_h1,native_m15,hunter_bars,hunter_context,*,as_of,price,bid,ask,
                  native_state=None,hunter_state=None,position_open=False,pending=False,slots_available=True,
                  policy='VETO_CONTEXT',prefer='TH_V22',native_min_score=0,native_support_required=False,native_entry_enabled=True):
    """Caller supplies completed UTC frames/candles and current executable quote.
    Native pandas timestamps are bar-open; Hunter Candle timestamps are bar-close.
    Both engines retain distinct original stops and setup states; selected signal is merely advisory.
    A stale supported engine is not treated as a neutral vote. XAU uses the M15/H1 profile.
    """
    if not isinstance(as_of,int) or as_of<=0 or as_of%900:
        raise ValueError('evaluate_pair requires aligned M15 close timestamp')
    try: price,bid,ask=map(float,(price,bid,ask));valid_quote=all(math.isfinite(x) and x>0 for x in (price,bid,ask)) and bid<=ask
    except (TypeError,ValueError):valid_quote=False
    ns=None;hs=None;nst={};hst={}
    nready=valid_quote and _frame_fresh(native_m15,as_of,900) and _frame_fresh(native_h1,as_of,3600)
    nside=nb=0;nstrong=False
    if nready:
        ns,nst=evaluate_native_candidate(strategy,native_h1,native_m15,deepcopy(native_state or {}))
        nready=nst.get('arbitration')!='DATA_NOT_READY'
        nb=_sign(nst.get('direction'))
        nstrong=bool(nb and (nst.get('adx') or 0)>=22 and (nst.get('chop') or 100)<=55 and nb*((nst.get('pdi') or 0)-(nst.get('mdi') or 0))>0)
        if ns is not None:
            side=ns.side.value.lower();stop=float(ns.stop_loss)
            limit=quote_distance_limit(nst.get('trigger'))
            if getattr(strategy,'live_single_v53',False) is True:
                # Final SL, target room, cost and RR are checked against the single plan.
                atr=float(ns.atr15)
                valid=(math.isfinite(atr) and atr>0 and abs(price-nst['ema13'])<=limit*atr
                       and abs(price-float(ns.entry_price))<=.8*atr)
            else:
                valid=quote_ok(price,float(ns.entry_price),nst['ema13'],float(ns.atr15),stop,side,ema_distance=limit) and execution_quality({'bid':bid,'ask':ask},price,stop,side,.0006,*getattr(strategy,'live_tp_profile',(.7,1.68)))[1]=='PASS'
            if valid:
                nside=_sign(side)
            else: ns=None;nst={**nst,'arbitration':'QUOTE_OR_EXEC_BLOCK'}
    short=symbol.upper().split('/')[0].removesuffix('USDT');enabled=short in ('BTC','SOL','CL','XAU');step=1800 if short=='CL' else 900
    hready=not enabled or (valid_quote and _candles_fresh(hunter_bars,as_of,step,150) and _candles_fresh(hunter_context,as_of,step*4,165))
    hb=hside=0;hstrong=False
    if enabled and hready:
        b=[x for x in hunter_bars if x.ts<=as_of];h=[x for x in hunter_context if x.ts<=as_of]
        f,s=(_ema([x.close for x in h],n)[-1] for n in (21,55))
        hb=1 if f>s else -1 if f<s else 0
        bos,age=structure_series(b)[-1];_,adx=_atr_adx(b,Config())
        hstrong=bool(hb and bos==hb and age is not None and age<=12 and adx[-1] is not None and adx[-1]>=(20 if short=='CL' else 16))
        # At intermediate M15 closes on CL, only current context votes; never re-enter an old M30 setup.
        if as_of%step==0:
            state=hunter_state or {}
            hs=evaluate_trend_hunter(symbol,b,h,as_of=as_of,entry_quote=price,
                last_evaluated_ts=state.get('last_evaluated_ts'),last_entry_ts=state.get('last_entry_ts'),last_exit_ts=state.get('last_exit_ts'))
            hst=hs.to_dict();hside=_sign(hs.side) if hs.action=='ENTER' else 0
            if hs.reason in ('WARMUP','STALE_OR_MISSING_1H','STALE_15M'):hready=False
        else:hst={'action':'WAIT','reason':'NO_NEW_M30_CLOSE'}
    elif not enabled:hst={'action':'WAIT','reason':'SYMBOL_DISABLED'}
    if nside and (not native_entry_enabled or (nst.get('score') or 0)<native_min_score or
                 native_support_required and (not enabled or hb!=nside or not hstrong)):
        nside=0;ns=None;nst={**nst,'arbitration':'EMA_QUALITY_WAIT'}
    votes=(Vote('EMA_V31B',nside,nb,nstrong,nready,True,nst.get('event')),
           Vote('TH_V22',hside,hb,hstrong,hready,enabled,str(as_of) if hside else None))
    decision=arbitrate(votes,policy=policy,prefer=prefer,position_open=position_open,pending=pending,slots_available=slots_available)
    return PairResult(decision,votes,ns,hs,nst,hst)
