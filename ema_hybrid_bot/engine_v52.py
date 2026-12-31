"""V5.2 production quality layer. Closed bars only; no orders or state writes.

The established engine setup builders still own their structural stops.
These versioned rules independently determine support and confirm each
candidate. A bias vote never manufactures a candidate. Health uses the
same directional evidence, not the entry setup requirement.
"""
from dataclasses import dataclass
from math import isfinite
import numpy as np
import pandas as pd
from hybrid_regime_v1_1 import feats

VERSIONS = {
    'EMA_V31B': 'EMA Momentum V3.2',
    'TH_V22': 'Trend Hunter V2.3',
    'REGIME': 'Hybrid Regime V2.0',
    'FIB': 'Fibonacci V5.3',
    'SMC': 'SMC Reversal V1.3',
}

@dataclass(frozen=True)
class Evidence:
    bias: int
    allow_candidate: bool
    reason: str
    indicators: dict

def sign(x):
    return int(x>0)-int(x<0) if isfinite(float(x)) else 0

def ema(c,n):
    return c.ewm(span=n,adjust=False,min_periods=n).mean()

def wma(c,n):
    w=np.arange(1,n+1)
    return c.rolling(n).apply(lambda x: x@w/w.sum(),raw=True)

def hma(c,n):
    return wma(2*wma(c,n//2)-wma(c,n),round(n**.5))

def rsi(c):
    dx=c.diff()
    a=dx.abs().ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    return 50+50*dx.ewm(alpha=1/14,adjust=False,min_periods=14).mean()/a.replace(0,np.nan)

def chop(b):
    tr=pd.concat([b.high-b.low,(b.high-b.close.shift()).abs(),(b.low-b.close.shift()).abs()],axis=1).max(axis=1)
    span=b.high.rolling(14).max()-b.low.rolling(14).min()
    return 100*np.log10(tr.rolling(14).sum()/span.replace(0,np.nan))/np.log10(14),tr

def last(v):return float(v.iloc[-1])

def feature_frame(m):
    b=feats(m)
    b['rsi']=rsi(b.close)
    b['chop'],b['tr']=chop(b)
    b['ema8']=ema(b.close,8);b['ema13']=ema(b.close,13);b['ema20']=ema(b.close,20)
    b['hi6']=b.high.shift().rolling(6).max()
    b['lo6']=b.low.shift().rolling(6).min()
    return b

def directional(b, d):
    return bool(d and d*(b.close-b.open)>0 and d*(b.close-b.ema8)>0)

def result(bias, permitted, reason, **info):
    # Python-native values only; journal can serialize safely.
    info={k:(None if isinstance(v,(float,np.floating)) and not isfinite(v)
             else v.item() if isinstance(v,np.generic) else v) for k,v in info.items()}
    return Evidence(int(bias),bool(permitted),reason,info)

def evaluate(m5,m,h,h4,*,hunter_frames=None,regime_diag=None,fib_diag=None,smc_setup=None,legacy_votes=None):
    """Evaluate quality on completed frames (UTC CLOSE timestamps).

    Keep existing candidate construction; return updated votes and per-engine
    permission. CL uses actual M30/H2 feed for Trend Hunter as before.
    """
    legacy_votes=legacy_votes or {}
    rd=regime_diag or {};fd=fib_diag or {}
    b=feature_frame(m);r=b.iloc[-1];prev=b.iloc[-2];c=b.close
    a=float(r.atr)
    ch=float(r.chop)
    if not isfinite(a) or a<=0:
        return {k:result(0,False,'INVALID_ATR') for k in VERSIONS},False
    shock=bool(r.tr>2.5*prev.atr and r.rvol>1.8)
    # EMA V3.2: WMA trend, EMA/HMA agreement, RSI momentum, ADX
    # development/strength and anti-chase; only actual V3.1B structural
    # candidate can be originated after these checks.
    hf=wma(h.close,10);hs=wma(h.close,20)
    ed=sign(last(hf-hs));eh=sign(last(hma(c,16)-hma(c,32)))
    es=sign(last(hf.diff(2)));ea=sign(r.ema8-r.ema13)
    rm=sign(r.rsi-last(b.rsi.rolling(9).mean()))
    em_support=ed if ed and ea==ed and (eh==ed or rm==ed) else 0
    em_confirm=bool(em_support and eh==ed and es==ed and rm==ed and r.adx>=16
                    and (r.adx>prev.adx or r.adx>=24)
                    and abs(r.close-r.ema13)<=1.6*a and directional(r,ed))
    em=result(em_support,em_confirm,'MOMENTUM_CONFIRMED' if em_confirm else 'MOMENTUM_WAIT',
              h1_wma_bias=ed,hma_bias=eh,ema_bias=ea,h1_slope=es,rsi=r.rsi,rsi_momentum=rm,
              adx=r.adx,adx_rising=bool(r.adx>prev.adx),distance_atr=abs(r.close-r.ema13)/a)
    # TH V2.3: quality of pullback/BOS: avoid RSI divergence and chase.
    tb,th=hunter_frames if hunter_frames is not None else (m,h)
    t=feature_frame(tb);tr=t.iloc[-1];ta=float(tr.atr)
    td=sign(last(ema(th.close,21)-ema(th.close,55)))
    div=bool((td==1 and tr.close>tr.hi6 and tr.rsi<last(t.rsi.shift().rolling(6).max())-4)
             or (td==-1 and tr.close<tr.lo6 and tr.rsi>last(t.rsi.shift().rolling(6).min())+4))
    dist=abs(tr.close-tr.ema20)/ta if ta>0 else float('inf')
    pull=bool(td and ((td==1 and t.low.tail(5).min()<=tr.ema20+.35*ta)
                      or (td==-1 and t.high.tail(5).max()>=tr.ema20-.35*ta)))
    th_support=td if td and td*(tr.close-tr.ema20)>0 and tr.adx>=16 and not div else 0
    th_confirm=bool(th_support and tr.adx>=20 and not div and dist<2 and pull and tr.rvol>=.8)
    hunter=result(th_support,th_confirm,'PULLBACK_QUALITY' if th_confirm else 'PULLBACK_OR_DIVERGENCE_WAIT',
                  context_bias=td,rsi=tr.rsi,adx=tr.adx,divergence=div,pullback=pull,dist_atr=dist,rvol=tr.rvol)
    # Regime V2.0: distinguish shock, compression, expansion, range,
    # strong trend and transition, but require original structural zone
    # and real retest to originate. Avoid expansion/range chasing.
    width=4*c.rolling(20).std()/c.rolling(20).mean()
    pct=last(width.rolling(96).rank(pct=True))
    expanding=bool(pct>.8 and last(width.diff())>0)
    mode=('SHOCK' if shock else 'COMPRESSION' if pct<.15 else 'EXPANSION' if expanding
          else 'RANGE' if ch>58 else 'STRONG' if r.adx>=28 and ch<48
          else 'TREND' if r.adx>=20 else 'TRANSITION')
    rgd=int(rd.get('bias') or 0);rgd=rgd if rgd in (-1,1) else 0
    trend_dir=sign(r.ema20-r.ema50)
    bos=1 if r.close>r.hi6 else -1 if r.close<r.lo6 else 0
    # With an actual range setup, old context bias is neutral; use only
    # its confirmed reversal side, never a generic neutral range vote.
    if rd.get('side') in ('LONG','SHORT') and not rgd:rgd=1 if rd['side']=='LONG' else -1
    if mode in ('STRONG','TREND','EXPANSION'):
        rg_support=rgd if rgd==trend_dir==ed and rgd!=0 else 0
        rg_confirm=bool(rg_support and directional(r,rgd) and (mode!='EXPANSION' or bos==rgd and r.rvol>=1.2)
                        and abs(r.close-r.ema20)<=1.6*a)
    elif mode=='RANGE':
        reject=(rgd==1 and r.low<r.lo6 and r.close>r.lo6 and r.rsi<45) or (rgd==-1 and r.high>r.hi6 and r.close<r.hi6 and r.rsi>55)
        rg_support=rgd if reject else 0
        rg_confirm=bool(reject and directional(r,rgd) and rd.get('regime')=='RANGE')
    else:rg_support=0;rg_confirm=False
    rg=result(rg_support,rg_confirm,mode+('_CONFIRMED' if rg_confirm else '_WAIT'),
              regime_v2=mode,legacy_regime=rd.get('regime'),adx=r.adx,chop=ch,width_percentile=pct,context_bias=ed,
              trend_bias=trend_dir,bos=bos,rvol=r.rvol)
    # Fibonacci V5.3: keep confirmed fib pivots/zone/EMA200 reclaim,
    # add H1 EMA20/50 alignment, directional rejection and no late chase.
    fdir=sign(last(ema(h.close,20)-ema(h.close,50)))
    fdirection=1 if fd.get('regime')=='LONG' else -1 if fd.get('regime')=='SHORT' else 0
    f_support=fdir if fdir==fdirection and fdir and fdir*(r.close-r.ema20)>0 else 0
    near=min(abs(r.close-r.ema20),abs(r.close-r.ema50),abs(r.close-r.ema200))/a
    micro=1 if r.close>r.microhi else -1 if r.close<r.microlo else 0
    f_confirm=bool(f_support and fd.get('retest') and fd.get('reclaim') and directional(r,fdir)
                   and r.adx>=16 and near<=1.6 and (micro==fdir or fdir*(r.close-(r.high+r.low)/2)>0))
    fib=result(f_support,f_confirm,'FIB_RECLAIM_CONFIRMED' if f_confirm else 'FIB_RECLAIM_WAIT',
               h1_ema_bias=fdir,near_ema_atr=near,micro_bos=micro,retest=bool(fd.get('retest')),
               reclaim=bool(fd.get('reclaim')),adx=r.adx)
    # SMC V1.3: original confirmed M5 sweep + displacement + retest
    # remains mandatory for triggers; align with H4 macro or wait.
    macro=sign(last(h4.close-ema(h4.close,20)))
    sd=int(legacy_votes.get('SMC',0))
    structural=sd if sd in (-1,1) and sd==sign(r.close-r.ema20) else 0
    candidate_dir=(1 if smc_setup and smc_setup.get('side')=='LONG' else -1
                   if smc_setup and smc_setup.get('side')=='SHORT' else 0)
    q=(smc_setup or {}).get('quality') or {}
    score=q.get('score',0)
    sm_confirm=bool(candidate_dir and candidate_dir==macro and score>=1 and not (smc_setup or {}).get('shock'))
    sm_support=candidate_dir if sm_confirm else structural
    smc=result(sm_support,sm_confirm,'SWEEP_MSS_RETEST_CONFIRMED' if sm_confirm else 'STRUCTURE_OR_RETEST_WAIT',
               macro_bias=macro,structure_bias=sd,candidate_direction=candidate_dir,quality_score=score)
    return dict(zip(VERSIONS,(em,hunter,rg,fib,smc))),shock

def apply(legacy_votes,plans,evidence,held=0):
    """Only same-side confirmed executable plans survive; never change SL."""
    votes={k:evidence[k].bias for k in VERSIONS}
    for k in list(plans):
        if held or not evidence[k].allow_candidate or votes[k]!=legacy_votes[k] or votes[k]==0:
            del plans[k]
    return votes
