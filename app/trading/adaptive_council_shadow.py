"""PAPER shadow Council: exact strategy signal analysis, review advice only.
No order methods or account mutations. Runtime can discard this result safely."""
import math
from . import aegis, adaptive_council as c, adaptive_v84_indicator as i84, indicator_engine as i92
from . import adaptive_simple_v93 as simple, adaptive_sk_quality as sk
from .adaptive_hybrid_v93s import smc_preflight as pre93
from .adaptive_hybrid_sk import smc_preflight as preh

def stamp(rows,period):
    return int(aegis.candle(rows[-1])[0])+period if rows else 0

def context(ind):
    h=ind.get('tss_bias','NEUTRAL');m=ind.get('structure_bias','NEUTRAL')
    if h in c.SIDES and m==h:return h,True
    if h in c.SIDES and m=='NEUTRAL':return h,False
    return 'NEUTRAL',False

def view(version,family,side,strong,candidate=None,fresh=True):
    if candidate in c.SIDES:return c.Opinion(version,family,candidate,True,fresh,True)
    return c.Opinion(version,family,side,False,fresh,strong)

def side84(ind,price,fee=.0006,slip=.0001):
    if bool(ind.get('long_signal'))==bool(ind.get('short_signal')):return None
    side='LONG' if ind.get('long_signal') else 'SHORT';sg=1 if side=='LONG' else -1
    sl=float(ind.get('sl') or 0);r=sg*(price-sl)
    if min(price,sl,r)<=0:return None
    r=max(r,.0025*price)
    return side if r<=.03*price and 2*(fee+slip)*price/r<=.15 else None

class Shadow:
    def __init__(self):
        self.sk_cache={}
        self.reviews={}
    def opinions(self,symbol,all5,all15,all1,all4,sk_rows,bar,price,fee=.0006,slip=.0001):
        base=symbol.split('/')[0];f5=all5[-179:];f15=all15[-139:];f1=all1[-89:]
        valid=bool(len(f5)>=70 and len(f15)>=50 and len(f1)>=60 and stamp(f5,300)==bar and 0<=bar-stamp(f15,900)<900 and 0<=bar-stamp(f1,3600)<3600)
        old=i84.compute(f5,f15,f1) if valid else {};strict=i92.compute(f5,f15,f1) if valid else {}
        a84,st84=context(old);a92,st92=context(strict)
        o84=view('V8.4','SMC84',a84,st84,side84(old,price,fee,slip) if valid else None,valid)
        if base=='BTC':
            ref=stamp(all15,900)
            ready=(valid and len(all4)>=200 and 0<=bar-stamp(all4,14400)<14400)
            d=simple.diagnose(symbol,all5,all15,all1,all4,ref) if ready else {}
            b=d.get('bias_4h',0);e9=d.get('ema9');e21=d.get('ema21')
            side='LONG' if b==1 and e9 is not None and e21 is not None and e9>=e21 else 'SHORT' if b==-1 and e9 is not None and e21 is not None and e9<=e21 else 'NEUTRAL'
            strong=side in c.SIDES and e9!=e21
            plan,_=simple.build_plan(d,price,1000,1000,fee=fee,slip=slip) if ref==bar else (None,'NOT_FRESH_TRIGGER')
            candidate=plan['side'] if plan else None
            return [view('V9.3H-SK','SIMPLE',side,strong,candidate,ready),view('V9.3S','SIMPLE',side,strong,candidate,ready),o84]
        p,_,_=pre93(symbol,strict,price,fee,slip) if valid else (None,'STALE',None)
        o93=view('V9.3S','SMC92',a92,st92,p['direction'] if p else None,valid)
        if base=='CL':
            p,_,_=preh(symbol,strict,price,fee,slip) if valid else (None,'STALE',None)
            oh=view('V9.3H-SK','SMC92',a92,st92,p['direction'] if p else None,valid)
        elif base in ('SOL','XAU'):
            hclose=bar//3600*3600;fresh=bool(len(sk_rows)>=sk.MIN_H1 and stamp(sk_rows,3600)==hclose)
            side='NEUTRAL';cand=None
            if fresh:
                key=(symbol,hclose)
                if key not in self.sk_cache:
                    x=sk.features(sk.normalized_frame(sk_rows,hclose)).iloc[-1]
                    b=int(x.macro)
                    side='LONG' if b==1 and x.sk>x.sk_signal else 'SHORT' if b==-1 and x.sk<x.sk_signal else 'NEUTRAL'
                    self.sk_cache={k:v for k,v in self.sk_cache.items() if k[0]!=symbol}
                    self.sk_cache[key]=side
                side=self.sk_cache[key]
                if bar==hclose:
                    d=sk.diagnose(symbol,sk_rows,hclose,price,fee,slip)
                    if d.get('status')=='CANDIDATE':cand=d.get('side')
            oh=view('V9.3H-SK','SK',side,True,cand,fresh)
        else:oh=view('V9.3H-SK','DISABLED','NEUTRAL',False,None,False)
        return [oh,o93,o84]
    def decisions(self,symbol,opinions,bar,shock,events,cooldown_until,position_id=None,side=None):
        vote=c.entry(opinions,require_independent=False)
        if vote.side in c.SIDES:
            veto=aegis.directional_shield(shock,events,vote.side,bar,cooldown_until)
            if veto.blocked:vote=c.entry(opinions,aegis_block=True,require_independent=False)
        independent=c.entry(opinions,aegis_block=(vote.reason=="AEGIS_V2"),require_independent=True)
        advice=None
        if position_id and side in c.SIDES:
            state=self.reviews.get(symbol)
            if not state or state.position_id!=position_id:
                state=c.ReviewState(position_id);self.reviews[symbol]=state
            adverse=shock.critical and shock.direction!=side
            advice=c.review(opinions,side,state,bar,aegis_adverse_critical=adverse)
            # No fill occurred in shadow; never label a hypothetical reduce executed.
            if advice.action in ('REDUCE','EXIT'):c.mark_rejected(state,advice.action)
        else:self.reviews.pop(symbol,None)
        return vote,independent,advice
