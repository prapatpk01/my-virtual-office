"""PAPER shadow Council: exact strategy signal analysis, review advice only.
No order methods or account mutations. Runtime can discard this result safely."""
import math
import logging
from dataclasses import replace
from functools import wraps
from . import adaptive_cost_audit as cost_audit, adaptive_v92 as v92
from .adaptive_hybrid_v93s import RULES as RULE93
from .adaptive_hybrid_sk import RULES as RULEH
import numpy as np
from . import aegis, adaptive_council as c, adaptive_v84_indicator as i84, indicator_engine as i92
from . import adaptive_simple_v93 as simple, adaptive_sk_quality as sk
from .adaptive_hybrid_v93s import smc_preflight as pre93
from .adaptive_hybrid_sk import smc_preflight as preh

def diagnostic_only(fn):
    @wraps(fn)
    def safe(*args,**kwargs):
        try:return fn(*args,**kwargs)
        except Exception:
            logging.getLogger(__name__).exception('[COUNCIL COST SHADOW] diagnostic unavailable; unchanged live gates')
    return safe

def stamp(rows,period):
    return int(aegis.candle(rows[-1])[0])+period if rows else 0

def valid_window(rows,period,bar,crypto=False):
    """Reject malformed, duplicate, future and recent missing crypto candles."""
    if not rows:return False
    try:
        clean=[aegis.candle(r) for r in rows]
        if any(not all(math.isfinite(v) for v in r) or not (0<r[3]<=min(r[1],r[4])<=max(r[1],r[4])<=r[2]) or r[5]<0 for r in clean):return False
        if not 0<=bar-(clean[-1][0]+period)<period:return False
        return all((b[0]-a[0]==period if crypto else b[0]-a[0]>=period) for a,b in zip(clean,clean[1:]))
    except (ValueError,TypeError,IndexError,KeyError,AttributeError):return False

def context(ind):
    h=ind.get('tss_bias','NEUTRAL');m=ind.get('structure_bias','NEUTRAL')
    if h in c.SIDES and m==h:return h,True
    if h in c.SIDES and m=='NEUTRAL':return h,False
    return 'NEUTRAL',False

def view(version,family,side,strong,candidate=None,fresh=True):
    if candidate in c.SIDES:return c.Opinion(version,family,candidate,True,fresh,True)
    return c.Opinion(version,family,side,False,fresh,strong)

def side84(ind,price,fee=.0006,slip=.0001,*,cost_limit=.15):
    if bool(ind.get('long_signal'))==bool(ind.get('short_signal')):return None
    side='LONG' if ind.get('long_signal') else 'SHORT';sg=1 if side=='LONG' else -1
    sl=float(ind.get('sl') or 0);r=sg*(price-sl)
    if min(price,sl,r)<=0:return None
    r=max(r,.0025*price)
    return side if r<=.03*price and (cost_limit is None or 2*(fee+slip)*price/r<=cost_limit) else None

class Shadow:
    def __init__(self):
        self.sk_cache={}
        self.reviews={}
        self.plans={};self.indicators={}
        self.cost_audits={}
        self._cost_audit_seen={}
    @diagnostic_only
    def _audit_cost(self,symbol,bar,version,plan,old_reason,fee,slip):
        """Diagnostics only: never insert a plan or candidate into the live Council."""
        review=cost_audit.compare(version,symbol.split('/')[0],plan,old_reason,fee,slip)
        if review is None:return
        self.cost_audits[symbol][version]=review
        key=(symbol,version)
        if self._cost_audit_seen.get(key)==bar:return
        self._cost_audit_seen[key]=bar
        logging.getLogger(__name__).info(
            "[COUNCIL COST SHADOW] %s %s %s | Cost/R=%.3f %s | NetRR=%.3f | old=%s proposed=%s | ENGINE ONLY; NO ORDER CHANGE",
            symbol,version,review['side'],review['cost_r'],review['band'],review['net_rr'],
            review['current'],review['proposed'])

    @diagnostic_only
    def _audit_smc(self,symbol,bar,version,strict,price,rules,reason,fee,slip):
        if reason not in ('PASS','COST_R_GATE','NET_RR'):return
        base=symbol.split('/')[0]
        raw_rules={**rules,base:{**rules[base],'cost_r':None}}
        raw,_,_=pre93(symbol,strict,price,fee,slip,rules=raw_rules,
                      profile=replace(v92.active_profile(),min_net_rr=0.))
        self._audit_cost(symbol,bar,version,raw,reason,fee,slip)

    @diagnostic_only
    def _audit_84(self,symbol,bar,old,price,fee,slip,valid,sd84):
        raw84=side84(old,price,fee,slip,cost_limit=None) if valid else None
        if raw84:
            sg=1 if raw84=='LONG' else -1;r=max(sg*(price-float(old['sl'])),.0025*price)
            raw=dict(side=raw84,entry=price,sl=price-sg*r,tp1=price+sg*1.22*r,tp2=price+sg*1.68*r)
            self._audit_cost(symbol,bar,'V8.4',raw,'PASS' if sd84 else 'COST_R_GATE',fee,slip)

    @diagnostic_only
    def _audit_btc(self,symbol,bar,d,price,fee,slip,reason_simple,plan):
        if reason_simple in ('PASS','NET_RR'):
            raw=plan or simple.build_plan(d,price,1000,1000,fee=fee,slip=slip,min_net_rr=0.)[0]
            if raw:
                raw=dict(raw,tp1=raw['tp'],tp2=raw['tp'])
                for version in ('V9.3H-SK','V9.3S'):
                    self._audit_cost(symbol,bar,version,raw,reason_simple,fee,slip)

    def opinions(self,symbol,all5,all15,all1,all4,sk_rows,bar,price,fee=.0006,slip=.0001):
        base=symbol.split('/')[0];f5=all5[-179:];f15=all15[-139:];f1=all1[-89:]
        crypto=base in ("BTC","SOL")
        valid=bool(len(f5)>=70 and len(f15)>=50 and len(f1)>=60 and valid_window(f5,300,bar,crypto) and valid_window(f15,900,bar,crypto) and valid_window(f1,3600,bar,crypto))
        old=i84.compute(f5,f15,f1) if valid else {};strict=i92.compute(f5,f15,f1) if valid else {}
        self.cost_audits[symbol]={}
        self.plans[symbol]={};self.indicators[symbol]={'V8.4':old,'V9.2':strict,'SIMPLE':{},'SK':{}}
        a84,st84=context(old);a92,st92=context(strict)
        sd84=side84(old,price,fee,slip) if valid else None
        if sd84:
            sg=1 if sd84=='LONG' else -1;r=max(sg*(price-float(old['sl'])),.0025*price)
            self.plans[symbol]['V8.4']=dict(side=sd84,entry=price,sl=price-sg*r,tp1=price+sg*1.22*r,tp2=price+sg*1.68*r,style='SMC_MTF_V2',profile='',quality=float(old.get('quality_score',0)),cycle=str(old.get('amd_cycle_id','')),trigger=old.get('trigger','V8.4 SMC')+' | V8.4 COST15')
        self._audit_84(symbol,bar,old,price,fee,slip,valid,sd84)
        o84=view('V8.4','SMC84',a84,st84,sd84,valid)
        if base=='BTC':
            ref=stamp(all15,900)
            ready=(valid and min(len(all5),len(all15),len(all1),len(all4))>=200 and valid_window(all4,14400,bar,True))
            d=simple.diagnose(symbol,all5,all15,all1,all4,ref) if ready else {}
            ready=ready and 'bias_4h' in d
            b=d.get('bias_4h',0);e9=d.get('ema9');e21=d.get('ema21')
            side='LONG' if b==1 and e9 is not None and e21 is not None and e9>=e21 else 'SHORT' if b==-1 and e9 is not None and e21 is not None and e9<=e21 else 'NEUTRAL'
            strong=side in c.SIDES and e9!=e21
            plan,reason_simple=simple.build_plan(d,price,1000,1000,fee=fee,slip=slip) if ref==bar else (None,'NOT_FRESH_TRIGGER')
            self._audit_btc(symbol,bar,d,price,fee,slip,reason_simple,plan)
            self.indicators[symbol]['SIMPLE']=d
            candidate=plan['side'] if plan else None
            if plan:
                p=dict(plan,tp1=plan['tp'],tp2=plan['tp'],style='SIMPLE_PULLBACK_V93',trigger='4H EMA20/50 | M15 EMA9/21 pullback+BOS',quality=0,cycle=str(ref),rvol=d.get('rvol',0),atr_1h=d.get('atr_1h',0))
                self.plans[symbol].update({'V9.3H-SK':p,'V9.3S':p})
            return [view('V9.3H-SK','SIMPLE',side,strong,candidate,ready),view('V9.3S','SIMPLE',side,strong,candidate,ready),o84]
        p,reason93,_=pre93(symbol,strict,price,fee,slip) if valid else (None,'STALE',None)
        self._audit_smc(symbol,bar,'V9.3S',strict,price,RULE93,reason93,fee,slip)
        def smc_plan(p):
            side=p['direction'];suffix='long' if side=='LONG' else 'short'
            return dict(p,side=side,style='SMC_MTF_V2',quality=p['quality_score'],cycle=str(strict.get('v92_event_'+suffix,'')),trigger=str(strict.get('trigger','V9.2 STRICT')))
        if p:self.plans[symbol]['V9.3S']=smc_plan(p)
        o93=view('V9.3S','SMC92',a92,st92,p['direction'] if p else None,valid)
        if base=='CL':
            p,reasonh,_=preh(symbol,strict,price,fee,slip) if valid else (None,'STALE',None)
            self._audit_smc(symbol,bar,'V9.3H-SK',strict,price,RULEH,reasonh,fee,slip)
            if p:self.plans[symbol]['V9.3H-SK']=smc_plan(p)
            oh=view('V9.3H-SK','SMC92',a92,st92,p['direction'] if p else None,valid)
        elif base in ('SOL','XAU'):
            hclose=bar//3600*3600;fresh=bool(len(sk_rows)>=sk.MIN_H1 and stamp(sk_rows,3600)==hclose)
            side='NEUTRAL';cand=None
            if fresh:
                key=(symbol,hclose)
                if key not in self.sk_cache:
                    frame=sk.normalized_frame(sk_rows,hclose)
                    clean=len(frame)>=sk.MIN_H1 and (base!="SOL" or bool((np.diff(frame.index.to_numpy(dtype="datetime64[s]").astype("int64"))==3600).all()))
                    if clean:
                        x=sk.features(frame).iloc[-1]
                        b=int(x.macro)
                        clean=all(math.isfinite(float(z)) for z in (x.sk,x.sk_signal,x.atr)) and x.atr>0
                        side='LONG' if b==1 and x.sk>x.sk_signal else 'SHORT' if b==-1 and x.sk<x.sk_signal else 'NEUTRAL'
                    self.sk_cache={k:v for k,v in self.sk_cache.items() if k[0]!=symbol}
                    # Do not cache missing history; refresh may repair it within the hour.
                    if clean:self.sk_cache[key]=(side,{k:float(x[k]) if math.isfinite(float(x[k])) else None for k in ("macro","sk","sk_signal","atr","adx","chop","rvol")})
                fresh=key in self.sk_cache
                side,diag=self.sk_cache.get(key,('NEUTRAL',{}))
                self.indicators[symbol]['SK']=dict(diag)
                if fresh and bar==hclose:
                    d=sk.diagnose(symbol,sk_rows,hclose,price,fee,slip)
                    self.indicators[symbol]['SK']=d
                    if d.get('status')=='CANDIDATE' or d.get('reason')=='COST_R_GATE':
                        self._audit_cost(symbol,bar,'V9.3H-SK',d,d.get('reason'),fee,slip)
                    if d.get('status')=='CANDIDATE':
                        cand=d.get('side')
                        self.plans[symbol]['V9.3H-SK']=dict(d,style='SPECIAL_K_QUALITY',profile='',quality=0,cycle=str(hclose),trigger='H1 SPECIAL K + QUALITY')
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
