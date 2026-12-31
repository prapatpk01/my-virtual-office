"""PAPER shadow Council: exact strategy signal analysis, review advice only.
No order methods or account mutations. Runtime can discard this result safely."""
import math, logging
from .adaptive_cost_audit import compare,single_tp_plan
from dataclasses import replace
from . import adaptive_v92 as economics
from .adaptive_hybrid_v93s import RULES as STRICT_RULES
import numpy as np
from . import aegis, adaptive_council as c, adaptive_v84_indicator as i84, indicator_engine as i92
from . import adaptive_simple_v93 as simple, adaptive_sk_quality as sk
from .adaptive_hybrid_v93s import smc_preflight as pre93
from .adaptive_hybrid_sk import smc_preflight as preh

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

def side84(ind,price,fee=.0006,slip=.0001,*,limit=.15):
    if bool(ind.get('long_signal'))==bool(ind.get('short_signal')):return None
    side='LONG' if ind.get('long_signal') else 'SHORT';sg=1 if side=='LONG' else -1
    sl=float(ind.get('sl') or 0);r=sg*(price-sl)
    if min(price,sl,r)<=0:return None
    r=max(r,.0025*price)
    return side if r<=.03*price and 2*(fee+slip)*price/r<=limit else None

class Shadow:
    def __init__(self):
        self.sk_cache={}
        self.reviews={}
        self.plans={};self.indicators={}
    def opinions(self,symbol,all5,all15,all1,all4,sk_rows,bar,price,fee=.0006,slip=.0001,*,live_entry=False):
        base=symbol.split('/')[0];f5=all5[-179:];f15=all15[-139:];f1=all1[-89:]
        crypto=base in ("BTC","SOL")
        valid=bool(len(f5)>=70 and len(f15)>=50 and len(f1)>=60 and valid_window(f5,300,bar,crypto) and valid_window(f15,900,bar,crypto) and valid_window(f1,3600,bar,crypto))
        old=i84.compute(f5,f15,f1) if valid else {};strict=i92.compute(f5,f15,f1) if valid else {}
        self.plans[symbol]={};self.indicators[symbol]={'V8.4':old,'V9.2':strict,'SIMPLE':{},'SK':{}}
        a84,st84=context(old);a92,st92=context(strict)
        def approved(version,plan,reason):
            try:plan.update(single_tp_plan(plan))
            except (KeyError, ValueError, TypeError, OverflowError):return False
            result=compare(version,base,plan,reason,fee,slip)
            if not result:return False
            logging.getLogger(__name__).info(
                "[COST LIVE] %s %s %s cost=%.4fR netRR=%.4f old=%s entry_gate=%s",
                symbol,version,result["side"],result["cost_r"],result["net_rr"],reason,result["proposed"])
            if result["proposed"]!="PASS":return False
            plan["net_rr"]=result["net_rr"]
            return True
        sd84=side84(old,price,fee,slip,limit=math.inf if live_entry else .15) if valid else None
        if sd84:
            sg=1 if sd84=='LONG' else -1;r=max(sg*(price-float(old['sl'])),.0025*price)
            self.plans[symbol]['V8.4']=dict(side=sd84,entry=price,sl=price-sg*r,tp1=price+sg*1.22*r,tp2=price+sg*1.68*r,style='SMC_MTF_V2',profile='',quality=float(old.get('quality_score',0)),cycle=str(old.get('amd_cycle_id','')),trigger=old.get('trigger','V8.4 SMC')+(' | V8.4 COST20' if live_entry else ' | V8.4 COST15'))
            if live_entry and not approved('V8.4',self.plans[symbol]['V8.4'],'PASS' if side84(old,price,fee,slip) else 'COST_R_GATE'):
                del self.plans[symbol]['V8.4']
                sd84=None
        o84=view('V8.4','SMC84',a84,st84,sd84,valid)
        if base=='BTC':
            ref=stamp(all15,900)
            ready=(valid and min(len(all5),len(all15),len(all1),len(all4))>=200 and valid_window(all4,14400,bar,True))
            d=simple.diagnose(symbol,all5,all15,all1,all4,ref) if ready else {}
            ready=ready and 'bias_4h' in d
            b=d.get('bias_4h',0);e9=d.get('ema9');e21=d.get('ema21')
            side='LONG' if b==1 and e9 is not None and e21 is not None and e9>=e21 else 'SHORT' if b==-1 and e9 is not None and e21 is not None and e9<=e21 else 'NEUTRAL'
            strong=side in c.SIDES and e9!=e21
            plan,reason=simple.build_plan(d,price,1000,1000,fee=fee,slip=slip,min_net_rr=0. if live_entry else 1.10) if ref==bar else (None,'NOT_FRESH_TRIGGER')
            if live_entry and reason=='NET_RR':logging.getLogger(__name__).info('[COST LIVE] BTC SIMPLE NET_RR blocked')
            self.indicators[symbol]['SIMPLE']=d
            candidate=plan['side'] if plan else None
            if plan:
                p=dict(plan,tp1=plan['tp'],tp2=plan['tp'],style='SIMPLE_PULLBACK_V93',trigger='4H EMA20/50 | M15 EMA9/21 pullback+BOS',quality=0,cycle=str(ref),rvol=d.get('rvol',0),atr_1h=d.get('atr_1h',0))
                if not live_entry or approved('V9.3H-SK',p,'PASS'):
                    self.plans[symbol].update({'V9.3H-SK':p,'V9.3S':p})
                else:candidate=None
            return [view('V9.3H-SK','SIMPLE',side,strong,candidate,ready),view('V9.3S','SIMPLE',side,strong,candidate,ready),o84]
        p,_,_=pre93(symbol,strict,price,fee,slip) if valid else (None,'STALE',None)
        raw=None;cost=None
        if live_entry and valid and base in ('SOL','XAU','CL'):
            # Evaluate economic gates on the new target, while preserving technical filters.
            rules={**STRICT_RULES,base:dict(STRICT_RULES[base],cost_r=None)}
            raw,reason,cost=pre93(symbol,strict,price,fee,slip,rules=rules,profile=replace(economics.active_profile(),min_net_rr=0.))
            if raw:
                p=dict(raw) if approved('V9.3S',raw,'COST_R_GATE' if base=='CL' and cost>.15 else 'PASS') else None
            else:p=None
        def smc_plan(p):
            side=p['direction'];suffix='long' if side=='LONG' else 'short'
            return dict(p,side=side,style='SMC_MTF_V2',quality=p['quality_score'],cycle=str(strict.get('v92_event_'+suffix,'')),trigger=str(strict.get('trigger','V9.2 STRICT')))
        if p:self.plans[symbol]['V9.3S']=smc_plan(p)
        o93=view('V9.3S','SMC92',a92,st92,p['direction'] if p else None,valid)
        if base=='CL':
            p,_,_=preh(symbol,strict,price,fee,slip) if valid else (None,'STALE',None)
            if live_entry:
                p=dict(raw) if raw and approved('V9.3H-SK',raw,'PASS' if cost<=.18 else 'COST_R_GATE') else None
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
                    candidate=d.get('status')=='CANDIDATE'
                    if live_entry and (candidate or d.get('reason')=='COST_R_GATE'):
                        candidate=approved('V9.3H-SK',d,d['reason'])
                        if candidate:d.update(status='CANDIDATE',reason='PASS')
                    if candidate:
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
