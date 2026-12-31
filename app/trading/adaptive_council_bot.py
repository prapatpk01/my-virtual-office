"""PAPER-only execution adapter for approved Council positions.
The candidate's own entry geometry and original stop/targets are preserved.
AEGIS and portfolio checks must be supplied by the single runner before entry.
"""
from __future__ import annotations
import math,time,os,json,copy
from functools import wraps
from dataclasses import replace
from .adaptive_hybrid_sk import HybridSKBot,BUILD
from .adaptive_trading_bot import Position,TradingBot,BE_LOCK_R,STRONG_RUNNER_FLOOR_R
from .adaptive_simple_v93_bot import STYLE as SIMPLE
from .adaptive_sk_quality import STYLE as SK
from . import adaptive_v92 as v92,adaptive_simple_v93 as simple,adaptive_council as council

def journaled(fn):
    """Persist the PAPER mutation and its ledger event in one atomic state write.
    Nested native management calls share the outer transaction.
    """
    @wraps(fn)
    def wrapped(self,*args,**kwargs):
        if not self.paper and not self._council_tx and self.live_pending:raise RuntimeError("Uncertain exchange mutation; manual reconciliation required")
        if self._council_tx or (fn.__name__!="council_open" and not (self.position and self.position.council_origin)):
            return fn(self,*args,**kwargs)
        fields=("position","cooldown_remaining","blocked_amd_cycle_id","recent_outcomes","symbol_pause_until","simple_last","simple_pending","simple_event_ts","counts","last_signal","council_entry_bar","council_outbox")
        prior={k:copy.deepcopy(getattr(self,k,None)) for k in fields}
        self._council_tx=True
        try:
            result=fn(self,*args,**kwargs)
            event=result[1] if fn.__name__=="apply_council_review" and result else result
            if isinstance(event,dict) and event.get("event") in {"OPEN","PARTIAL","CLOSE"}:
                event.setdefault("paper_event_ts",time.time())
                self.council_outbox.append(dict(event))
            self._council_tx=False
            if any(getattr(self,k,None)!=value for k,value in prior.items()):self.save_state()
            if not self.paper:self.finish_live_intent()
            return result
        except Exception:
            for name,value in prior.items():setattr(self,name,value)
            raise
        finally:self._council_tx=False
    return wrapped

class CouncilPaperBot(HybridSKBot):
    def __init__(self,*args,**kwargs):
        self._council_tx=False;self.council_outbox=[];self.council_entry_bar=-1
        super().__init__(*args,**kwargs)
    def load_state(self):
        super().load_state()
        if self.state_file and os.path.isfile(self.state_file):
            try:
                with open(self.state_file,encoding="utf-8") as f:raw=json.load(f)
                outbox=raw.get("council_outbox",[])
                if not isinstance(outbox,list) or any(not isinstance(e,dict) or not e.get("position_id") for e in outbox):raise ValueError("invalid Council outbox")
                self.council_outbox=outbox;self.council_entry_bar=int(raw.get("council_entry_bar",-1))
            except (OSError,ValueError,TypeError):self.simple_gap=True
    def save_state(self):
        if not self._council_tx:super().save_state()
    def acknowledge_event(self,event):
        key=lambda e:(e.get("position_id"),e.get("event"),e.get("reason",""))
        old=self.council_outbox
        self.council_outbox=[e for e in old if key(e)!=key(event)]
        if self.council_outbox!=old:
            try:self.save_state()
            except Exception:
                self.council_outbox=old;raise
    def eligible_opinions(self,opinions,plans,indicators):
        """Local engine entry gates are checked before arbitration, not after a winning vote."""
        from .adaptive_council_shadow import context
        result=[]
        for o in opinions:
            p=plans.get(o.version,{})
            if o.candidate and p.get("style")=="SMC_MTF_V2":
                cycle=str(p.get("cycle") or "")
                if float(p.get("quality",0))<self._required_quality() or (cycle and cycle==self.blocked_amd_cycle_id):
                    side,strong=context(indicators.get("V8.4" if o.version=="V8.4" else "V9.2",{}))
                    o=replace(o,side=side,strong=strong,candidate=False)
            result.append(o)
        return result

    @journaled
    def council_open(self,origin,plan,decision,price,bar,cash,equity,used,risk_cap,margin_cap,allowed,live_risk_cap=None):
        if self.position or self.simple_gap or not allowed or decision.action!="PASS" or decision.origin!=origin or time.time()<self.symbol_pause_until or int(bar)<=self.council_entry_bar:return None
        if not self.paper:
            from .adaptive_cost_audit import single_tp_plan
            try:plan=single_tp_plan(plan)
            except (KeyError, ValueError, TypeError, OverflowError):return None
        side=plan.get("side");sg=1 if side=="LONG" else -1 if side=="SHORT" else 0
        if not sg or side!=decision.side:return None
        # Quote is exactly the revalidated observed price, not a stale candidate target.
        e=float(plan.get("entry",0));sl=float(plan.get("sl",0));t1=float(plan.get("tp1",0));t2=float(plan.get("tp2",0))
        if not all(math.isfinite(x) and x>0 for x in (e,sl,t1,t2,price)) or abs(e-price)>1e-9*price or min(sg*(e-sl),sg*(t1-e),sg*(t2-t1))<0 or sg*(e-sl)<=0 or sg*(t1-e)<=0:return None
        style=plan["style"];profile=str(plan.get("profile") or "") if style=="SMC_MTF_V2" else ""
        if origin=="V8.4":profile=""
        if origin in ("E4","E5"):
            if self.paper or style!={"E4":"BREAKOUT","E5":"AUCTION"}[origin] or decision.independent<3:return None
        elif style not in (SK,SIMPLE,"SMC_MTF_V2") or origin not in council.VERSIONS:return None
        if not all(math.isfinite(float(x)) for x in (cash,equity,used,risk_cap,margin_cap,self.leverage)) or min(cash,equity,risk_cap,margin_cap,self.leverage)<=0 or used<0:return None
        q=float(plan.get("quality",0));cycle=str(plan.get("cycle","") or "")
        if style=="SMC_MTF_V2":
            if q<self._required_quality() or (cycle and cycle==self.blocked_amd_cycle_id):return None
        fee=float(os.getenv("PAPER_FEE_RATE","0.0006"));slip=float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001"))
        if not all(math.isfinite(x) and 0<=x<=.01 for x in (fee,slip)):return None
        if self.paper and origin=="V8.4" and 2*(fee+slip)*price/abs(e-sl)>.15:return None
        if not self.paper:
            from .adaptive_cost_audit import compare
            result=compare(origin,self.symbol.split('/')[0],plan,'PASS',fee,slip)
            if not result or result['proposed']!='PASS':
                self.last_signal=result['proposed'] if result else 'INVALID_ECONOMICS'
                return None
            plan=dict(plan,net_rr=result['net_rr'])
        actual=e*(1+sg*slip);stop=sl*(1-sg*slip);unit=sg*(actual-stop)+fee*(actual+stop)
        scale=1. if origin=="V8.4" or style==SIMPLE else .5
        budget=scale*min(risk_cap,.005*max(0,min(cash,equity)))
        margin=min(scale*margin_cap,.95*max(0,min(cash,equity)-used))
        if min(budget,margin,unit)<=0:return None
        if self.paper:
            qty=min(budget/unit,margin*min(20,self.leverage)/e)
        else:
            from .live_execution_rules import live_size
            mode=os.getenv("COUNCIL_LIVE_SIZING","fixed").strip().lower()
            configured_cap=float(os.getenv("COUNCIL_LIVE_MAX_LOSS_USDT","5"))
            if live_risk_cap is not None:
                if not math.isfinite(live_risk_cap) or live_risk_cap<=0:return None
                configured_cap=min(configured_cap,live_risk_cap)
            qty,why=live_size(e,unit,cash,equity,min(20,self.leverage),margin_cap,configured_cap,mode)
            if not qty:
                self.last_signal=why
                return None
        if not math.isfinite(qty) or qty<=0:return None
        now=time.time();ef=actual*qty*fee;netrisk=qty*unit
        payload=dict(symbol=self.symbol,direction=side,entry=e,sl=sl,tp=t2,tp1=t1,tp2=t2,size=qty,risk_usdt=netrisk,initial_risk_usdt=netrisk,style=style,strategy=origin+"_"+style,trigger=str(plan.get("trigger",origin)),entry_build=BUILD,council_origin=origin,single_tp=bool(plan.get("single_tp")),council_votes=decision.support,quality_score=q,net_rr=plan.get("net_rr",0),rvol=plan.get("rvol",0),atr_1h=plan.get("atr_1h",0),tss_bias=side,structure=plan.get("structure",""),atr=plan.get("atr",0),sk=plan.get("sk"),sk_signal=plan.get("sk_signal"),adx=plan.get("adx"),chop=plan.get("chop"),macro=plan.get("macro"),cost_r=2*(fee+slip)*price/abs(e-sl),tp1_r=abs(t1-e)/abs(e-sl),tp2_r=abs(t2-e)/abs(e-sl),v92_profile=profile)
        if self.execution_callback:
            result=self.execution_callback("OPEN_"+side,payload)
            if self.paper:
                if not isinstance(result,dict) or result.get("paper") is not True:raise RuntimeError("Council accepts PAPER simulation only")
            else:
                qty,actual,ef,fee_known,sl,t2,sl_id=self.confirm_open(result,qty,e,sl,t2,sg)
                t1=t2 if style==SIMPLE or plan.get("single_tp") else t1
                netrisk=qty*abs(actual-sl)+ef+qty*sl*fee
                payload.update(signal_entry=e,entry=actual,size=qty,sl=sl,tp=t2,tp1=t1,tp2=t2,initial_risk_usdt=netrisk,risk_usdt=netrisk,exchange_order_id=str(result.get("id") or (result.get("info") or {}).get("orderId") or ""),entry_fill_verified=bool(result.get("_fill_history_verified")),margin_mode=result.get("_margin_mode"),exchange_leverage=result.get("_leverage"),position_value=qty*actual,margin_usdt=result.get("_entry_margin"))
                e=actual
        elif not self.paper:raise RuntimeError("Live execution callback missing")
        if self.paper:fee_known=True;sl_id=""
        accounting="paper_v9" if self.paper else "live_provisional"
        self.position=Position(direction=side,entry=e,sl=sl,initial_sl=sl,tp=t2,tp1=t1,tp2=t2,size=qty,initial_size=qty,strategy=payload["strategy"],trigger=payload["trigger"],opened_at=now,style=style,tss_bias=side,amd_cycle_id=cycle,quality_score=q,entry_fee_usdt=ef,entry_fee_remaining_usdt=ef,fees_paid_usdt=ef,fee_data_complete=fee_known,actual_entry_price=actual,initial_risk_usdt=netrisk,accounting_version=accounting,sl_algo_id=sl_id,paper_fee_rate=fee,paper_slippage=slip,paper_funding_rate=self.simple_funding_rate,funding_cursor=now,entry_build=BUILD,v92_profile=profile,council_origin=origin,single_tp=bool(plan.get("single_tp")),signal_entry=float(payload.get("signal_entry",0)),exchange_order_id=str(payload.get("exchange_order_id","")),entry_fill_verified=bool(payload.get("entry_fill_verified")))
        self.simple_pending=None;self.simple_last=int(bar)-300;self.simple_event_ts=None
        self.council_entry_bar=int(bar);self.counts["entries"]+=1;self.save_state()
        if plan.get("decision_context"):payload["decision_context"]=plan["decision_context"]
        return dict(payload,event="OPEN",position_id=self._position_id(),opened_at=now,actual_entry_price=actual,entry_fee_usdt=ef,fee_data_complete=fee_known,accounting_version=accounting)
    def accrue_funding(self,mark,now):
        p=self.position
        if p and p.council_origin and self.is_simple:
            cursor=p.funding_cursor or p.opened_at;periods=max(0,int(now//self.funding_period)-int(cursor//self.funding_period))
            if periods and math.isfinite(mark) and mark>0:
                p.funding_total-=periods*p.size*mark*self.simple_funding_rate;p.funding_cursor=now;self.save_state()
            return
        return super().accrue_funding(mark,now)
    def _paper_costs(self,p,price,qty):
        if p.council_origin and self.is_simple:
            self.accrue_funding(price,time.time())
            sg=1 if p.direction=="LONG" else -1;fill=price*(1-sg*p.paper_slippage)
            fund=p.funding_total*min(1.,qty/max(p.size,1e-12));p.funding_total-=fund
            return fill,fill*qty*p.paper_fee_rate,fund
        return super()._paper_costs(p,price,qty)
    def _close(self,price,reason):
        p=self.position;origin=p.council_origin if p else ""
        if origin:self.simple_event_ts=None
        ev=super()._close(price,reason)
        if origin:
            ev["council_origin"]=origin
            ev["single_tp"]=p.single_tp
            self.symbol_pause_until=max(self.symbol_pause_until,time.time()+1800);self.simple_pending=None;self.save_state()
        return ev
    @journaled
    def check_price(self,price,i=None):
        p=self.position
        if not p or not p.council_origin:return super().check_price(price,i)
        
        if not math.isfinite(price) or price<=0:return None
        sg=1 if p.direction=="LONG" else -1
        self._update_excursions(price)
        if sg*(price-p.sl)<=0:return self._close(price,"LOCKED_SL" if p.be_moved else "SL")
        if self.is_simple or p.single_tp:
            if sg*(price-p.tp)>=0:return self._close(p.tp,"TP")
            return None
        if not p.tp1_hit and sg*(price-p.tp1)>=0:
            # Half of what remains after a Council reduction; never consume runner accidentally.
            ev=self._partial(p.tp1,p.size*.5,"TP1",abs(p.tp1-p.entry)/abs(p.entry-p.initial_sl))
            p.size-=float(ev["size"]);p.tp1_hit=True;p.be_moved=True;p.runner_active=True
            if self.is_sk:lock=p.entry
            elif p.v92_profile:lock=v92.runner_lock(p.entry,p.initial_sl,p.direction,p.paper_fee_rate,p.paper_slippage,BE_LOCK_R)
            else:
                r=abs(p.entry-p.initial_sl)
                strong=bool((i or {}).get("runner_momentum_long" if sg==1 else "runner_momentum_short"))
                trail=float((i or {}).get("runner_trail_long" if sg==1 else "runner_trail_short",0) or 0)
                lock=p.entry-sg*STRONG_RUNNER_FLOOR_R*r if strong else p.entry+sg*BE_LOCK_R*r
                if strong and trail>0 and sg*(trail-lock)>0 and sg*(price-trail)>0:lock=trail
            p.sl=max(p.sl,min(lock,price)) if sg==1 else min(p.sl,max(lock,price))
            if not self.paper:self._amend_exchange_sl(p.sl)
            ev["council_origin"]=p.council_origin;self.save_state();return ev
        if p.tp1_hit and sg*(price-p.tp2)>=0:return self._close(p.tp2,"TP2")
        return None
    @journaled
    def native_council_manage(self,indicators,price):
        p=self.position
        if not p or not p.council_origin:return None
        if p.council_origin in ("E4","E5"):return None
        if self.is_simple:
            why=simple.manage(dict(entry=p.entry,initial_sl=p.initial_sl,side=p.direction,opened_at=p.opened_at,mfe_price=p.entry+(1 if p.direction=="LONG" else -1)*p.mfe_price,profile="SIMPLE_PULLBACK_BTC"),price,time.time(),indicators or {})
            return self._close(price,why) if why!="HOLD" else None
        if self.is_sk:return None
        if not indicators:return None
        self._observed_price=price
        try:return TradingBot.on_bar(self,indicators,price=price)
        finally:self._observed_price=None
    @journaled
    def apply_council_review(self,opinions,bar,price,adverse_critical=False,audit_inputs=None,structure_exit=False):
        p=self.position
        if not p or not p.council_origin or not math.isfinite(price) or price<=0:return None,None
        state=council.ReviewState(self._position_id(p),p.council_last_review,p.council_opp_streak,p.council_reduced)
        dec=council.review(opinions,p.direction,state,bar,aegis_adverse_critical=adverse_critical,structure_exit=structure_exit)
        p.council_last_review=state.last_bar;p.council_opp_streak=state.opposing_streak
        def attach(ev):
            if audit_inputs:
                from .trade_journal import snapshot
                ev["decision_context"]=snapshot(bar,opinions,dec,*audit_inputs,adverse=bool(adverse_critical))
            return dec,ev
        if dec.action=="EXIT":
            ev=self._close(price,"COUNCIL_EXIT");ev["council_reason"]=dec.reason;return attach(ev)
        if dec.action=="REDUCE" and not p.council_reduced:
            ev=self._partial(price,p.size*.5,"COUNCIL_REDUCE",0.)
            p.size-=float(ev["size"]);p.council_reduced=True
            council.mark_filled(state,"REDUCE");p.council_opp_streak=state.opposing_streak
            ev.update(council_origin=p.council_origin,council_reason=dec.reason)
            self.save_state();return attach(ev)
        self.save_state();return dec,None
