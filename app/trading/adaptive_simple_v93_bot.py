"""V9.3 PAPER primary strategy adapter; legacy V9.2 positions drain unchanged.
No authenticated order path. Configured symbols use PAPER only, next closed M5 open, adverse-first SL/TP.
"""
from __future__ import annotations
import json,math,os,time
from dataclasses import asdict
from .adaptive_trading_bot import TradingBot, Position
from .adaptive_simple_v93 import build_plan,manage,FEE,SLIP,profile_for
STYLE="SIMPLE_PULLBACK_V93"
def asset(symbol):return symbol.split('/')[0].replace('USDT','').upper()
def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,list):return [clean(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return None
    # Explicit conversion for numpy scalar types from diagnostic calculations.
    if hasattr(value,'item'):return clean(value.item())
    return value
class SimpleV93Bot(TradingBot):
    def __init__(self,*args,**kwargs):
        self.simple_last=None;self.simple_pending=None;self.simple_context={};self.simple_gap=False
        self.simple_event_ts=None;self.simple_funding_rate,self.funding_period={'XAU':(.0001711,14400),'CL':(.000406,14400)}.get(asset(args[0] if args else kwargs['symbol']),(.0001,28800))
        super().__init__(*args,**kwargs)
        if not self.paper and not getattr(self,'_council_live_adapter',False):raise RuntimeError('V9.3 PAPER ONLY')
    @staticmethod
    def _identity():pass
    @property
    def is_simple(self):return self.position is not None and self.position.style==STYLE
    def load_state(self):
        super().load_state()
        if self.state_file and os.path.isfile(self.state_file):
            try:
                with open(self.state_file,encoding='utf-8') as f:r=json.load(f)
                self.simple_last=r.get('simple_last')
                self.simple_pending=r.get('simple_pending')
                self.simple_context=r.get('simple_context') or {}
                self.simple_gap=bool(r.get('simple_gap',False) or (r.get('position') and self.position is None))
            except Exception:
                self.simple_gap=True
    def save_state(self):
        if not self.state_file:return
        os.makedirs(os.path.dirname(self.state_file) or '.',exist_ok=True)
        tmp=self.state_file+'.tmp'
        with open(tmp,'w',encoding='utf-8') as f:
            json.dump(clean(dict(position=asdict(self.position) if self.position else None,
              cooldown_remaining=self.cooldown_remaining,blocked_amd_cycle_id=self.blocked_amd_cycle_id,
              recent_outcomes=self.recent_outcomes[-3:],symbol_pause_until=self.symbol_pause_until,
              simple_last=self.simple_last,simple_pending=self.simple_pending,simple_context=self.simple_context,
              simple_gap=self.simple_gap,smc_last=getattr(self,"smc_last",None),sk_last=getattr(self,"sk_last",None),hybrid_build_seen=getattr(self,"hybrid_build_seen",None),council_outbox=getattr(self,"council_outbox",[]),council_entry_bar=getattr(self,"council_entry_bar",-1))),f,allow_nan=False)
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,self.state_file)
    def check_price(self,price,i=None):
        # Primary V9.3 uses closed candles for the PAPER fill model used in research.
        # Do not apply legacy TP1/runner management to new single-target positions.
        if self.is_simple:return None
        return super().check_price(price,i)
    def on_bar(self,i,*args,**kwargs):
        # This method can only drain existing SMC positions; cannot open legacy trades.
        if self.position and not self.is_simple:return super().on_bar(i,*args,**kwargs)
        self.last_signal='WAIT V9.3 CLOSED M5';return None
    def aegis_exit(self,price):
        if self.is_simple:return None
        return super().aegis_exit(price)
    def _record_outcome(self,total_pnl):
        if self.is_simple:
            self.recent_outcomes=(self.recent_outcomes+['W' if total_pnl>0 else 'L'])[-3:]
        else:super()._record_outcome(total_pnl)
    def _paper_costs(self,p,price,qty):
        if p.style!=STYLE:return super()._paper_costs(p,price,qty)
        if not self.paper:raise RuntimeError('V9.3 PAPER ONLY')
        sg=1 if p.direction=='LONG' else -1;fill=price*(1-sg*p.paper_slippage)
        # All accrued funding allocated once on final exit (single target).
        return fill,fill*qty*p.paper_fee_rate,p.funding_total
    def _close(self,price,reason):
        simple=self.is_simple;t=self.simple_event_ts if self.simple_event_ts is not None else time.time()
        event=super()._close(price,reason)
        if simple:
            self.cooldown_remaining=0;self.symbol_pause_until=max(self.symbol_pause_until,t+1800)
            event['paper_event_ts']=t;event['v93_profile']=profile_for(self.symbol)['name'];self.save_state()
        return event
    def _open_simple(self,d,px,t,equity,cash,margin,allowed):
        if not self.paper or self.position or self.simple_gap or d.get('symbol')!=self.symbol:return None,'PAPER_GUARD'
        if not allowed:return None,'PORTFOLIO_GUARD'
        if t<self.symbol_pause_until:return None,'COOLDOWN'
        plan,why=build_plan(d,px,equity,cash,margin=margin,leverage=min(self.leverage,20),fee=FEE,slip=SLIP,paper=True)
        if not plan:return None,why
        sg=1 if plan['side']=='LONG' else -1;qty=min(plan['size'],self.risk_usdt/(plan['estimated_max_risk']/plan['size']))
        entry=plan['entry'];fill=entry*(1+sg*SLIP);fee=fill*qty*FEE;netrisk=plan['estimated_max_risk']*qty/plan['size']
        payload=dict(symbol=self.symbol,direction=plan['side'],entry=entry,sl=plan['sl'],tp=plan['tp'],tp1=plan['tp'],tp2=plan['tp'],
                     style=STYLE,entry_build=getattr(self,"entry_build",""),strategy=profile_for(self.symbol)['name'],trigger='4H EMA20/50 | M15 EMA9/21 pullback+BOS | profile RVOL',
                     size=qty,risk_usdt=netrisk,net_risk_usdt=netrisk,net_rr=plan['net_rr'],v93_profile=profile_for(self.symbol)['name'],
                     tss_bias='LONG' if d['bias_4h']==1 else 'SHORT',rvol=d['rvol'],atr_1h=d['atr_1h'],
                     sl_pct=100*abs(entry-plan['sl'])/entry,paper_event_ts=t,fee_data_complete=True)
        if self.execution_callback:self.execution_callback('OPEN_'+plan['side'],payload)
        self.position=Position(direction=plan['side'],entry=entry,sl=plan['sl'],initial_sl=plan['sl'],tp=plan['tp'],tp1=plan['tp'],tp2=plan['tp'],
            size=qty,initial_size=qty,strategy=profile_for(self.symbol)['name'],trigger=payload['trigger'],opened_at=t,style=STYLE,
            entry_build=payload['entry_build'],tss_bias=payload['tss_bias'],structure='M15_PULLBACK_BOS',entry_fee_usdt=fee,entry_fee_remaining_usdt=fee,fees_paid_usdt=fee,
            fee_data_complete=True,actual_entry_price=fill,initial_risk_usdt=netrisk,accounting_version='paper_v9',
            paper_fee_rate=FEE,paper_slippage=SLIP,paper_funding_rate=self.simple_funding_rate,funding_cursor=t)
        self.counts['entries']+=1
        self.save_state();self.last_signal='OPEN '+plan['side']+' SIMPLE V9.3'
        return dict(payload,event='OPEN',position_id=self._position_id(self.position),opened_at=t,
                    actual_entry_price=fill,initial_risk_usdt=netrisk,entry_fee_usdt=fee,accounting_version='paper_v9'),'PASS'
    def simple_bar(self,bar,diag=None,*,equity=0.,cash=0.,margin=0.,allowed=False):
        """One closed 5M bar, optional fresh M15 decision for the *following* open.
        Historical catchup processes only previously persisted pending entry, no new stale orders.
        """
        t,o,h,l,c,v=bar;t=int(t);events=[]
        if self.simple_last is not None and t<=self.simple_last:return events
        if not all(math.isfinite(float(x)) for x in (o,h,l,c,v)) or l<=0 or l>min(o,c) or h<max(o,c):return events
        if self.simple_last is not None and t-self.simple_last!=300:
            self.simple_pending=None
            # Scheduled commodity market closures can legitimately leave gaps.
            # Do not fabricate missed fills; process next observed open with gap protection.
            if self.is_simple and asset(self.symbol) not in {'XAU','XAG','CL','WTI','BRENT'}:self.simple_gap=True
        self.simple_last=t;self.simple_event_ts=t
        if self.simple_gap:
            self.last_signal='PAUSED DATA_GAP — position retained for review'
            self.save_state();return events
        if self.position and not self.is_simple:
            # Legacy lifecycle elsewhere; do not arm the new strategy while occupied.
            self.simple_pending=None;self.save_state();return events
        old=self.position is not None
        if self.is_simple:
            p=self.position;sg=1 if p.direction=='LONG' else -1
            if t%self.funding_period==0 and t>p.funding_cursor:
                p.funding_total-=p.size*o*self.simple_funding_rate;p.funding_cursor=t
            # Existing OPEN gap protection precedes time/context management.
            if sg*(o-p.sl)<=0:events.append(self._close(o,'SL'))
            elif sg*(o-p.tp)>=0:events.append(self._close(p.tp,'TP'))
            else:
                prior=dict(self.simple_context)
                if prior.get('bar_id')!=t:prior['ema8_13_flip']=0
                if t-int(prior.get('bar_id') or 0)>3600:prior['bias_4h']=0
                why=manage(dict(entry=p.entry,initial_sl=p.initial_sl,side=p.direction,opened_at=p.opened_at,
                                mfe_price=p.entry+sg*p.mfe_price,profile=profile_for(self.symbol)['name']),o,t,prior)
                if why!='HOLD':events.append(self._close(o,why))
        pending=self.simple_pending;self.simple_pending=None
        if not old and pending and int(pending.get('bar_id',-1))==t:
            ev,why=self._open_simple(pending,o,t,equity,cash,margin,allowed)
            if ev:events.append(ev)
            else:self.last_signal='WAIT '+why
        if self.is_simple:
            p=self.position;sg=1 if p.direction=='LONG' else -1;adverse=l if sg==1 else h;fav=h if sg==1 else l
            # Adverse first: a 5M bar touching both levels closes at SL.
            p.mae_price=max(p.mae_price,sg*(p.entry-adverse));self.simple_event_ts=t+299
            if sg*(adverse-p.sl)<=0:events.append(self._close(p.sl,'SL'))
            else:
                p.mfe_price=max(p.mfe_price,sg*(fav-p.entry))
                if sg*(fav-p.tp)>=0:events.append(self._close(p.tp,'TP'))
        if diag is not None:
            d=clean(diag);self.simple_context=d
            self.last_signal=f"{d.get('status','WAIT')} {d.get('reason','-')}"
            if (d.get('status')=='CANDIDATE' and allowed and not self.position and
                int(d.get('bar_id') or 0)==t+300 and t+300>=self.symbol_pause_until and not self.simple_gap):
                self.simple_pending=d
        self.simple_event_ts=None;self.save_state();return events
