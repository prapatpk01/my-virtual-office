"""Isolated PAPER replay ledger. No connector/order callbacks; V9.2 state untouched."""
from __future__ import annotations
import json,math,os,tempfile
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
from .adaptive_v93 import ACTIVE,FEE,SLIP,FUNDING_EST,plan,runner_lock
NY=ZoneInfo('America/New_York')
def root(symbol):return symbol.split('/')[0].replace('USDT','').upper()
def session(symbol,t):
    if root(symbol) not in ('XAU','XAG','CL','WTI','BRENT'):return True
    d=datetime.fromtimestamp(t,NY)
    return d.weekday()<4 or (d.weekday()==4 and d.hour<17) or (d.weekday()==6 and d.hour>=17)

class Book:
    def __init__(self,profile=ACTIVE,fee=FEE,slip=SLIP,path=None):
        self.profile=profile;self.fee=fee;self.slip=slip;self.path=path
        self.s=dict(version='V9.3-regime-shadow-1',profile=profile.name,cash=1000.,peak=1000.,dd=0.,day=-1,daybase=1000.,
                    pos={},pending={},last={},marks={},cool={},trades=[],counts={},status={},unverified=0,bar_t=-1,bar_slots=0,bar_sides={},bar_eq=1000.,bar_cash=1000.,bar_margin=0.)
        if path and os.path.isfile(path):
            with open(path,encoding='utf-8') as f:stored=json.load(f)
            if stored.get('version')!=self.s['version'] or stored.get('profile')!=profile.name:raise ValueError('shadow version mismatch')
            self.s=stored
    def save(self):
        if not self.path:return
        os.makedirs(os.path.dirname(self.path) or '.',exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix='v93-shadow-',dir=os.path.dirname(self.path) or '.')
        try:
            with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(self.s,f,allow_nan=False);f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    def count(self,k):
        c=self.s['counts'];c[k]=c.get(k,0)+1
    def equity(self):
        s=self.s
        return s['cash']+sum(p['remaining']*(p['sg']*(s['marks'].get(sym,p['entry'])-p['fill'])-s['marks'].get(sym,p['entry'])*self.fee) for sym,p in s['pos'].items())
    def margin(self):
        return sum(p['remaining']*p['entry']/20 for p in self.s['pos'].values())
    def _book(self,sym,price,fraction,reason,t,full=False):
        s=self.s;p=s['pos'][sym];qty=p['remaining']*fraction;fill=price*(1-p['sg']*self.slip);fee=qty*fill*self.fee
        gross=qty*p['sg']*(fill-p['fill']);pnl=gross-fee;p['pnl']+=pnl;p['fees']+=fee;p['gross']+=gross
        p['remaining']-=qty;s['cash']+=pnl
        if not full:
            p['tp1_hit']=True;p['stop']=runner_lock(p['entry'],p['sl'],p['side'],self.fee,self.slip);self.count('TP1');return
        trade=dict(symbol=sym,side=p['side'],module=p['regime'],profile=p['profile'],reason=reason,entry_ts=p['opened'],exit_ts=t,
                   pnl=p['pnl'],gross=p['gross'],fees=p['fees'],funding=p['funding'],r=p['pnl']/p['risk'],tp1=p['tp1_hit'],
                   mfe_r=p['mfe']/abs(p['entry']-p['sl']),mae_r=p['mae']/abs(p['entry']-p['sl']),
                   source=p['source'],trigger=p['trigger'],target=p['target'])
        s['trades'].append(trade);s['pos'].pop(sym);s['cool'][sym]=t+1800;self.count('EXIT:'+reason)
    def _open(self,sym,candidate,price,t):
        s=self.s
        if t<s['cool'].get(sym,0) or not session(sym,t):self.count('BLOCK:SESSION_COOLDOWN');return
        if t!=s['bar_t']:self.count('BLOCK:OUT_OF_ORDER_ENTRY');return
        if s['bar_slots']>=2:self.count('BLOCK:PORTFOLIO_CAP');return
        if root(sym) in ('BTC','SOL') and any(root(k) in ('BTC','SOL') and side==candidate['side'] for k,side in s['bar_sides'].items()):
            self.count('BLOCK:CORRELATION');return
        eq=s['bar_eq'];base=s['daybase']
        if eq<=.98*base or eq<=.85*s['peak']:self.count('BLOCK:LOSS_GUARD');return
        budget=min(5.,.005*min(eq,s['bar_cash']));margin=min(20.,.95*max(0.,min(eq,s['bar_cash'])-s['bar_margin']))
        if min(budget,margin)<=0:return
        p=plan(candidate,price,self.profile,self.fee,self.slip,budget,margin)
        if not p:self.count('BLOCK:QUOTE_OR_NET_RR');return
        sg=1 if p['side']=='LONG' else -1;fill=price*(1+sg*self.slip);fee=fill*p['qty']*self.fee
        s['cash']-=fee;s['pos'][sym]=dict(p,sg=sg,fill=fill,remaining=p['qty'],opened=t,pnl=-fee,gross=0.,fees=fee,funding=0.,tp1_hit=False,mfe=0.,mae=0.)
        s['bar_slots']+=1;s['bar_sides'][sym]=p['side'];s['bar_cash']-=fee;s['bar_eq']-=fee;s['bar_margin']+=p['qty']*price/20
        self.count('ENTRY:'+p['regime'])
    def step(self,sym,bar,candidate=None,funding=None):
        """One CLOSED M5. Previously armed candidate fills only at this bar's OPEN.
        funding: signed actual settlement rate, tuple (adverse modeled rate,), or None.
        """
        s=self.s;t,o,h,l,c,v=bar;t=int(t)
        prior=s['last'].get(sym)
        if prior is not None and t<=prior:return
        if prior is not None and t-prior!=300:
            self.count('DATA_GAP');s['pending'].pop(sym,None)
            if sym in s['pos']:
                p=s['pos'].pop(sym);s['cash']-=p['pnl'];s['unverified']+=1
                # Unverifiable position is quarantined and excluded, not marked profit.
        # Freeze portfolio occupancy and equity at each global bar boundary.
        # A preceding symbol's intrabar close cannot free a slot for a later
        # symbol's entry at the same bar OPEN (cross-symbol lookahead).
        if t>s.get('bar_t',-1):
            s['bar_t']=t;s['bar_slots']=len(s['pos']);s['bar_sides']={k:p['side'] for k,p in s['pos'].items()}
            s['bar_eq']=self.equity();s['bar_cash']=s['cash'];s['bar_margin']=self.margin()
        s['last'][sym]=t;s['marks'][sym]=o
        day=t//86400
        if day>s['day']:s['day']=day;s['daybase']=s['bar_eq']
        old=s['pos'].get(sym)
        if old and funding is not None:
            rate=funding[0] if isinstance(funding,tuple) else old['sg']*funding
            amount=-old['remaining']*o*rate;s['cash']+=amount;old['pnl']+=amount;old['funding']+=amount
        pending=s['pending'].pop(sym,None)
        if not old and pending and int(pending['stamp'])==t:self._open(sym,pending,o,t)
        p=s['pos'].get(sym)
        if p:
            sg=p['sg'];adverse=l if sg==1 else h;favor=h if sg==1 else l
            p['mae']=max(p['mae'],sg*(p['entry']-adverse))
            if sg*(o-p['stop'])<=0:
                self._book(sym,o,1.,'LOCKED_SL' if p['tp1_hit'] else 'GAP_SL',t,True)
            elif sg*(adverse-p['stop'])<=0:
                self._book(sym,p['stop'],1.,'LOCKED_SL' if p['tp1_hit'] else 'SL',t+299,True)
            else:
                p['mfe']=max(p['mfe'],sg*(favor-p['entry']))
                if not p['tp1_hit'] and sg*(favor-p['tp1'])>=0:
                    self._book(sym,p['tp1'],.5,'TP1',t+299)
                    if sg*(adverse-p['stop'])<=0:self._book(sym,p['stop'],1.,'LOCKED_SL',t+299,True)
                if sym in s['pos'] and p['tp1_hit'] and sg*(favor-p['tp2'])>=0:self._book(sym,p['tp2'],1.,'TP2',t+299,True)
        s['marks'][sym]=c
        if candidate is not None:
            s['status'][sym]=candidate
            self.count('SCAN:'+candidate['regime'])
            if candidate.get('status')=='CANDIDATE':
                self.count('CANDIDATE:'+candidate['regime'])
                if sym not in s['pos'] and session(sym,t+300):s['pending'][sym]=candidate
        eq=self.equity();s['peak']=max(s['peak'],eq);s['dd']=max(s['dd'],(s['peak']-eq)/s['peak'])
    def finish(self,t):
        for sym in list(self.s['pos']):self._book(sym,self.s['marks'][sym],1.,'END_MARK',t,True)
        self.s['dd']=max(self.s['dd'],(self.s['peak']-self.s['cash'])/self.s['peak'])
    def metrics(self):
        def group(rows):
            vals=[r['pnl'] for r in rows];w=sum(x for x in vals if x>0);l=-sum(x for x in vals if x<0)
            return dict(n=len(vals),wins=sum(x>0 for x in vals),net=round(sum(vals),5),pf=round(w/l,4) if l else None,
                        avg_r=round(sum(x['r'] for x in rows)/max(1,len(rows)),5),fees=round(sum(x['fees'] for x in rows),5),
                        funding=round(sum(x['funding'] for x in rows),5),mae=round(sum(x['mae_r'] for x in rows)/max(1,len(rows)),3),
                        mfe=round(sum(x['mfe_r'] for x in rows)/max(1,len(rows)),3))
        tr=self.s['trades'];r=group(tr);r.update(dd=self.s['dd']*100,equity=self.equity(),counts=self.s['counts'],
                module={m:group([x for x in tr if x['module']==m]) for m in ('TREND','RANGE','COMPRESSION')},
                symbols={m:group([x for x in tr if x['symbol']==m]) for m in sorted(set(x['symbol'] for x in tr))},
                unverified=self.s['unverified'])
        return r
    def report(self):
        m=self.metrics();s=self.s
        wr=f"{100*m['wins']/m['n']:.0f}%" if m['n'] else 'N/A'
        lines=['📊 ADAPTIVE V9.3 — REGIME SHADOW','PAPER RESEARCH ONLY · V9.2 execution unchanged',f'Profile: {self.profile.name} | EMA9/21/55',
               f'Equity: ${m["equity"]:.2f} | Open: {len(s["pos"])} | Closed: {m["n"]}',
               f'Net closed PnL: ${m["net"]:+.2f} | WR: {wr} | DD: {m["dd"]:.2f}%',
               'BY REGIME']
        for k,v in m['module'].items():lines.append(f'{k}: {v["n"]} closes | ${v["net"]:+.2f} | PF {v["pf"] if v["pf"] is not None else "N/A"}')
        lines+=['MARKET SCAN']
        for sym,d in s['status'].items():lines.append(f'{root(sym)} {d["regime"]} | {d.get("side","-")} | {d["status"]} {d["reason"]}')
        lines+=['Forward estimates, adverse funding; no exchange orders.',f'Unverified gaps: {s["unverified"]}']
        return '\n'.join(lines)

def modeled_funding(symbol,t):
    q,interval=FUNDING_EST.get(root(symbol),(.00015,28800))
    return (q,) if t%interval==0 else None
