"""Sentinel PAPER-only shadow ledger. Cannot access a broker or the main ledger."""
from __future__ import annotations
from pathlib import Path
import json,logging,math,os,tempfile
import pandas as pd
from . import hybrid_regime_v11 as logic

log=logging.getLogger("sentinel_hybrid_regime")
M5=300_000
RISK=1.50
NOTIONAL_CAP=400.
COOLDOWN=30*60_000

def _sym(s):
    return s.split('/')[0].upper()+'USDT'
def _ms(t):
    return int(t.timestamp()*1000)
def _ts(ms):
    return pd.to_datetime(ms,unit='ms',utc=True)

def plan(sym,c,entry):
    side=int(c['side']);dist=side*(entry-c['sl']);ref=side*(c['signal']-c['sl'])
    if side not in (-1,1) or not all(math.isfinite(x) and x>0 for x in (entry,dist,ref,c['atr'])):
        return None,'ENTRY_GEOMETRY'
    if dist>5*c['atr'] or side*(entry-c['signal'])>.25*c['atr']:
        return None,'ENTRY_GEOMETRY'
    cost=(2*logic.FEE+2*logic.SLIP)*entry/dist
    if max(cost,(2*logic.FEE+2*logic.SLIP)*c['signal']/ref)>logic.COST_CAPS[sym]:
        return None,'COST'
    if c['mode']=='RANGE' and min(side*(c['room']-entry)/dist,side*(c['room']-c['signal'])/ref)<logic.TARGET_R:
        return None,'ROOM'
    qty=min(NOTIONAL_CAP/entry,RISK/(dist+(2*logic.FEE+2*logic.SLIP)*entry))
    return dict(side=side,entry=entry,sl=c['sl'],tp=entry+side*logic.TARGET_R*dist,qty=qty,risk_cash=qty*dist,mode=c['mode'],costR=cost),'PASS'

class HybridPaperObserver:
    def __init__(self,path,symbol):
        self.path=Path(path)
        self.sym=_sym(symbol)
        self.state=dict(schema=1,symbol=self.sym,last_m5=None,last_m15=None,last_exit=None,pending=None,position=None,trades=[],gap=False)
        if self.path.exists():
            with self.path.open() as f: saved=json.load(f)
            if saved.get('schema')!=1 or saved.get('symbol')!=self.sym or not set(self.state)<=set(saved):
                raise ValueError('invalid shadow ledger')
            self.state=saved

    def save(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(dir=self.path.parent,prefix='.hybrid-',suffix='.tmp')
        try:
            with os.fdopen(fd,'w') as f:
                json.dump(self.state,f,allow_nan=False); f.flush();os.fsync(f.fileno())
            os.replace(tmp,self.path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)

    def report(self):
        rows=self.state['trades'];net=sum(t['net'] for t in rows);r=sum(t['R'] for t in rows)
        return dict(n=len(rows),wins=sum(t['net']>0 for t in rows),net=round(net,4),R=round(r,4),open=int(bool(self.state['position'])))

    def _close(self,px,t,reason):
        p=self.state['position'];actual=px*(1-p['side']*logic.SLIP)
        net=p['qty']*p['side']*(actual-p['entry'])-logic.FEE*p['qty']*(p['entry']+actual)
        row=dict(p,exit=actual,exit_ts=t,net=net,R=net/p['risk_cash'],reason=reason)
        self.state['trades'].append(row);self.state['trades']=self.state['trades'][-1000:]
        self.state.update(position=None,last_exit=t)
        log.info("[HYBRID REGIME V1.1 | SHADOW PAPER | EXIT] %s %s %s net=%.4f R=%.3f | %s",self.sym,p['mode'],reason,net,row['R'],self.report())

    def update(self,m5,m15,h1,now_ms,*,paper):
        if paper is not True or self.sym not in logic.COST_CAPS:
            return
        d5=logic.closed_frame(m5,5,now_ms)
        if d5.empty or not 0<=now_ms-_ms(d5.index[-1])<M5:return
        latest=_ms(d5.index[-1]);s=self.state
        if s['last_m5']==latest:return
        if s['last_m5'] is None:s['last_m5']=latest
        # Replay only already-observed pending/position across restart; no retroactive new signals.
        fresh=d5[d5.index>_ts(s['last_m5'])]
        if not fresh.empty and (_ms(fresh.index[0])-s['last_m5']!=M5 or not fresh.index.to_series().diff().dropna().eq(pd.Timedelta(minutes=5)).all()):
            s['pending']=None
            if s['position']:
                s['gap']=True
                log.warning("[HYBRID REGIME V1.1 | SHADOW PAPER] %s DATA_GAP: outcome unknown; frozen until review",self.sym)
            s['last_m5']=latest;self.save();return
        if s['gap']:return
        for stamp,row in fresh.iterrows():
            t=_ms(stamp);o=t-M5;pending=s['pending']
            if pending and o>=pending['ts']:
                s['pending']=None
                if o==pending['ts'] and not s['position'] and logic.allowed_session(self.sym,_ts(o)):
                    c=pending['candidate'];entry=row.open*(1+c['side']*logic.SLIP)
                    p,why=plan(self.sym,c,entry)
                    if p:
                        p['entry_ts']=o;s['position']=p
                        log.info("[HYBRID REGIME V1.1 | SHADOW PAPER | ENTRY] %s %s side=%s e=%.5f sl=%.5f tp=%.5f cost=%.3fR | MODEL ONLY",self.sym,p['mode'],p['side'],p['entry'],p['sl'],p['tp'],p['costR'])
                    else:log.info("[HYBRID REGIME V1.1 | SHADOW PAPER] %s %s",self.sym,why)
            p=s['position']
            if p:
                long=p['side']==1
                stop=row.low<=p['sl'] if long else row.high>=p['sl']
                hit=row.high>=p['tp'] if long else row.low<=p['tp']
                if stop:self._close(min(row.open,p['sl']) if long else max(row.open,p['sl']),t,'SL')
                elif hit:self._close(p['tp'],t,'TP_SINGLE')
                elif t-p['entry_ts']>=24*3_600_000:self._close(row.close,t,'TIME_EXIT')
            s['last_m5']=t
        s['last_m5']=latest
        if latest%900_000==0 and latest!=s['last_m15']:
            s['last_m15']=latest
            # no delayed entries from historical bars after outage or restart
            d15=logic.closed_frame(m15,15,latest);dh=logic.closed_frame(h1,60,latest)
            diag,c=logic.evaluate(d15,dh,self.sym,_ts(latest))
            if c and not s['position'] and not s['pending'] and (s['last_exit'] is None or latest-s['last_exit']>=COOLDOWN):
                s['pending']=dict(ts=latest,candidate=c)
            elif c:diag['reason']='SHADOW_POSITION_OR_COOLDOWN'
            log.info("[HYBRID REGIME V1.1 | SHADOW PAPER | SCAN] %s %s | %s | %s",self.sym,_ts(latest).isoformat(),diag,self.report())
        self.save()
