"""Hybrid Regime Hunter V1.2 single-TP experiments. Offline only.
No cost gate does not remove fees, slippage, SL, size cap, or risk budget.
"""
from research import *
from collections import Counter

CAPS={'0.20':.20,'0.25':.25,'0.35':.35,'OFF':float('inf')}
TPS=(1.35,1.50)
def simulate_single(base,sym,sigs,start,end,target_r,costcap=math.inf,fee=FEE,slip=SLIP):
    p=None;last_exit=pd.Timestamp('2000-01-01T00:00Z');trades=[];blocks=Counter()
    sub=base.loc[(base.index>=start)&(base.index<end)]
    def finish(t,px,reason):
        nonlocal p,last_exit
        actual=px*(1-p['side']*slip);qty=p['qty']
        net=qty*p['side']*(actual-p['entry'])-fee*qty*(p['entry']+actual)
        trades.append(dict(symbol=sym,mode=p['mode'],entry_time=p['t'].isoformat(),exit_time=t.isoformat(),entry=p['entry'],exit=actual,sl_initial=p['sl'],tp=p['tp'],qty=qty,risk_cash=p['risk_cash'],net=net,R=net/p['risk_cash'],reason=reason,tp1=reason=='TP_SINGLE',costR=p['costR']))
        p=None;last_exit=t
    for t,r in sub.iterrows():
        if p is None and t in sigs and t-last_exit>=pd.Timedelta(minutes=30) and allowed_session(sym,t):
            s=sigs[t];sg=s['side'];entry=r.open*(1+sg*slip)
            dist=sg*(entry-s['sl']);ref_dist=sg*(s['signal']-s['sl'])
            if dist<=0 or ref_dist<=0 or dist>5*s['atr'] or sg*(entry-s['signal'])>.25*s['atr']:
                blocks['ENTRY_GEOMETRY']+=1;continue
            # Both signal and executable quote need to meet configured cost gate.
            cost=(2*fee+2*slip)*entry/dist
            if cost>costcap or (2*fee+2*slip)*s['signal']/ref_dist>costcap:
                blocks['COST']+=1;continue
            if s['mode']=='RANGE':
                if min(sg*(s['room']-entry)/dist,sg*(s['room']-s['signal'])/ref_dist)<target_r:
                    blocks['ROOM']+=1;continue
            qty=min(CAP/entry,RISK/(dist+(2*fee+2*slip)*entry))
            if qty>0:p=dict(side=sg,entry=entry,sl=s['sl'],tp=entry+sg*target_r*dist,qty=qty,risk_cash=dist*qty,t=t,mode=s['mode'],costR=cost)
        if p is None:continue
        sg=p['side'];stop=r.low<=p['sl'] if sg==1 else r.high>=p['sl'];hit=r.high>=p['tp'] if sg==1 else r.low<=p['tp'];tclose=t+pd.Timedelta(minutes=5)
        if stop:
            finish(tclose,min(r.open,p['sl']) if sg==1 else max(r.open,p['sl']),'SL');continue
        if hit:finish(tclose,p['tp'],'TP_SINGLE');continue
        if tclose-p['t']>=pd.Timedelta(hours=24):finish(tclose,r.close,'TIME_EXIT')
    if p and len(sub):finish(end,sub.iloc[-1].close,'WINDOW_END')
    return trades,dict(blocks)

def main():
    result={'config':{'tp':TPS,'caps':list(CAPS),'fees':FEE,'slippage':SLIP,'risk_cash_including_cost':RISK,'notional_cap':CAP,'end':END.isoformat(),'note':'No live execution. All data reused from V1.1 and results exploratory; 30-day last period not untouched holdout. Closed-equity DD on 4 independent $300 sleeves.'},'metrics':{},'trades':{},'signals':{}}
    for sym in SYMBOLS:
        base,sha=load(Path('data')/(sym+'.json'))
        ctx=context(base,sym,'flex')
        sig,diag=signals(base,sym,15,'score',ctx,'flex',math.inf,min_room=1.35)
        result['signals'][sym]={'count':len(sig),'diag':diag}
        for label,cap in CAPS.items():
            for rr in TPS:
                for name,a,b in [('60D',START,END),('CAL30',START,MID),('REC30',MID,END)]:
                    rows,blocks=simulate_single(base,sym,sig,a,b,rr,cap);key=f'{label}/{rr}/{name}/{sym}'
                    result['trades'][key]=rows;result['metrics'][key]=dict(metrics(rows),blocks=blocks,TREND=metrics([x for x in rows if x['mode']=='TREND']),RANGE=metrics([x for x in rows if x['mode']=='RANGE']))
                print(sym,label,rr,metrics(result['trades'][f'{label}/{rr}/60D/{sym}']),flush=True)
    for label in CAPS:
        for rr in TPS:
            for name in ('60D','CAL30','REC30'):
                rows=sorted([x for sym in SYMBOLS for x in result['trades'][f'{label}/{rr}/{name}/{sym}']],key=lambda x:x['exit_time'])
                result['metrics'][f'{label}/{rr}/{name}/ALL']=dict(metrics(rows,1200),TREND=metrics([x for x in rows if x['mode']=='TREND'],1200),RANGE=metrics([x for x in rows if x['mode']=='RANGE'],1200))
                print(label,rr,name,metrics(rows,1200),flush=True)
    Path('single_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
