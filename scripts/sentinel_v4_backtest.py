"""Walk-forward comparison on public Bitget 5m OHLCV (no private API/orders).
Usage: PYTHONPATH=app python scripts/sentinel_v4_backtest.py --data-dir /tmp --report /tmp/report.json
Files v4-{BTCUSDT,SOLUSDT,XAUUSDT,CLUSDT}-5m.json are Bitget candle arrays.
5m fill proxy with adverse-first ambiguity, fees+reserve, portfolio cap and risk sizing.
Not exchange-exact; no historical order book, funding or minute latency.
"""
from __future__ import annotations
import argparse,collections,json,math,os,pickle,time,datetime,bisect
from pathlib import Path
from trading.strategies import sentinel_adaptive_v4 as v4
from trading.strategies import sentinel_structure_strategy as v3
from trading.strategies.sentinel_quant_strategy import Bar,FEE,EXEC_RESERVE,risk_size,TF,true_ranges
import numpy as np
from zoneinfo import ZoneInfo
NY=ZoneInfo("America/New_York")

def fx_entry_allowed(ts):
    d=datetime.datetime.fromtimestamp(ts/1000,NY);day=d.weekday()
    return day<4 or (day==4 and d.hour<17) or (day==6 and d.hour>=13)

STEP=300000;HOUR=3600000;DAY=86400000
SYMS=('BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT')

def aggregate(b,tf):
    groups=collections.defaultdict(list)
    for x in b:groups[x.timestamp//tf*tf].append(x)
    return [Bar(t,z[0].open,max(x.high for x in z),min(x.low for x in z),z[-1].close,sum(x.volume for x in z)) for t,z in sorted(groups.items()) if len(z)==tf//STEP and all(x.timestamp==t+i*STEP for i,x in enumerate(z))]

def load_data(path):
    data={}
    for sym in SYMS:
        src=json.load(open(Path(path)/f'v4-{sym}-5m.json'));unique={int(x[0]):Bar(int(x[0]),*map(float,x[1:6])) for x in src}
        b=[unique[t] for t in sorted(unique)]
        for x in b:
            assert all(math.isfinite(z) for z in (x.open,x.high,x.low,x.close,x.volume)) and x.high>=max(x.open,x.close) and x.low<=min(x.open,x.close) and x.low>0 and x.volume>=0
        data[sym]=(b,aggregate(b,TF),aggregate(b,HOUR))
    return data

def prep(data,baseline=False):
    result={}
    for sym,(b,m,h) in data.items():
        hc=[x.timestamp+HOUR for x in h];fd={};bd={};atr={}
        for i in range(99,len(m)):
            x=m[i];ts=x.timestamp+TF;k=bisect.bisect_right(hc,ts)
            bb=m[max(0,i-299):i+1];hh=h[max(0,k-100):k]
            fd[ts]=v4.features(bb,hh)
            atr[ts]=(float(np.mean(true_ranges(bb)[-14:])),x.close)
            if baseline:bd[ts]=v3.evaluate(bb,hh,sym)
        result[sym]=(fd,bd,atr);print('Prepared',sym,len(fd),flush=True)
    return result

def smoke_baseline(data,prep_data):
    # Baseline's pending veto is reapplied to the precomputed same-bar plan in simulate().
    return prep_data

def position_bar_events(tr, x, ts):
    """Return ordered exit events without using the opening price after TP1.

    Adverse-first for the pre-existing stop; if TP1 and its new lock can
    both be touched, conservatively assume TP1 then lock at the lock price.
    A gap through an already active stop is filled at the opening price.
    """
    p=tr['p'];sg=1 if p['side']=='long' else -1
    adv=x.low if sg==1 else x.high;fav=x.high if sg==1 else x.low
    stop=tr['stop']
    if sg*(x.open-stop)<=0:return [('GAP_SL',x.open)]
    if not tr['trim'] and ts-tr['ts']>=p.get('time_bars',8)*TF and sg*(x.open-p['entry'])<.5*abs(p['entry']-p['sl']):
        return [('TIME',x.open)]
    if sg*(adv-stop)<=0:return [('SL',stop)]
    if not tr['trim'] and sg*(fav-p['tp1'])>=0:
        lock=p['entry']+sg*.15*abs(p['entry']-p['sl'])
        if sg*(adv-lock)<=0:return [('TP1',p['tp1']),('TP1_THEN_LOCK',lock)]
        if sg*(fav-p['tp'])>=0:return [('TP1',p['tp1']),('TP2',p['tp'])]
        return [('TP1',p['tp1'])]
    if tr['trim'] and sg*(fav-p['tp'])>=0:return [('TP2',p['tp'])]
    return []

def portfolio_slot_blocked(sym, side, reserved):
    """Capacity remains reserved throughout the bar, including same-bar exits."""
    return len(reserved)>=2 or (sym in ('BTCUSDT','SOLUSDT') and any(y in ('BTCUSDT','SOLUSDT') and d==side for y,d in reserved.items()))

def simulate(data,pre,start,end,profile=None,fee_multiplier=1.,only_modules=None, *, decision_fn=None, funding=None, market_sessions=False, swing=False):
    balances=1000.;peak=balances;maxdd=0.;pending={};positions={};cool={};count=collections.Counter();by_module=collections.defaultdict(list);by_sym=collections.defaultdict(list);trades=[];daily=0.;daybase=1000.;day=None;fee=FEE*fee_multiplier;reserve=EXEC_RESERVE*fee_multiplier
    events={sym:{x.timestamp:x for x in b if start<=x.timestamp<end} for sym,(b,m,h) in data.items()}
    times=sorted(set().union(*(set(v) for v in events.values())))
    marks={};used={sym:set() for sym in SYMS};armed={sym:set() for sym in SYMS};funding_net=0.
    def sign(p):return 1 if p['side']=='long' else -1
    def leg(trade,px,frac):
        p=trade['p'];qty=trade['qty']*frac
        return qty*(sign(p)*(px-p['entry'])-fee*(p['entry']+px)-reserve*p['entry'])
    def settle(sym,px,why,ts):
        nonlocal balances,daily
        tr=positions.pop(sym);remaining=1-tr['trim'];net=leg(tr,px,remaining);balances+=net;daily+=net
        total=tr['pnl']+net;r=total/tr['risk_dollars'];trades.append(dict(symbol=sym,module=tr['p']['module'],pnl=total,r=r,entry_ts=tr['ts'],exit_ts=ts,reason=why,side=tr['p']['side']));by_module[tr['p']['module']].append(total);by_sym[sym].append(total);cool[sym]=ts+TF;count['closed']+=1
    def open_equity():
        return balances+sum((sign(tr['p'])*(marks.get(sym,tr['p']['entry'])-tr['p']['entry'])-fee*(tr['p']['entry']+marks.get(sym,tr['p']['entry']))-reserve*tr['p']['entry'])*tr['qty']*(1-tr['trim']) for sym,tr in positions.items())
    for ts in times:
        if day!=ts//DAY:day=ts//DAY;daily=0.;daybase=balances
        # Actual reported settlement times; bar-open price approximates mark price.
        # Only positions carried into settlement are charged; new entries later in bar are not.
        if funding is not None:
            for sym,tr in positions.items():
                row=events[sym].get(ts);rates=funding.get(sym,{})
                if ts in rates:
                    price=row.open if row else marks.get(sym,tr['p']['entry'])
                    cost=-sign(tr['p'])*tr['qty']*(1-tr['trim'])*price*rates[ts]
                    balances+=cost;daily+=cost;tr['pnl']+=cost;funding_net+=cost;count['funding_events']+=1
        # Evaluate on bar open using only completed M15/H1. Close price for trail is prior M15 close.
        if ts%TF==0:
            for sym in SYMS:
                x=events[sym].get(ts);fd,bd,atr=pre[sym]
                if not x:pending.pop(sym,None);continue
                if sym in positions:
                    tr=positions[sym];p=tr['p'];sg=sign(p)
                    if tr['trim'] and ts in atr:
                        a,c=atr[ts];sl=c-sg*2*a
                        if sg*(sl-tr['stop'])>0 and sg*(x.open-sl)>0:tr['stop']=sl
                    continue
                old=pending.get(sym)
                if old and (ts-(old['ts']+TF)>=3*TF or ts-old.get('last_seen',ts)>TF):old=None
                if profile is not None:
                    f=fd.get(ts,{'reason':'STALE_OR_MISSING'});d,p=(decision_fn or v4.decide)(f,profile)
                else:
                    d,p=bd.get(ts,({'reason':'STALE_OR_MISSING','regime':'WARMUP'},None))
                count['scans']+=1;count['reason:'+d['reason']]+=1
                if swing and p and (p.get('setup_key') in used[sym] or (p.get('setup_key') in armed[sym] and (not old or old.get('setup_key')!=p.get('setup_key')))):
                    pending.pop(sym,None);count['duplicate_setup_block']+=1;continue
                if p and (only_modules is None or p['module'] in only_modules):
                    count['setups']+=1;count['setup:'+p['module']]+=1
                    # V3.2 baseline retains veto semantics on opposite unfilled plans.
                    if profile is None and old and p['side']!=old['side']:
                        selected,veto=v3.arbitrate([p,dict(old,veto_watch=True)],d.get('regime','').lower())
                        if selected is None or selected.get('veto_watch'):pending.pop(sym,None);count['veto']+=1;continue
                    if swing and old and old.get('setup_key')==p.get('setup_key'):
                        pending[sym]=dict(old,last_seen=ts)  # do not chase or extend same plan
                    else:
                        pending[sym]=dict(p,last_seen=ts)
                        if swing and p.get('setup_key') is not None:armed[sym].add(p['setup_key'])
                elif old and (not swing or d.get('setup_key')==old.get('setup_key')) and d.get('regime') not in ('SHOCK','WARMUP','WAIT_DATA') and (profile is None or d.get('active_module')==old['module'] and d.get('regime') in (old['side'].upper(),'NEUTRAL')):
                    pending[sym]=dict(old,last_seen=ts)
                else:pending.pop(sym,None)
        # All bar-open marks and capacity are captured before looking at any
        # symbol's future highs/lows. Intrabar exits cannot free slots or margin
        # for an entry in another symbol with unknown event ordering.
        for sym in SYMS:
            if ts in events[sym]:marks[sym]=events[sym][ts].open
        reserved={sym:tr['p']['side'] for sym,tr in positions.items()}
        equity_cap=open_equity()
        available_cap=balances-sum(tr['qty']*tr['p']['entry']*(1-tr['trim'])/20 for tr in positions.values())
        daily_at_open=daily
        for sym in SYMS:
            x=events[sym].get(ts)
            if x is None or sym not in positions:continue
            tr=positions[sym];p=tr['p'];sg=sign(p)
            for why,px in position_bar_events(tr,x,ts):
                if why=='TP1':
                    net=leg(tr,px,.5);balances+=net;daily+=net;tr['pnl']+=net;tr['trim']=.5
                    tr['stop']=p['entry']+sg*.15*abs(p['entry']-p['sl'])
                else:settle(sym,px,why,ts)
        # Limit entry proxy: next 5m candle can touch, with half reserve as minimum side quote offset.
        for sym in SYMS:
            x=events[sym].get(ts);p=pending.get(sym)
            if not x or not p or sym in positions:continue
            if (not market_sessions or sym in ('XAUUSDT','CLUSDT')) and not fx_entry_allowed(ts):pending.pop(sym,None);count["session_block"]+=1;continue
            sg=sign(p);adv=x.low if sg==1 else x.high;fav=x.high if sg==1 else x.low
            if ts>=p['ts']+4*TF or sg*(x.open-p.get('stop',p['sl']))<=0 or sg*(p['tp1']-x.open)<=0:
                pending.pop(sym,None);count['invalidated']+=1;continue
            if sg*(adv-p['entry'])>-.0003*p['entry']:continue
            if ts<cool.get(sym,0) or portfolio_slot_blocked(sym,p['side'],reserved):count['portfolio_block']+=1;continue
            equity=min(equity_cap,open_equity());available=min(available_cap,balances-sum(tr['qty']*tr['p']['entry']*(1-tr['trim'])/20 for tr in positions.values()))
            if daybase<=0 or min(daily_at_open,daily)<=-.02*daybase or equity<=.98*daybase:count['daily_block']+=1;continue
            risk_per=abs(p['entry']-p['sl'])+fee*(p['entry']+p['sl'])+reserve*p['entry']
            qty=min(equity*.005/risk_per,min(20.,available*.95)*20/p['entry'])
            if qty<=0:continue
            positions[sym]=dict(p=p,qty=qty,risk_dollars=risk_per*qty,ts=ts,trim=0.,pnl=0.,stop=p['sl']);pending.pop(sym,None);count['fills']+=1
            reserved[sym]=p['side'];available_cap-=qty*p['entry']/20
            if swing and p.get('setup_key') is not None:used[sym].add(p['setup_key'])
            # No favorable exits on entry bar; adverse stop always possible.
            if sg*(adv-p['sl'])<=0:settle(sym,p['sl'],'ENTRY_BAR_SL',ts)
        for sym in SYMS:
            if ts in events[sym]:marks[sym]=events[sym][ts].close
        eq=open_equity();peak=max(peak,eq);maxdd=max(maxdd,(peak-eq)/peak)
    # Liquidate remaining positions at last available close; include real mark/cost, separate reason.
    for sym in list(positions):settle(sym,marks[sym],'END_MARK',end)
    def metrics(vals):
        win=sum(x for x in vals if x>0);loss=-sum(x for x in vals if x<0)
        return dict(n=len(vals),wins=sum(x>0 for x in vals),net=round(sum(vals),4),pf=round(win/loss,3) if loss else None,expectancy=round(sum(vals)/len(vals),4) if vals else 0.)
    res=metrics([t['pnl'] for t in trades]);res.update(net_r=round(sum(t['r'] for t in trades),3),max_dd_pct=round(maxdd*100,3),fills=count['fills'],setups=count['setups'],counts=dict(count),modules={k:metrics(v) for k,v in by_module.items()},symbols={k:metrics(v) for k,v in by_sym.items()})
    if funding is not None:res['funding_net']=round(funding_net,6)
    return res

def main():
    a=argparse.ArgumentParser();a.add_argument('--data-dir',default='/tmp');a.add_argument('--report',default='/tmp/v4-report.json');a.add_argument('--cache',default='/tmp/v4-features.pkl');a.add_argument('--baseline',action='store_true');a.add_argument('--locked-profile',choices=[p.name for p in v4.PROFILES]);args=a.parse_args();data=load_data(args.data_dir)
    latest=min(b[-1].timestamp+STEP for b,m,h in data.values());earliest=max(b[0].timestamp for b,m,h in data.values());start=(earliest//DAY+3)*DAY;hold=(latest//DAY-9)*DAY;validation=hold-6*DAY
    print('Windows',*[datetime.datetime.fromtimestamp(t/1000,datetime.timezone.utc).isoformat() for t in (start,validation,hold,latest)],flush=True)
    if os.path.exists(args.cache):pre=pickle.load(open(args.cache,'rb'))
    else:pre=prep(data,args.baseline);pickle.dump(pre,open(args.cache,'wb'))
    report={'source':'Bitget public USDT-FUTURES 5m OHLCV','windows':dict(train=[start,validation],validation=[validation,hold],holdout=[hold,latest]),'fees':dict(per_side=FEE,reserve=EXEC_RESERVE),'profiles':{},'limitations':'5m bar touch/half reserve spread proxy; adverse-first, fees/reserve and portfolio guard; not historical L2 or exact 60-second bot execution; no guarantee'}
    if args.locked_profile:
        picked=next(p for p in v4.PROFILES if p.name==args.locked_profile)
        report['selected']=picked.name;report['selected_profile']=v4.asdict(picked)
        report['independent_window']=[start,latest]
        report['independent']=simulate(data,pre,start,latest,picked)
        report['independent_stress_1.5x']=simulate(data,pre,start,latest,picked,fee_multiplier=1.5)
        if args.baseline:report['baseline_independent']=simulate(data,pre,start,latest,None)
        json.dump(report,open(args.report,'w'),indent=2)
        print('LOCKED INDEPENDENT', {k:report['independent'][k] for k in ('n','net','pf','max_dd_pct','net_r','symbols')},flush=True)
        return
    # Select using calibration AND validation only. No holdout results are evaluated before selection.
    candidates=[]
    for p in v4.PROFILES:
        train=simulate(data,pre,start,validation,p);val=simulate(data,pre,validation,hold,p)
        report['profiles'][p.name]={'train':train,'validation':val}
        print(p.name,'train', {k:train[k] for k in ('n','net','pf','max_dd_pct')},'val',{k:val[k] for k in ('n','net','pf','max_dd_pct')},flush=True)
        if train['n']>=8 and val['n']>=4:
            # Both chronological samples matter; penalize drawdown and weak sample.
            score=min(train['net_r']/max(train['n'],1),val['net_r']/max(val['n'],1))-.015*(train['max_dd_pct']+val['max_dd_pct'])
            candidates.append((train['net']>0 and val['net']>0 and (train['pf'] or 0)>1 and (val['pf'] or 0)>1,score,p))
    picked=max(candidates,key=lambda z:(z[0],z[1]))[2] if candidates else v4.DEFAULT
    report['calibration_qualified']=any(c[0] for c in candidates)
    report['selected']=picked.name;report['selected_profile']=v4.asdict(picked)
    print('SELECTED BEFORE HOLDOUT',picked,flush=True)
    report['holdout']=simulate(data,pre,hold,latest,picked)
    report['holdout_stress_1.5x']=simulate(data,pre,hold,latest,picked,fee_multiplier=1.5)
    if args.baseline:
        report['baseline_train']=simulate(data,pre,start,validation,None);report['baseline_validation']=simulate(data,pre,validation,hold,None);report['baseline_holdout']=simulate(data,pre,hold,latest,None)
    json.dump(report,open(args.report,'w'),indent=2)
    print('HOLDOUT', {k:report['holdout'][k] for k in ('n','net','pf','max_dd_pct','net_r','modules','symbols')},flush=True)
    if args.baseline:print('BASELINE', {k:report['baseline_holdout'][k] for k in ('n','net','pf','max_dd_pct','net_r','modules','symbols')},flush=True)
if __name__=='__main__':main()
