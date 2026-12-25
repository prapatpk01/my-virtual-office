"""Sentinel V5.0 chronological research; public closed 15M OHLCV, actual funding.
No keys, router, Telegram or order execution. 15M OHLC is a price proxy, NOT
exact exchange fills or market depth. Older pre-coverage funding is a labeled
conservative debit assumption, never represented as historical actual funding.
"""
from __future__ import annotations
import argparse,bisect,collections,datetime,hashlib,json,math,statistics
from pathlib import Path
from dataclasses import asdict
from zoneinfo import ZoneInfo
from trading.strategies import sentinel_momentum_runner_v5 as v5
from trading.strategies.sentinel_quant_strategy import Bar,FEE,EXEC_RESERVE
if __package__:
    from .sentinel_v5_fetch_bitget import SYMS,STEP,DAY
else:
    from sentinel_v5_fetch_bitget import SYMS,STEP,DAY

START_CAP=1000.;MARGIN=20.;LEVERAGE=20.;RISK=.005
OLDER_PROXY=.0003 # 3bp assumed debit at each observed cadence for either direction (not a bound).
NY=ZoneInfo('America/New_York')

def utc(s):return int(datetime.datetime.fromisoformat(s+'T00:00:00+00:00').timestamp()*1000)

def commodity_entry(ts):
    d=datetime.datetime.fromtimestamp(ts/1000,NY)
    return d.weekday()<4 or (d.weekday()==4 and d.hour<17) or (d.weekday()==6 and d.hour>=13)

def aggregate(bars,tf):
    groups=collections.defaultdict(list)
    for b in bars:groups[b.timestamp//tf*tf].append(b)
    return [Bar(t,v[0].open,max(x.high for x in v),min(x.low for x in v),v[-1].close,sum(x.volume for x in v))
            for t,v in sorted(groups.items()) if len(v)==tf//STEP and all(x.timestamp==t+i*STEP for i,x in enumerate(v))]

def load_data(path,allow_staggered_start=False):
    data={};meta={}
    for sym in SYMS:
        p=Path(path)/f'v5-{sym}-15m.json';rows=json.load(open(p))
        b=[Bar(int(x[0]),*map(float,x[1:6])) for x in rows]
        if not b or any(y.timestamp-x.timestamp!=STEP for x,y in zip(b,b[1:])):raise RuntimeError('Missing/out-of-order 15M '+sym)
        if any(not all(math.isfinite(z) for z in (x.open,x.high,x.low,x.close,x.volume)) or x.high<max(x.open,x.close) or x.low>min(x.open,x.close) or x.low<=0 or x.volume<0 for x in b):raise RuntimeError('Invalid OHLCV '+sym)
        data[sym]=b;meta[sym]=dict(n=len(b),first=b[0].timestamp,last=b[-1].timestamp,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    if (not allow_staggered_start and len({(v['first'],v['last'],v['n']) for v in meta.values()})!=1) or len({v['last'] for v in meta.values()})!=1:raise RuntimeError('Coverage mismatch')
    return data,meta

def read_funding(path,latest):
    funding={};meta={}
    for sym in SYMS:
        p=Path(path)/f'funding-{sym}.json';r={int(t):float(v) for t,v in json.load(open(p)).items()}
        times=sorted(r)
        if len(times)<2:raise RuntimeError('Funding records unavailable '+sym)
        cadence=int(statistics.median(b-a for a,b in zip(times,times[1:])))
        if any(t%STEP for t in times) or any(b-a!=cadence for a,b in zip(times,times[1:])) or latest-times[-1]>cadence:raise RuntimeError('Funding records incomplete '+sym)
        funding[sym]=r;meta[sym]=dict(n=len(times),first=times[0],last=times[-1],cadence=cadence,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return funding,meta

def prep(data):
    result={}
    for sym,b in data.items():
        h=aggregate(b,v5.HOUR);four=aggregate(b,v5.FOUR);h4=[x.timestamp+v5.FOUR for x in four];out={}
        for i in range(v5.LOOKBACK+1,len(h)):
            x=h[i];t=x.timestamp+v5.HOUR;k=bisect.bisect_right(h4,t)
            hh=h[max(0,i-99):i+1];ff=four[max(0,k-100):k]
            d,c=v5.evaluate(hh,ff)
            out[t]=(d,c,v5.trail_levels(hh))
        result[sym]=out;print('prepared',sym,len(out),flush=True)
    return result

def portfolio_blocked(symbol,side,reserved):
    return len(reserved)>=2 or (symbol in ('BTCUSDT','SOLUSDT') and any(s in ('BTCUSDT','SOLUSDT') and v==side for s,v in reserved.items()))

def metrics(trades):
    vals=[t['pnl'] for t in trades];n=len(vals);win=sum(v for v in vals if v>0);loss=-sum(v for v in vals if v<0)
    return dict(n=n,wins=sum(v>0 for v in vals),losses=sum(v<0 for v in vals),net=round(sum(vals),5),
        pf=round(win/loss,4) if loss else None,expectancy=round(sum(vals)/n,5) if n else 0,
        net_r=round(sum(t['r'] for t in trades),5),avg_win=round(win/max(sum(v>0 for v in vals),1),5),
        avg_loss=round(loss/max(sum(v<0 for v in vals),1),5))

def simulate(data,pre,funding,fmeta,start,end,profile,cost_multiplier=1.,only=None,old_proxy=False,entry_fn=None,exit_fn=None):
    positions={};cool={};marks={};cash=START_CAP;peak=START_CAP;dd=0.;day=None;daybase=START_CAP;daycash=START_CAP
    fees_paid=0.;funding_net=0.;proxy_funding=0.;trades=[];counts=collections.Counter();curves=[]
    fee=FEE*cost_multiplier;reserve=EXEC_RESERVE*.5*cost_multiplier
    universe=tuple(s for s in SYMS if only is None or s in only)
    if not old_proxy and any(start<fmeta[s]['first'] for s in universe):raise RuntimeError('Actual funding coverage does not include requested start')
    ev={s:{x.timestamp:x for x in data[s] if start<=x.timestamp<end} for s in universe}
    times=sorted(set().union(*(set(v) for v in ev.values())))
    def equity():
        return cash+sum(p['remaining']*(p['sign']*(marks.get(s,p['entry'])-p['entry'])-marks.get(s,p['entry'])*(fee+reserve)) for s,p in positions.items())
    def margin():
        return sum(p['remaining']*p['entry']/LEVERAGE for p in positions.values())
    def close(s,px,why,fraction,ts):
        nonlocal cash,fees_paid
        p=positions[s];qty=p['remaining']*fraction
        costs=qty*px*(fee+reserve)
        net=p['sign']*(px-p['entry'])*qty-costs
        fees_paid+=costs;cash+=net;p['pnl']+=net;p['remaining']-=qty
        counts['exit:'+why]+=1
        if why in ('SL','GAP_SL'):counts['stop:runner' if p['trimmed'] else 'stop:initial']+=1
        if why=='TP1':
            p['trimmed']=True;p['stop']=p['entry']+p['sign']*v5.LOCK_R*p['risk']
        else:
            assert abs(p['remaining'])<1e-9
            p=positions.pop(s);trades.append(dict(symbol=s,side=p['side'],entry_ts=p['ts'],exit_ts=ts,
                reason=why,pnl=p['pnl'],r=p['pnl']/p['risk_dollars'],trimmed=p['trimmed'],hours=(ts-p['ts'])/v5.HOUR))
            cool[s]=ts+4*v5.HOUR
    for t in times:
        for s in universe:
            if t in ev[s]:marks[s]=ev[s][t].open
        if day!=t//DAY:day=t//DAY;daybase=equity();daycash=cash
        # Charge existing positions at actual funding settlement timestamps. Before
        # coverage, only explicit older_proxy is allowed; debit regardless of side.
        for s,p in positions.items():
            f=funding[s];m=fmeta[s]
            if t in f:
                delta=-p['sign']*p['remaining']*marks[s]*f[t]
                funding_net+=delta;counts['funding_actual']+=1
            elif old_proxy and t<m['first'] and (m['first']-t)%m['cadence']==0:
                delta=-p['remaining']*marks[s]*OLDER_PROXY*cost_multiplier
                proxy_funding+=delta;counts['funding_proxy']+=1
            else:continue
            cash+=delta;p['pnl']+=delta
        # Snapshot capacity and equity before intrabar outcomes.
        reserved={s:p['side'] for s,p in positions.items()}
        open_equity=equity();available_cap=max(0.,cash-margin());daily_open=cash-daycash
        for s in universe:
            bar=ev[s].get(t)
            if bar is None or s not in positions:continue
            p=positions[s];record=pre[s].get(t)
            if record:p['stop']=v5.ratchet(p,record[2],profile)
            for why,px,fraction in (exit_fn or v5.exit_events)(p,bar,profile,t):
                close(s,px,why,fraction,t)
        # Entries only at the exact following H1 boundary/15M open. No chasing on later bars.
        for s in universe:
            record=pre[s].get(t);bar=ev[s].get(t)
            if record is None or bar is None:continue
            d,c,_=record;counts['scan']+=1;counts['reason:'+d['reason']]+=1
            if not c:continue
            counts['candidates']+=1
            if s in ('XAUUSDT','CLUSDT') and not commodity_entry(t):counts['session_block']+=1;continue
            if s in reserved or s in positions:
                counts['portfolio_block']+=1;counts['portfolio:same_symbol']+=1;continue
            if t<cool.get(s,0):
                counts['portfolio_block']+=1;counts['portfolio:cooldown']+=1;continue
            if portfolio_blocked(s,c['side'],reserved):
                counts['portfolio_block']+=1;counts['portfolio:max_positions' if len(reserved)>=2 else 'portfolio:correlated']+=1;continue
            if min(equity(),open_equity)<=.98*daybase or min(cash-daycash,daily_open)<=-.02*daybase:
                counts['daily_block']+=1;continue
            plan,reason=(entry_fn or v5.entry_at_open)(c,bar.open)
            if plan is None:counts['open_block:'+reason]+=1;continue
            e=plan['entry'];risk_per=plan['risk']+(fee+reserve)*(e+plan['sl'])
            qty=min(min(equity(),open_equity)*RISK/risk_per,
                    min(MARGIN,available_cap*.95,max(0.,cash-margin())*.95)*LEVERAGE/e)
            if qty<=0:counts['sizing_block']+=1;continue
            entry_cost=qty*e*(fee+reserve);fees_paid+=entry_cost;cash-=entry_cost
            p=dict(plan,qty=qty,remaining=qty,stop=plan['sl'],trimmed=False,pnl=-entry_cost,risk_dollars=qty*risk_per,ts=t)
            positions[s]=p;reserved[s]=p['side'];available_cap-=qty*e/LEVERAGE+entry_cost;counts['fills']+=1
            # Entered at open; same bar high/low can be visited only after entry.
            for why,px,fraction in (exit_fn or v5.exit_events)(p,bar,profile,t,entry_bar=True):
                close(s,px,why,fraction,t)
        for s in universe:
            if t in ev[s]:marks[s]=ev[s][t].close
        eq=equity();peak=max(peak,eq);dd=max(dd,(peak-eq)/peak)
    # End-of-window mark liquidation includes closing fee and gets its own reason.
    for s in list(positions):close(s,marks[s],'END_MARK',1.,end)
    dd=max(dd,(peak-cash)/peak)
    grouped={s:metrics([x for x in trades if x['symbol']==s]) for s in universe}
    m=metrics(trades)
    m.update(max_dd_pct=round(dd*100,4),fills=counts['fills'],setups=counts['candidates'],
             fees_reserve_paid=round(fees_paid,5),gross_price_pnl=round(cash-START_CAP+fees_paid-funding_net-proxy_funding,5),funding_actual_net=round(funding_net,5),funding_proxy_net=round(proxy_funding,5),
             counts=dict(counts),symbols=grouped,avg_hours=round(sum(x['hours'] for x in trades)/max(1,len(trades)),2),
             max_trade_hours=round(max((x['hours'] for x in trades),default=0),2),
             tp1_count=counts['exit:TP1'],end_mark_count=counts['exit:END_MARK'])
    assert abs(m['net']-(cash-START_CAP))<1e-4,(m['net'],cash)
    return m

def qualifies(a,b,sa,sb):
    return a['n']>=30 and b['n']>=20 and min(a['net'],b['net'],sa['net'],sb['net'])>0 and min(a['pf'] or 0,b['pf'] or 0)>1.10 and max(a['max_dd_pct'],b['max_dd_pct'])<8.

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--funding-dir',required=True);p.add_argument('--report',required=True);args=p.parse_args()
    data,meta=load_data(args.data_dir);latest=min(v['last']+STEP for v in meta.values());first=max(v['first'] for v in meta.values())
    if first>utc('2026-07-01') or latest<utc('2026-12-25'):raise RuntimeError('Required data coverage missing')
    funding,fmeta=read_funding(args.funding_dir,latest);coverage=max(v['first'] for v in fmeta.values())
    windows=dict(train=(utc('2026-10-11'),utc('2026-11-20')),validation=(utc('2026-11-20'),utc('2026-12-15')),
                 observed_recent=(utc('2026-12-15'),latest),fresh_actual=(max(utc('2026-09-27'),coverage),utc('2026-10-11')),
                 fresh_older_proxy=(utc('2026-07-10'),coverage))
    if windows['fresh_actual'][1]-windows['fresh_actual'][0]<12*DAY:raise RuntimeError('Fresh actual funding window insufficient')
    pre=prep(data);report=dict(source='Bitget public 15M OHLCV and funding history',data=meta,funding=fmeta,windows=windows,
          profiles={},funding_proxy_older='3bp debit at observed funding cadence regardless of side, 1.5x in stress; NOT historical funding or an upper bound',
          limitations='15M OHLC fills at hour-close following bar open; conservative adverse-first, fee/reserve, settlement price approximated by 15M opening price; commodity weekly FX session proxy, holidays not known; no historical L2, liquidation/orderbook/latency model; no real orders')
    def run(w,p,c=1.,only=None):
        return simulate(data,pre,funding,fmeta,*windows[w],p,cost_multiplier=c,only=only,old_proxy=w=='fresh_older_proxy')
    ranking=[]
    for profile in v5.PROFILES:
        train,val,st,sv=run('train',profile),run('validation',profile),run('train',profile,1.5),run('validation',profile,1.5)
        ok=qualifies(train,val,st,sv)
        score=min(train['net_r']/max(train['n'],1),val['net_r']/max(val['n'],1))-.015*(train['max_dd_pct']+val['max_dd_pct'])
        ranking.append((ok,score,profile))
        report['profiles'][profile.name]=dict(train=train,validation=val,stress_train=st,stress_validation=sv,qualified=ok)
        print(profile.name,'train',train['n'],train['net'],train['pf'],'validation',val['n'],val['net'],val['pf'],'stress',st['net'],sv['net'],'qualified',ok,flush=True)
    qualified,_,picked=max(ranking,key=lambda x:(x[0],x[1]))
    report['selected']=picked.name;report['selection_qualified']=qualified;report['selected_profile']=asdict(picked)
    print('LOCKED BEFORE HOLDOUT',picked.name,qualified,flush=True)
    for w in ('observed_recent','fresh_actual','fresh_older_proxy'):
        a,b=run(w,picked),run(w,picked,1.5);report[w]=a;report[w+'_stress']=b
        print(w,a['n'],a['net'],a['pf'],a['max_dd_pct'],'stress',b['n'],b['net'],b['pf'],flush=True)
    a,b=report['fresh_actual'],report['fresh_actual_stress'];older=report['fresh_older_proxy'];older_stress=report['fresh_older_proxy_stress']
    report['promotion_qualified']=qualified and a['n']>=15 and a['net']>0 and (a['pf'] or 0)>1.10 and b['net']>0 and older['net']>0 and older_stress['net']>0 and report['observed_recent']['net']>0 and report['observed_recent_stress']['net']>0
    report['status']='PAPER_CANDIDATE_PENDING_FORWARD_TEST' if report['promotion_qualified'] else 'RESEARCH_ONLY_NOT_QUALIFIED'
    # Separate per-symbol diagnostics (portfolio result above remains primary; no
    # selecting winning symbols after seeing independent outcomes).
    report['isolated_symbol_diagnostics']={}
    for sym in SYMS:
        report['isolated_symbol_diagnostics'][sym]={w:run(w,picked,only=(sym,)) for w in windows}
    json.dump(report,open(args.report,'w'),indent=2)
    print('PROMOTION_QUALIFIED',report['promotion_qualified'],flush=True)
if __name__=='__main__':main()
