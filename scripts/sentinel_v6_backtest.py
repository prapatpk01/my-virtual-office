"""V6 closed M15/H1 pullback research. Frozen direct/staged entry variants.
Actual-funded known windows for exploratory ranking, fresh Jan-Mar prices
with explicit modeled funding (history provider limited). No live router.
"""
from __future__ import annotations
import argparse,bisect,json
from dataclasses import asdict
from trading.strategies import sentinel_momentum_runner_v5 as v5
from trading.strategies import sentinel_adaptive_pullback_v6 as v6
if __package__:
    from .sentinel_v5_backtest import load_data,read_funding,aggregate,simulate,qualifies,utc,SYMS,STEP
else:
    from sentinel_v5_backtest import load_data,read_funding,aggregate,simulate,qualifies,utc,SYMS,STEP
RUNNER=next(p for p in v5.PROFILES if p.name=='chandelier_runner')

def prepare(data):
    raw={}
    for sym,m in data.items():
        h=aggregate(m,v6.HOUR)
        hc=[z.timestamp+v6.HOUR for z in h];context={};trail={}
        for i in range(59,len(h)):
            t=hc[i];hh=h[max(0,i-99):i+1];context[t]=v6.context(hh);trail[t]=v5.trail_levels(hh)
        out={}
        for i in range(34,len(m)):
            t=m[i].timestamp+STEP;k=bisect.bisect_right(hc,t)
            c=context.get(hc[k-1],{'reason':'H1_WARMUP'}) if k else {'reason':'H1_WARMUP'}
            f=v6.features(m[max(0,i-99):i+1],c)
            out[t]=(f,trail.get(t)) # trail only at hour boundary
        raw[sym]=out;print('prepared',sym,len(out),flush=True)
    return raw

def plans(raw,profile):
    out={}
    for s,rows in raw.items():
        out[s]={}
        for ts,(f,trail) in rows.items():
            d,c=v6.decide(f,profile);out[s][ts]=(d,c,trail)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--known-dir',required=True);p.add_argument('--fresh-dir',required=True);p.add_argument('--funding-dir',required=True);p.add_argument('--report',required=True);a=p.parse_args()
    known,km=load_data(a.known_dir);fresh,fm=load_data(a.fresh_dir,allow_staggered_start=True);latest=min(x['last']+STEP for x in km.values());first=max(x['first'] for x in km.values())
    if first>utc('2026-09-01') or latest<utc('2026-12-25'):raise RuntimeError('Known coverage incomplete')
    if max(fm[s]['first'] for s in ('BTCUSDT','SOLUSDT','XAUUSDT'))>utc('2026-01-01') or min(x['last']+STEP for x in fm.values())<utc('2026-04-01'):raise RuntimeError('Fresh price coverage incomplete')
    f,fmeta=read_funding(a.funding_dir,latest)
    windows=dict(train=(utc('2026-10-11'),utc('2026-11-20')),validation=(utc('2026-11-20'),utc('2026-12-15')),observed_recent=(utc('2026-12-15'),latest),observed_actual=(utc('2026-09-27'),utc('2026-10-11')),new_price_holdout=(utc('2026-01-10'),utc('2026-04-01')))
    raw=prepare(known);rank=[];prepares={}
    report=dict(status='RESEARCH_ONLY',production_activation=False,source='Bitget public 15M candles with closed 1H aggregation and actual recent funding',
                known_data=km,new_data=fm,funding=fmeta,windows=windows,profiles={},exit_profile=asdict(RUNNER),
                limitations='Fresh CL begins at first available Bitget candle in March; no CL simulated before coverage/warmup. 15M OHLC next-open proxy, adverse-first fee/reserve/portfolio controls, funding settlement price approximated by open; commodities FX-week schedule proxy no holiday calendar or historical L2/latency. Pre-coverage Jan-Mar funding is 3bp debit per observed recent settlement cadence (stress 4.5bp), not actual or an upper bound; all recent windows were observed previously.')
    def sim(w,pre,c=1.,old=False):
        return simulate(fresh if old else known,pre,f,fmeta,*windows[w],RUNNER,cost_multiplier=c,old_proxy=old,entry_fn=v6.entry_at_open)
    for profile in v6.PROFILES:
        pre=plans(raw,profile);prepares[profile.name]=pre
        train,val,st,sv=sim('train',pre),sim('validation',pre),sim('train',pre,1.5),sim('validation',pre,1.5)
        ok=qualifies(train,val,st,sv)
        score=min(train['net_r']/max(train['n'],1),val['net_r']/max(val['n'],1))-.015*(train['max_dd_pct']+val['max_dd_pct'])
        rank.append((ok,score,profile))
        report['profiles'][profile.name]=dict(train=train,validation=val,stress_train=st,stress_validation=sv,observed_qualification=ok)
        print(profile.name,'train',train['n'],train['net'],train['pf'],'val',val['n'],val['net'],val['pf'],'stress',st['net'],sv['net'],'passes observed',ok,flush=True)
    # Diagnostic no-filter ablation only, not eligible for selection.
    ng=plans(raw,v6.NO_QUALITY)
    report['no_quality_diagnostic']={w:sim(w,ng) for w in ('train','validation')}
    ok,_,picked=max(rank,key=lambda z:(z[0],z[1]));report.update(selected=picked.name,selected_profile=asdict(picked),observed_qualification=ok)
    print('LOCKED BEFORE NEW PRICE HOLDOUT',picked.name,ok,flush=True)
    for w in ('observed_recent','observed_actual'):
        a0,b=sim(w,prepares[picked.name]),sim(w,prepares[picked.name],1.5);report[w]=a0;report[w+'_stress']=b
        print(w,a0['n'],a0['net'],a0['pf'],a0['max_dd_pct'],'stress',b['net'],flush=True)
    # Do not even prepare new price indicators until profile is locked.
    fresh_raw=prepare(fresh);fp=plans(fresh_raw,picked)
    a0,b=sim('new_price_holdout',fp,old=True),sim('new_price_holdout',fp,1.5,old=True)
    report.update(new_price_holdout=a0,new_price_holdout_stress=b)
    print('new_price_holdout',a0['n'],a0['net'],a0['pf'],a0['max_dd_pct'],'stress',b['net'],flush=True)
    report['forward_observation_candidate']=ok and a0['n']>=20 and a0['net']>0 and (a0['pf'] or 0)>1.10 and b['net']>0 and report['observed_recent']['net']>0 and report['observed_actual']['net']>0
    report['promotion_qualified']=False # no unseen actual-funded holdout
    report['decision']='No auto-promotion: known actual-funded windows already observed, fresh earlier price data uses assumed funding. Require forward actual-funded PAPER sample and do not retune on new holdout.'
    json.dump(report,open(a.report,'w'),indent=2)
    print('FORWARD_CANDIDATE',report['forward_observation_candidate'],flush=True)
if __name__=='__main__':main()
