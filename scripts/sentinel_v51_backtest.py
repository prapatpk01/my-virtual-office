"""V5.1 gate ablation: freeze RVOL, ADX, OR modes, keep V5 exits and guards.
Previously observed historical actual-funded windows are diagnostics only.
One fresh earlier price holdout with funding debit proxy, not actual funding;
no promotion can be based on this result alone.
"""
from __future__ import annotations
import argparse,bisect,hashlib,json
from pathlib import Path
from dataclasses import asdict
from trading.strategies import sentinel_momentum_runner_v5 as v5
from trading.strategies import sentinel_momentum_runner_v51 as v51
if __package__:
    from .sentinel_v5_backtest import load_data,read_funding,aggregate,simulate,qualifies,utc,SYMS
else:
    from sentinel_v5_backtest import load_data,read_funding,aggregate,simulate,qualifies,utc,SYMS

RUNNER=next(p for p in v5.PROFILES if p.name=='chandelier_runner')

def prepare(data):
    raw={}
    for sym,b in data.items():
        h=aggregate(b,v5.HOUR);four=aggregate(b,v5.FOUR);h4=[z.timestamp+v5.FOUR for z in four];out={}
        for i in range(v5.LOOKBACK+1,len(h)):
            t=h[i].timestamp+v5.HOUR;k=bisect.bisect_right(h4,t)
            hh=h[max(0,i-99):i+1];ff=four[max(0,k-100):k]
            d,c=v5.evaluate(hh,ff);features=v51.features(hh)
            out[t]=(d,c,v5.trail_levels(hh),features)
        raw[sym]=out;print('prepared',sym,len(out),flush=True)
    return raw

def filtered(raw,profile):
    pre={}
    for sym,out in raw.items():
        pre[sym]={}
        for ts,(d,c,trail,features) in out.items():
            dd,cc=v51.gate(d,c,features,profile)
            pre[sym][ts]=(dd,cc,trail)
    return pre

def comparison_hashes(path,reference):
    result={}
    for sym in SYMS:
        fp=Path(path)/f'v5-{sym}-15m.json';rows=json.load(open(fp));m=reference['data'][sym]
        subset=[x for x in rows if m['first']<=int(x[0])<=m['last']]
        result[sym]=dict(n=len(subset),same_sha256=hashlib.sha256(json.dumps(subset).encode()).hexdigest()==m['sha256'])
    if not all(x['same_sha256'] for x in result.values()):raise RuntimeError('Prior V5 comparison data mismatch')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--funding-dir',required=True);p.add_argument('--report',required=True);p.add_argument('--reference',default='docs/sentinel_v5_backtest_2026-12-25.json');args=p.parse_args()
    prior=json.load(open(args.reference));matched=comparison_hashes(args.data_dir,prior)
    data,meta=load_data(args.data_dir);first=max(m['first'] for m in meta.values());latest=min(m['last']+900000 for m in meta.values())
    if first>utc('2026-04-01') or latest<utc('2026-12-25'):raise RuntimeError('Required candle coverage absent')
    f,fmeta=read_funding(args.funding_dir,latest)
    if not all(fmeta[s]['sha256']==prior['funding'][s]['sha256'] for s in SYMS):raise RuntimeError('Prior funding data hash mismatch')
    # V5 actual-funded windows are fixed and already observed. Reuse only for
    # exploratory filter selection; do not relabel them as unseen.
    windows={k:tuple(v) for k,v in prior['windows'].items()}
    windows['new_price_holdout']=(utc('2026-04-10'),utc('2026-07-01'))
    raw=prepare(data)
    def run(w,pre,cost=1.):
        return simulate(data,pre,f,fmeta,*windows[w],RUNNER,cost_multiplier=cost,old_proxy=w in ('fresh_older_proxy','new_price_holdout'))
    base=filtered(raw,v51.BASELINE);prepares={};ranking=[]
    report=dict(status='RESEARCH_ONLY',production_activation=False,source='Bitget public 15M candles and actual recent funding',
                windows=windows,prior_v5_hashes_match=matched,data=meta,funding=fmeta,
                thresholds=dict(rvol_period=v51.RVOL_PERIOD,rvol_min=v51.RVOL_MIN,adx_period=v51.ADX_PERIOD,adx_min=v51.ADX_MIN),
                exit_profile=asdict(RUNNER),profiles={},baseline={},limitations='Same 15M OHLC/cost/portfolio simulation as V5; old pre-funding-coverage windows assume 3bp funding debit each observed settlement cadence, not actual; recent windows were already observed. No fresh actual-funded holdout exists here.')
    for w in ('train','validation','observed_recent','fresh_actual','fresh_older_proxy'):
        report['baseline'][w]=run(w,base)
    # Verify old V5 nominal outcomes on same hash-matched prices/rates before ranking.
    previous=prior['profiles']['chandelier_runner']
    for w,old in [('train',previous['train']),('validation',previous['validation']),('observed_recent',prior['observed_recent']),('fresh_actual',prior['fresh_actual'])]:
        now=report['baseline'][w]
        if old['n']!=now['n'] or abs(old['net']-now['net'])>1e-5:raise RuntimeError('V5 baseline reproduction mismatch '+w)
    for profile in v51.PROFILES:
        pre=filtered(raw,profile);prepares[profile.name]=pre
        train,val,st,sv=run('train',pre),run('validation',pre),run('train',pre,1.5),run('validation',pre,1.5)
        ok=qualifies(train,val,st,sv)
        score=min(train['net_r']/max(1,train['n']),val['net_r']/max(1,val['n']))-.015*(train['max_dd_pct']+val['max_dd_pct'])
        ranking.append((ok,score,profile))
        report['profiles'][profile.name]=dict(train=train,validation=val,stress_train=st,stress_validation=sv,qualification_observed_only=ok)
        print(profile.name,'train',train['n'],train['net'],train['pf'],'val',val['n'],val['net'],val['pf'],'stress',st['net'],sv['net'],'passes observed',ok,flush=True)
    qualifies_observed,_,picked=max(ranking,key=lambda x:(x[0],x[1]))
    report.update(selected=picked.name,selected_profile=asdict(picked),observed_qualification=qualifies_observed)
    print('LOCKED BEFORE NEW PRICE HOLDOUT',picked.name,qualifies_observed,flush=True)
    for w in ('observed_recent','fresh_actual','fresh_older_proxy','new_price_holdout'):
        a,b=run(w,prepares[picked.name]),run(w,prepares[picked.name],1.5)
        report[w]=a;report[w+'_stress']=b
        print(w,a['n'],a['net'],a['pf'],a['max_dd_pct'],'stress',b['net'],flush=True)
    report['baseline']['new_price_holdout']=run('new_price_holdout',base)
    report['baseline']['new_price_holdout_stress']=run('new_price_holdout',base,1.5)
    a,b=report['new_price_holdout'],report['new_price_holdout_stress']
    report['research_candidate_for_forward_observation']=qualifies_observed and a['n']>=20 and a['net']>0 and (a['pf'] or 0)>1.10 and b['net']>0 and report['observed_recent']['net']>0 and report['fresh_actual']['net']>0
    report['promotion_qualified']=False # no unseen actual-funded sample; no runtime change
    report['decision']='Do not promote; all recent actual-funded periods were observed previously, new earlier price holdout uses modeled funding. Require forward actual-funded PAPER observation and sufficient sample before reconsidering; do not tune after holdout.'
    json.dump(report,open(args.report,'w'),indent=2)
    print('BASELINE NEW HOLDOUT',report['baseline']['new_price_holdout']['n'],report['baseline']['new_price_holdout']['net'],flush=True)
    print('FORWARD_CANDIDATE',report['research_candidate_for_forward_observation'],flush=True)
if __name__=='__main__':main()
