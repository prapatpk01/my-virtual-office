"""Retrospective V6 staged pullback exit comparison, same observed prices.

No fresh evaluation here: Jan-Mar price holdout was already evaluated for
V6 and must now be labeled observed. Exit settings frozen before replay;
all are compared on identical market data and cost/risk constraints.
"""
import argparse,json
from dataclasses import asdict
from trading.strategies import sentinel_v6_exit_variants as exits
from trading.strategies import sentinel_adaptive_pullback_v6 as v6
if __package__:
    from .sentinel_v6_backtest import prepare,plans
    from .sentinel_v5_backtest import load_data,read_funding,simulate,qualifies
else:
    from sentinel_v6_backtest import prepare,plans
    from sentinel_v5_backtest import load_data,read_funding,simulate,qualifies

def main():
    p=argparse.ArgumentParser();p.add_argument('--known-dir',required=True);p.add_argument('--fresh-dir',required=True);p.add_argument('--funding-dir',required=True);p.add_argument('--reference',default='docs/sentinel_v6_backtest_2026-12-25.json');p.add_argument('--report',required=True);a=p.parse_args()
    original=json.load(open(a.reference))
    known,km=load_data(a.known_dir);older,om=load_data(a.fresh_dir,allow_staggered_start=True)
    if km!=original['known_data'] or om!=original['new_data']:raise RuntimeError('Original V6 candle hashes do not match')
    f,fm=read_funding(a.funding_dir,min(x['last']+900000 for x in km.values()))
    if fm!=original['funding']:raise RuntimeError('Original V6 funding hashes do not match')
    windows=original['windows'];profile=v6.PROFILES[1]
    pre=plans(prepare(known),profile);older_pre=plans(prepare(older),profile)
    report=dict(status='RETROSPECTIVE_RESEARCH_ONLY',production_activation=False,entry_profile=profile.name,
                windows=windows,source_hashes_match=True,profiles={},limitations='Same previously observed V6 price windows; Jan-Mar actual historical funding unavailable and modeled debit proxy; no unseen actual-funded holdout. No parameter search beyond predeclared exits.')
    for exit_profile in exits.PROFILES:
        row={}
        def run(w,cost):
            old=w=='new_price_holdout'
            return simulate(older if old else known,older_pre if old else pre,f,fm,*windows[w],exit_profile,
                cost_multiplier=cost,old_proxy=old,entry_fn=lambda c,p:exits.entry_at_open(c,p,exit_profile),
                exit_fn=exits.exit_events)
        for w in windows:
            x,y=run(w,1.),run(w,1.5);row[w]=x;row[w+'_stress']=y
            print(exit_profile.name,w,x['n'],x['net'],x['pf'],'stress',y['net'],flush=True)
        row['observed_qualification']=qualifies(row['train'],row['validation'],row['train_stress'],row['validation_stress'])
        report['profiles'][exit_profile.name]=dict(profile=asdict(exit_profile),**row)
    # Existing runner must reproduce exactly; compare after all frozen trials.
    base=report['profiles']['chandelier_1.5R_runner']
    for w in windows:
        orig=original['profiles'][original['selected']][w] if w in ('train','validation') else original[w]
        if base[w]['n']!=orig['n'] or abs(base[w]['net']-orig['net'])>1e-5:raise RuntimeError('V6 original exit does not reproduce '+w)
    report['promotion_qualified']=False
    report['decision']='Retrospective exit ablation only. No altered stop sizing/leverage or real orders. Any candidate must be locked and tested on new forward data before reconsideration.'
    json.dump(report,open(a.report,'w'),indent=2)
if __name__=='__main__':main()
