"""Deterministic chronological calibration, validation and locked independent test.
Public Bitget closed candles and reported funding. Never places orders.
"""
from __future__ import annotations
import argparse,bisect,datetime,hashlib,json,os,pickle
from pathlib import Path
from dataclasses import asdict
import numpy as np
from trading.strategies import sentinel_adaptive_v41 as swing
from trading.strategies import sentinel_adaptive_v4 as v4
from trading.strategies.sentinel_quant_strategy import TF,true_ranges
from trading.strategies import sentinel_structure_strategy as v3
from sentinel_v4_backtest import aggregate,load_data,simulate,DAY,STEP,HOUR,SYMS

def utc(s):return int(datetime.datetime.fromisoformat(s+'T00:00:00+00:00').timestamp()*1000)

def prepare(data,baseline=False):
    pre={}
    for sym,(b,m,h) in data.items():
        four=aggregate(b,swing.FOUR)
        hclose=[x.timestamp+HOUR for x in h];fourclose=[x.timestamp+swing.FOUR for x in four];ctx={};fd={};bd={};atr={}
        # Only completed 1H and 4H candles.
        for i in range(79,len(h)):
            z=h[i];ts=z.timestamp+HOUR;j=bisect.bisect_right(fourclose,ts)
            ctx[ts]=swing.context(h[max(0,i-119):i+1],four[max(0,j-100):j])
        for i in range(99,len(m)):
            z=m[i];ts=z.timestamp+TF;k=bisect.bisect_right(hclose,ts)
            mm=m[max(0,i-299):i+1];hh=h[max(0,k-100):k]
            f=ctx.get(hclose[k-1],{'reason':'INSUFFICIENT_DATA'}) if k else {'reason':'INSUFFICIENT_DATA'}
            fd[ts]=swing.entry_features(mm[-40:],f)
            atr[ts]=(float(np.mean(true_ranges(mm)[-14:])),z.close)
            if baseline:bd[ts]=v3.evaluate(mm,hh,sym)
        pre[sym]=(fd,bd,atr)
        print('Prepared',sym,len(fd),len(ctx),flush=True)
    return pre

def read_funding(path,oldest,latest):
    rows={};meta={}
    for sym in SYMS:
        p=Path(path)/f'funding-{sym}.json'
        if not p.exists():raise RuntimeError(f'Missing funding {sym}')
        r={int(t):float(v) for t,v in json.load(open(p)).items()};times=sorted(r)
        if not times:raise RuntimeError(f'Empty funding {sym}')
        # Check full coverage and gaps against actual observed cadence, no fabricated rate.
        expected=int(np.median(np.diff(times)))
        if min(times)>oldest or latest-max(times)>expected or any(b-a>expected*1.5 for a,b in zip(times,times[1:]) if a>=oldest and b<=latest):
            raise RuntimeError(f'Funding coverage gap {sym}: {min(times)}, {max(times)}, interval {expected}')
        if any(t%STEP for t in times):raise RuntimeError(f'Settlement not aligned to 5m bars {sym}')
        rows[sym]=r;meta[sym]=dict(n=len(times),first=times[0],last=times[-1],median_interval=expected,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return rows,meta

def grade(train,val):
    qualified=train['n']>=15 and val['n']>=8 and train['net']>0 and val['net']>0 and (train['pf'] or 0)>1.1 and (val['pf'] or 0)>1.1
    score=min(train['net_r']/max(1,train['n']),val['net_r']/max(1,val['n']))-.015*(train['max_dd_pct']+val['max_dd_pct'])
    return qualified,score

def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--funding-dir',required=True);p.add_argument('--report',required=True);p.add_argument('--cache');p.add_argument('--baseline',action='store_true');args=p.parse_args()
    data=load_data(args.data_dir)
    first=max(b[0].timestamp for b,m,h in data.values());latest=min(b[-1].timestamp+STEP for b,m,h in data.values())
    windows={'train':(utc('2026-11-06'),utc('2026-12-01')),'validation':(utc('2026-12-01'),utc('2026-12-15')),'observed_recent':(utc('2026-12-15'),latest),'fresh_independent':(utc('2026-10-11'),utc('2026-11-06'))}
    if first>utc('2026-10-02') or latest<utc('2026-12-25'):raise RuntimeError('Missing required candle coverage')
    meta={}
    for sym,(b,m,h) in data.items():
        fp=Path(args.data_dir)/f'v4-{sym}-5m.json'
        meta[sym]=dict(n=len(b),first=b[0].timestamp,last=b[-1].timestamp,sha256=hashlib.sha256(fp.read_bytes()).hexdigest(),gaps=sum(y.timestamp-x.timestamp!=STEP for x,y in zip(b,b[1:])))
    if any(m['gaps'] for m in meta.values()):raise RuntimeError('Missing 5m candles: verify sessions or fetch exact gaps before full-window study')
    funding,fmeta=read_funding(args.funding_dir,first,latest)
    if args.cache and os.path.exists(args.cache):
        cached=pickle.load(open(args.cache,'rb'))
        if cached['meta']!=meta or cached['baseline']!=args.baseline:raise RuntimeError('Cache source mismatch')
        pre=cached['pre']
    else:
        pre=prepare(data,args.baseline)
        if args.cache:pickle.dump(dict(meta=meta,baseline=args.baseline,pre=pre),open(args.cache,'wb'))
    report=dict(status='RESEARCH_ONLY',source='Bitget public 5m OHLCV + historical funding settlements',data=meta,funding=fmeta,windows=windows,profiles={},limitations='5m limit touch proxy, conservative adverse-first ordering, fees+reserve, funding uses settlement bar open not mark; crypto 24/7; commodities weekly FX approximation, no holiday calendar; no historical L2 or exact order latency.')
    def sim(window,profile,stress=1):
        return simulate(data,pre,*windows[window],profile,fee_multiplier=stress,decision_fn=swing.decide,funding=funding,market_sessions=True,swing=True)
    candidates=[]
    # No independent results accessed until profile is locked.
    for profile in swing.PROFILES:
        train=sim('train',profile);val=sim('validation',profile);ok,score=grade(train,val)
        stress_train=sim('train',profile,1.5);stress_val=sim('validation',profile,1.5)
        ok=ok and min(stress_train['net'],stress_val['net'])>0
        report['profiles'][profile.name]=dict(train=train,validation=val,stress_train=stress_train,stress_validation=stress_val,qualified=ok)
        candidates.append((ok,score,profile))
        print(profile.name,'train',train['n'],train['net'],train['pf'],'val',val['n'],val['net'],val['pf'],'stress',stress_train['net'],stress_val['net'],'qualified',ok,flush=True)
    qualified,_,picked=max(candidates,key=lambda z:(z[0],z[1]))
    report['selected']=picked.name;report['selected_profile']=asdict(picked);report['calibration_qualified']=qualified
    print('LOCKED',picked.name,qualified,flush=True)
    for w in ('observed_recent','fresh_independent'):
        report[w]=sim(w,picked);report[w+'_stress']=sim(w,picked,1.5)
        a,b=report[w],report[w+'_stress'];print(w,a['n'],a['net'],a['pf'],a['max_dd_pct'],'stress',b['n'],b['net'],b['pf'],flush=True)
    independent=report['fresh_independent'];stress=report['fresh_independent_stress']
    report['promotion_qualified']=qualified and independent['n']>=15 and independent['net']>0 and (independent['pf'] or 0)>1.1 and stress['net']>0 and report['observed_recent']['net']>0 and report['observed_recent_stress']['net']>0
    if args.baseline:
        report['baseline_v32']={w:simulate(data,pre,*bounds,None,funding=funding,market_sessions=True) for w,bounds in windows.items()}
    json.dump(report,open(args.report,'w'),indent=2)
    print('PROMOTION_QUALIFIED',report['promotion_qualified'],flush=True)
if __name__=='__main__':main()
