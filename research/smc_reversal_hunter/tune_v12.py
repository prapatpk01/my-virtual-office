"""Predeclared training grid, then frozen single-profile validation."""
import json, pathlib, sys, collections, concurrent.futures, dataclasses, itertools, hashlib
from run_backtest import source, aggregate, entry_session, ts, metrics, SYMS, START60, START30, END, FEE, EXEC, FUND
from smc_reversal_v12 import SetupConfig, RiskConfig, scan, price_plan
SETUPS=[
 SetupConfig("STRICT_MICRO","support",.50,.786,.80,True,6,12,3),
 SetupConfig("BALANCED_MICRO","support",.382,.786,.50,True,9,16,3),
 SetupConfig("BALANCED_RETEST","support",.382,.786,.50,False,9,16,3),
 SetupConfig("FLEX_MICRO","no_dual_opposition",.382,.786,.35,True,12,20,3),
 SetupConfig("FLEX_RETEST","no_dual_opposition",.382,.786,.35,False,12,20,3),
]
RISKS=[
 ("NARROW",1.8,4.,.20),
 ("BALANCED",3.,5.,.25),
 ("WIDE",4.5,5.5,.25),
 ("COST30",3.,5.,.30),
 ("WIDE30",4.5,5.5,.30),
]
# Second training-only experiment, predeclared after observing initial train
# gate counts. Remove stale minor FVG hard obstruction, retain structural room.
ROOM_RISKS=[
 ("STRUCT_BAL",3.,5.,.25,"structural"),
 ("STRUCT_WIDE",4.5,5.5,.25,"structural"),
 ("MACRO_BAL",3.,5.,.25,"macro"),
 ("MACRO_WIDE",4.5,5.5,.25,"macro"),
 ("MACRO_WIDE30",4.5,5.5,.30,"macro"),
]
CONFIGS=[(s,RiskConfig(n,f,m,c,rr,q)) for s in SETUPS for n,f,m,c in RISKS for rr in (1.20,1.35,1.50) for q in (0,)]
CONFIGS += [(s,RiskConfig(n,f,m,c,rr,0,room_mode=room)) for s in SETUPS if s.name in ("BALANCED_RETEST","FLEX_MICRO","FLEX_RETEST") for n,f,m,c,room in ROOM_RISKS for rr in (1.20,1.35,1.50)]
def key(s,r):return f"{s.name}|{r.name}|{r.rr:g}|Q{r.min_quality}"
def unpack(s,r):return dataclasses.asdict(s),dataclasses.asdict(r)
def sim(m,plans,sym,c,start,end):
    mp={b.t:i for i,b in enumerate(m)}
    end_i=mp.get(end)
    if end_i is None:raise ValueError("window cutoff missing")
    used=set();occupied=-1;trades=[];blocked=collections.Counter()
    for p in plans:
        if not start<=p["asof"]<end:continue
        i=mp[p["asof"]]
        if i<=occupied:blocked['POSITION_ACTIVE']+=1;continue
        if p["setup_id"] in used:continue
        used.add(p["setup_id"])
        if not entry_session(sym,p['asof']):blocked['SESSION']+=1;continue
        reason,ref=price_plan(p,c,entry=p["entry"],cost_price=p["entry"]*2*(FEE+EXEC))
        if ref is None:blocked[reason]+=1;continue
        if i+1>end_i or m[i+1].t-m[i].t!=300 or not entry_session(sym,m[i+1].t-300):
            blocked['NEXT_OPEN']+=1;continue
        sg=1 if p['side']=='LONG' else -1
        entry=m[i+1].o
        if abs(entry-ref['entry'])>.25*ref['risk']:blocked['GAP']+=1;continue
        reason,fill=price_plan(p,c,entry=entry,cost_price=entry*2*(FEE+EXEC))
        if fill is None:blocked['FILL_'+reason]+=1;continue
        sl,tp,risk=fill['sl'],fill['tp'],fill['risk']
        for j in range(i+1,end_i+1):
            b=m[j]
            stop=b.l<=sl if sg==1 else b.h>=sl
            target=b.h>=tp if sg==1 else b.l<=tp
            if stop:ex=min(b.o,sl) if sg==1 else max(b.o,sl);why='SL';break
            if target:ex=tp;why='TP';break
            if j==end_i:ex=b.c;why='WINDOW_END';break
        gross=sg*(ex-entry)/risk
        open_t=m[i+1].t-300;close_t=m[j].t
        fund_times=max(0,close_t//28800-open_t//28800)
        cost=((entry+ex)*(FEE+EXEC)+entry*fund_times*FUND)/risk
        trades.append(dict(symbol=sym,side=p['side'],signal=ts(m[i].t),entry_time=ts(open_t),exit_time=ts(close_t),
                           entry=entry,sl=sl,tp=tp,exit=ex,gross_r=gross,cost_r=cost,net_r=gross-cost,reason=why,
                           quality=p['quality']['score'],zone=p['zone'],trigger=p['trigger']))
        occupied=j
    return dict(trades=trades,blocked=dict(blocked),structural=len([p for p in plans if start<=p["asof"]<end]))
def scan_one(args):
    sym,setups,start,end=args
    m=source(sym);tf=[aggregate(m,d) for d in (900,3600,14400)]
    allplans={}
    for s in setups:
        plans=scan(m,*tf,start=start,asof=end,config=s)
        allplans[s.name]=plans
        print(sym,s.name,len(plans),flush=True)
    return sym,allplans
def score(trades):
    a=metrics(trades)
    a['stress_r']=round(sum(t['gross_r']-1.5*t['cost_r'] for t in trades),3)
    a['tp_count']=sum(t['reason']=='TP' for t in trades)
    a['sl_count']=sum(t['reason']=='SL' for t in trades)
    a['boundary_count']=sum(t['reason']=='WINDOW_END' for t in trades)
    return a
def scans(setups,start,end):
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        out=dict(pool.map(scan_one,[(sym,setups,start,end) for sym in SYMS]))
    return out
def collect(plans,s,r,start,end,data):
    by={sym:sim(data[sym],plans[sym][s.name],sym,r,start,end) for sym in SYMS}
    alltrades=[x for sym in SYMS for x in by[sym]['trades']]
    return {'setup':dataclasses.asdict(s),'risk':dataclasses.asdict(r),'metrics':score(alltrades),
            'symbols':{sym:score(by[sym]['trades']) for sym in SYMS},
            'detail':by}
def train():
    plans=scans(SETUPS,START60,START30)
    data={sym:source(sym) for sym in SYMS}
    table=[]
    for s,r in CONFIGS:
        result=collect(plans,s,r,START60,START30,data)
        m=result['metrics'];sym_count=sum(v['n']>0 for v in result['symbols'].values())
        table.append(dict(key=key(s,r),setup=result['setup'],risk=result['risk'],metrics=m,symbols=result['symbols'],symbol_count=sym_count))
    # Eligibility before viewing last 30d: >=12 closes, >=2 active markets,
    # positive after 1.5x modeled cost, PF>=1.15, realized DD<=3%.
    def eligible(x):
        m=x['metrics'];return m['n']>=12 and x['symbol_count']>=2 and m['net_r']>0 and m['stress_r']>0 and (m['pf'] or 0)>=1.15 and m['dd_pct']<=3
    def rank(x):
        m=x['metrics']
        # favor stress return with trade count penalty for small samples
        return (m['stress_r']-2/(max(m['n'],1)**.5),m['net_r'],m['n'])
    eligible_table=[x for x in table if eligible(x)]
    # If no profile clears gate, choose exploratory profile only among >=5 trades,
    # don't claim qualified or tune against validation.
    pool=eligible_table or [x for x in table if x['metrics']['n']>=5] or table
    chosen=max(pool,key=rank)
    chosen['qualified_train']=bool(eligible_table)
    chosen['eligible_count']=len(eligible_table)
    pathlib.Path('v12_train_grid.json').write_text(json.dumps(table,indent=2))
    pathlib.Path('v12_frozen.json').write_text(json.dumps(chosen,indent=2))
    print('TRAIN TOP',json.dumps(sorted(pool,key=rank,reverse=True)[:5],indent=2),flush=True)
    print('FROZEN',json.dumps(chosen,indent=2),flush=True)
def validate():
    path=pathlib.Path('v12_frozen.json')
    chosen=json.loads(path.read_text());s=SetupConfig(**chosen['setup']);r=RiskConfig(**chosen['risk'])
    data={sym:source(sym) for sym in SYMS}
    # Run only the frozen profile on validation and whole-window replay.
    val_plans=scans([s],START30,END)
    out=collect(val_plans,s,r,START30,END,data)
    full_plans=scans([s],START60,END)
    full=collect(full_plans,s,r,START60,END,data)
    train_plans=scans([s],START60,START30)
    tr=collect(train_plans,s,r,START60,START30,data)
    result={'frozen_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'frozen':chosen,
            'train':tr,'validation':out,'full60':full}
    pathlib.Path('v12_final_results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:{'metrics':v['metrics'],'symbols':v['symbols'],'blocked':{sym:x['blocked'] for sym,x in v['detail'].items()}} for k,v in [('train',tr),('validation',out),('full60',full)]},indent=2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='train':train()
    elif sys.argv[1]=='validate':validate()
    else:raise ValueError("train or validate")
