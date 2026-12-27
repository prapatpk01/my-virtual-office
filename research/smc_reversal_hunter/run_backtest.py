import json, datetime, bisect, math, pathlib, concurrent.futures, statistics, collections, csv
from zoneinfo import ZoneInfo
import smc_reversal_v11 as mod
from smc_reversal_v11 import Bar, Config
UTC=datetime.timezone.utc
END=int(datetime.datetime(2026,12,27,tzinfo=UTC).timestamp())
START60=END-60*86400; START30=END-30*86400
SYMS=['BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT']
FEE=.0006; EXEC=.0001; FUND=.0001
CONFIG=Config()
def ts(t): return datetime.datetime.fromtimestamp(t,UTC).isoformat()
def aggregate(bars,step):
    groups={}
    for b in bars:
        close=((b.t-1)//step+1)*step
        groups.setdefault(close,[]).append(b)
    # For a window with any source bars, close at the scheduled UTC boundary.
    # No synthetic empty bars; don't use aggregates whose boundary hasn't passed.
    return [Bar(t,bb[0].o,max(b.h for b in bb),min(b.l for b in bb),bb[-1].c,sum(b.v for b in bb))
            for t,bb in sorted(groups.items()) if t<=END]
def candidate_times(bars, trace=None):
    # Exact structural superset: omit context, initial candle pattern,
    # displacement, quality and costs. All are checked in unchanged evaluator.
    # Same sweep, neckline cross, frozen fib, rejection and micro confirmation.
    ph,pl=mod._pivots(bars)
    ht=[x[2] for x in ph]; lt=[x[2] for x in pl]
    times=set()
    for s in range(50,len(bars)-3):
        if bars[s].t<START60-18*300: continue
        a=bisect.bisect_left(ht,s)-1; b=bisect.bisect_left(lt,s)-1
        if min(a,b)<0: continue
        for side in ('LONG','SHORT'):
            lev,opp=(pl[b],ph[a]) if side=='LONG' else (ph[a],pl[b])
            if max(s-lev[0],s-opp[0])>40:continue
            p=lev[1]; neck=opp[1]; sweep=bars[s]
            long=side=='LONG'
            if not (sweep.l<p<sweep.c if long else sweep.h>p>sweep.c):continue
            ext=sweep.l if long else sweep.h
            br=None
            for j in range(s+1,min(len(bars),s+CONFIG.break_bars+1)):
                x=bars[j]
                if x.l<ext if long else x.h>ext:break
                if bars[j-1].c<=neck<x.c if long else bars[j-1].c>=neck>x.c:
                    br=j;break
            if br is None:continue
            imp=bars[br].h if long else bars[br].l
            span=abs(imp-ext)
            if span<=0:continue
            fs=[imp-span*f if long else imp+span*f for f in (CONFIG.fib_min,CONFIG.fib_max)]
            lo,hi=min(fs),max(fs)
            rejection=None
            for j in range(br+1,min(len(bars),br+CONFIG.retest_bars+1)):
                x=bars[j]
                if (x.l<=ext or x.c<lo) if long else (x.h>=ext or x.c>hi):break
                if rejection is None and (x.h>imp if long else x.l<imp):break
                if rejection is None:
                    if x.l<=hi and x.h>=lo and mod._pattern(bars[j-1],x,side):rejection=j
                elif j-rejection>CONFIG.micro_bars:break
                elif x.c>bars[rejection].h if long else x.c<bars[rejection].l:
                    if (x.c<=imp if long else x.c>=imp) and j-s<=CONFIG.break_bars+CONFIG.retest_bars:
                        times.add(j)
                        if trace is not None: trace.append((s,side,br,rejection,j))
                    break
    return sorted(times)
def source(sym):
    arr=json.loads(pathlib.Path('data',sym+'.json').read_text())
    m=[Bar(int(x[0])//1000+300,*[float(y) for y in x[1:6]]) for x in arr]
    assert all(a.t<b.t for a,b in zip(m,m[1:]))
    assert all(b.h>=max(b.o,b.c) and b.l<=min(b.o,b.c) and b.l>0 for b in m)
    return m
def shock(bars,i):
    # Offline proxy only, NOT AEGIS: suspend entries upon >3x prior ATR shock
    # on any of latest three M5 closed ranges. ATR computed from prior data.
    for j in range(max(15,i-2),i+1):
        a=mod._atr(bars[:j])
        b=bars[j];p=bars[j-1]
        if a and max(b.h-b.l,abs(b.h-p.c),abs(b.l-p.c))>3*a:return True
    return False
def entry_session(sym,t):
    if sym in ("BTCUSDT","SOLUSDT"): return True
    ny=datetime.datetime.fromtimestamp(t,UTC).astimezone(ZoneInfo("America/New_York"))
    # Conservative official weekly session; weekday daily break, Christmas.
    if (ny.month,ny.day)==(12,25): return False
    d=ny.weekday();h=ny.hour
    return (d<4 and h!=17) or (d==4 and h<17) or (d==6 and h>=18)
def run(sym):
    m=source(sym); tf=[aggregate(m,step) for step in (900,3600,14400)]
    times=[[b.t for b in x] for x in tf]
    p=sorted(candidate_times(m))
    print(sym,'bars',len(m),'prefilter',len(p),flush=True)
    # Exact Wilder ATR cache and last confirmed pivot lookup for M5 prefixes.
    # The research source stays unmodified. Other TF calls use original funcs.
    orig_atr=mod._atr; orig_piv=mod._pivots
    ph,pl=orig_piv(m); hconfirm=[x[2] for x in ph]; lconfirm=[x[2] for x in pl]
    tr=mod._tr(m); amap={}
    if len(tr)>=14:
        a=sum(tr[:14])/14;amap[m[14].t]=a
        for j,v in enumerate(tr[14:],15):
            a=(a*13+v)/14;amap[m[j].t]=a
    def atr(bars,n=14):
        if n==14 and bars and bars[0] is m[0] and bars[-1].t in amap:
            return amap[bars[-1].t] or None
        return orig_atr(bars,n)
    def piv(bars,k=2):
        if k==2 and bars and bars[0] is m[0]:
            last=len(bars)-1
            hi=bisect.bisect_right(hconfirm,last);lo=bisect.bisect_right(lconfirm,last)
            return ph[max(0,hi-1):hi],pl[max(0,lo-1):lo]
        return orig_piv(bars,k)
    mod._atr=atr;mod._pivots=piv
    plans={};reasons=collections.Counter()
    try:
        for i in p:
            b=m[i]
            if b.t<START60 or b.t>=END:continue
            if not entry_session(sym,b.t):
                reasons["COMMODITY_SESSION"]+=1; continue
            # futures trading hours enforced by actual exchange bars; no fake bars.
            prefix=[x[:bisect.bisect_right(t,b.t)] for x,t in zip(tf,times)]
            r=mod.evaluate(m[:i+1],*prefix,asof=b.t,round_trip_cost_price=b.c*2*(FEE+EXEC),
                      market_shock=shock(m,i),config=CONFIG)
            reasons[r.get('reason',r['status'])]+=1
            if r['status']=='RESEARCH_CANDIDATE':
                # Remember opposing zone intervals available at the signal;
                # validate actual next-open target clearance again.
                r['opposing_zones']=[(z.low,z.high) for z in mod._zones(prefix[1])+mod._zones(prefix[2]) if z.side!=r['side']]
                plans[i]=r
        print(sym,'plans',len(plans),'reason',dict(reasons),flush=True)
    finally:
        mod._atr=orig_atr;mod._pivots=orig_piv
    def simulate(start):
        trades=[]; occupied=-1; used=set(); rejected=collections.Counter(); open_trade=None
        for i,r in plans.items():
            if m[i].t<start or i<=occupied:continue
            if r['setup_id'] in used:continue
            used.add(r['setup_id'])
            if i+1>=len(m) or m[i+1].t!=m[i].t+300 or not entry_session(sym,m[i+1].t-300):
                rejected['missing_next_bar']+=1;continue
            side=1 if r['side']=='LONG' else -1
            entry=m[i+1].o; sl=r['sl']; risk=side*(entry-sl)
            # Decline gap adverse by >0.25 original R; recalc target/cost at fill.
            ref_r=abs(r['reference_entry']-sl)
            if risk<=0 or abs(entry-r['reference_entry'])>.25*ref_r or entry*2*(FEE+EXEC)>.15*risk:
                rejected['gap_or_cost']+=1;continue
            tp=entry+side*CONFIG.reward*risk
            if any((entry<lo<tp or lo<=entry<=hi) if side==1 else (tp<hi<entry or lo<=entry<=hi) for lo,hi in r['opposing_zones']):
                rejected['actual_fill_room']+=1;continue
            j=i+1
            for j in range(i+1,len(m)):
                b=m[j]
                if b.t>END:break
                # If gap through stop, fill at executable open, not stop.
                # Favorable gaps through TP credited only at TP.
                stop=b.l<=sl if side==1 else b.h>=sl
                win=b.h>=tp if side==1 else b.l<=tp
                if stop:
                    exit_px=min(b.o,sl) if side==1 else max(b.o,sl)
                    reason='SL';break
                if win:
                    exit_px=tp;reason='TP';break
            else:
                open_trade={'symbol':sym,'side':r['side'],'entry':entry,'last':m[-1].c}
                break
            if j>=len(m) or m[j].t>END:
                open_trade={'symbol':sym,'side':r['side'],'entry':entry,'last':m[-1].c};break
            gross=side*(exit_px-entry)/risk
            # Fees and adverse execution proxy at both ends; adverse funding
            # 0.01% notional each UTC 8-hour boundary crossed, not actual rates.
            open_t=m[i+1].t-300; close_t=m[j].t
            nfund=max(0,close_t//28800-open_t//28800)
            cost=((entry+exit_px)*(FEE+EXEC)+entry*nfund*FUND)/risk
            net=gross-cost
            trades.append(dict(symbol=sym,side=r['side'],signal=ts(m[i].t),entry_time=ts(open_t),exit_time=ts(close_t),entry=entry,sl=sl,tp=tp,exit=exit_px,gross_r=gross,cost_r=cost,net_r=net,reason=reason))
            occupied=j  # no new trade decision on the same exit bar
        return {'trades':trades,'rejected':dict(rejected),'open':open_trade}
    observed={str(d):sum(START60<=b.t<=END for b in m) for d in [60]}
    return dict(symbol=sym,rows=len(m),first=ts(m[0].t),last=ts(m[-1].t),
                bars60=sum(START60<b.t<=END for b in m),bars30=sum(START30<b.t<=END for b in m),
                gap_count=sum(b.t-a.t>300 for a,b in zip(m,m[1:])),prefilter=len(p),plans=len(plans),
                grades=dict(reasons),windows={'60':simulate(START60),'30':simulate(START30)})
def metrics(trades):
    r=[t['net_r'] for t in sorted(trades,key=lambda t:t['exit_time'])]
    wins=sum(x>0 for x in r);loss=sum(x<0 for x in r)
    pos=sum(x for x in r if x>0);neg=-sum(x for x in r if x<0)
    equity=peak=300.;dd=0;run=worst=0
    for x in r:
        equity*=max(0,1+.0025*x)
        peak=max(peak,equity);dd=max(dd,(peak-equity)/peak)
        run=run+1 if x<0 else 0;worst=max(worst,run)
    return dict(n=len(r),wins=wins,losses=loss,wr=round(100*wins/len(r),2) if r else None,
                gross_r=round(sum(t['gross_r'] for t in trades),3),cost_r=round(sum(t['cost_r'] for t in trades),3),
                net_r=round(sum(r),3),pf=round(pos/neg,3) if neg else None,
                expectancy=round(sum(r)/len(r),3) if r else None,dd_pct=round(100*dd,3),equity=round(equity,2),max_losses=worst)
if __name__=='__main__':
    results=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run,s) for s in SYMS]):
            r=f.result();results.append(r);pathlib.Path('result_'+r['symbol']+'.json').write_text(json.dumps(r,indent=2))
    s={}
    for window in ('60','30'):
        entries={x['symbol']:metrics(x['windows'][window]['trades']) for x in results}
        alltrades=[t for x in results for t in x['windows'][window]['trades']]
        s[window]={'by_symbol':entries,'combined':metrics(alltrades),
                   'open':{x['symbol']:x['windows'][window]['open'] for x in results}}
    pathlib.Path('results.json').write_text(json.dumps({'metadata':[{k:v for k,v in r.items() if k!='windows'} for r in results],'summary':s,'detail':results},indent=2))
    print(json.dumps(s,indent=2))
