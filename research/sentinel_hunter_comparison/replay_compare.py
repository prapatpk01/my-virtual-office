"""Portfolio replay: exact V5.2 entries/native runner; frozen Hunter fixed TP.
Offline quote/fees model, no runtime or exchange account access.
"""
import json, pathlib, datetime, collections, math, statistics
from zoneinfo import ZoneInfo
from scan_signals import *
from trading.strategies.sentinel_quant_strategy import Bar as SBar,risk_size,EXEC_RESERVE,FEE
from trading import sentinel_v51_config as cfg
BASE_MODULES=('DONCHIAN_MOMENTUM','EMA_FIB_PULLBACK')
HUNTER='SMC_HUNTER_V12'
ORDER={m:i for i,m in enumerate((*BASE_MODULES,HUNTER))}
RUNNER=next(p for p in v5.PROFILES if p.mode=='chandelier')
EXEC=.0001; FUND=.0001
SYMBOL_ORDER=['BTCUSDT','XAUUSDT','SOLUSDT','CLUSDT'] # configured order
def iso(t):return datetime.datetime.fromtimestamp(t,UTC).isoformat()
def allowed(sym,t,module):
    if sym in ('BTCUSDT','SOLUSDT'):return True
    ny=datetime.datetime.fromtimestamp(t,UTC).astimezone(ZoneInfo('America/New_York'))
    if (ny.month,ny.day)==(12,25):return False
    d=ny.weekday();h=ny.hour
    if module==HUNTER:return (d<4 and h!=17) or (d==4 and h<17) or (d==6 and h>=18)
    return d<4 or (d==4 and h<17) or (d==6 and h>=13)
def pick(candidates):
    if not candidates:return None,'NO_CANDIDATE'
    if len({c['side'] for c in candidates})>1:return None,'OPPOSITE_VETO'
    return min(candidates,key=lambda c:ORDER[c['module']]),'PASS'
def quote_plan(c,op):
    sg=c['sign'];limit=op+sg*min(.0003*op,.10*c['atr'])
    if c['module']==HUNTER:
        p=c['hunter'];reason,ref=price_plan(p,HRISK,entry=p['entry'],cost_price=.0014*p['entry'])
        if ref is None:return None,reason
        if abs(op-ref['entry'])>.25*ref['risk'] or abs(limit-ref['entry'])>.25*ref['risk']:return None,'H_ENTRY_GAP'
        why,a=price_plan(p,HRISK,entry=limit,cost_price=.0014*limit)
        if not a:return None,why
        return dict(a,module=HUNTER,side=c['side'],sign=sg,tp1=a['tp'],tp2=a['tp']),'PASS'
    f=v5.entry_at_open if c['module']==BASE_MODULES[0] else fib.entry_at_open
    if not f(c,op)[0]:return None,'QUOTE_'+f(c,op)[1]
    return f(c,limit)
def exit_cost(p,price,t,qty):
    # Include entry fee on the exiting fraction, two-sided execution cost,
    # and adverse funding proxy at crossed UTC eight-hour boundaries.
    return qty*((p['entry']+price)*(FEE+EXEC)+p['entry']*max(0,t//28800-p['entry_time']//28800)*FUND)
def replay(data,sigs,trails,start,end,hunter_symbols):
    cash=300.; peak=300.; maxdd=0.;maxopen=0;last_close={};loss_streak=collections.Counter();pause={}
    positions={};trades=[];blocks=collections.Counter();module_counts=collections.Counter()
    daily=collections.defaultdict(float);equity_curve=[];partial_events=0
    def eq(prices,t,exit_est=False):
        out=cash
        for s,p in positions.items():
            px=prices[s];out+=p['sign']*(px-p['entry'])*p['remaining']
            if exit_est:out-=exit_cost(p,px,t,p['remaining'])
        return out
    def close_piece(s,p,price,t,fraction,reason):
        nonlocal cash,partial_events
        qty=p['remaining']*fraction
        gross=p['sign']*(price-p['entry'])*qty
        cost=exit_cost(p,price,t,qty);net=gross-cost
        p['gross']+=gross;p['cost']+=cost;p['net']+=net;p['remaining']-=qty
        cash+=net
        if fraction<1:
            p['trimmed']=True;p['stop']=p['entry']+p['sign']*.15*p['risk']
            partial_events+=1
        if p['remaining']<=1e-12:
            record=dict(symbol=s,module=p['module'],side=p['side'],entry_time=iso(p['entry_time']),exit_time=iso(t),
                        entry=p['entry'],exit=price,initial_stop=p['initial_stop'],risk=p['risk'],qty=p['qty'],
                        gross_usd=p['gross'],cost_usd=p['cost'],net_usd=p['net'],net_r=p['net']/(p['risk']*p['qty']),
                        reason=reason,trimmed=p['trimmed'])
            trades.append(record);last_close[s]=t;daily[t//86400]+=p['net']
            if p['net']<0:
                loss_streak[s]+=1
                if loss_streak[s]>=3:pause[s]=t+3*3600;loss_streak[s]=0
            else:loss_streak[s]=0
            del positions[s]
    idx0=(start-data[SYMS[0]][0].t)//300+1
    idx1=(end-data[SYMS[0]][0].t)//300
    assert data[SYMS[0]][idx0].t-300==start and data[SYMS[0]][idx1].t==end
    level={}
    for s in SYMS:
        prior=[k for k in trails[s] if k<=start]
        level[s]=trails[s].get(max(prior)) if prior else None
    for i in range(idx0,idx1+1):
        b={s:data[s][i] for s in SYMS};t=b[SYMS[0]].t-300;ct=t+300
        op={s:x.o for s,x in b.items()};cl={s:x.c for s,x in b.items()}
        # New closed H1 ratchet known at open, never look at current bar.
        for s in SYMS:
            if t in trails[s]:level[s]=trails[s][t]
        # Gap/time exits at open release slots before new signals.
        for s,p in list(positions.items()):
            if p['module']!=HUNTER:
                p['stop']=v5.ratchet(p,level[s],RUNNER)
            if p['sign']*(op[s]-p['stop'])<=0:
                close_piece(s,p,op[s],t,1,'GAP_SL');continue
            if p['module']!=HUNTER and not p['trimmed'] and t-p['entry_time']>=48*3600 and p['sign']*(op[s]-p['entry'])<.5*p['risk']:
                close_piece(s,p,op[s],t,1,'TIME')
        # Entry decision at closed M5/H1/M15 boundary, nothing from this bar beyond open.
        for s in SYMBOL_ORDER:
            cs=[c for c in sigs[s].get(t,[]) if c['module']!=HUNTER or s in hunter_symbols]
            cs=[c for c in cs if allowed(s,t,c['module'])]
            if not cs:continue
            c,reason=pick(cs)
            if not c:blocks[reason]+=1;continue
            module=c['module']
            if s in positions or len(positions)>=2:blocks['POSITION_LIMIT:'+module]+=1;continue
            if t<last_close.get(s,-10**12)+1800 or t<pause.get(s,0):blocks['COOLDOWN:'+module]+=1;continue
            if s in ('BTCUSDT','SOLUSDT') and any(z in ('BTCUSDT','SOLUSDT') and p['side']==c['side'] for z,p in positions.items()):
                blocks['CORRELATION:'+module]+=1;continue
            equity=eq(op,t,True);base=cash-daily[t//86400]
            if base<=0 or daily[t//86400]<=-.02*base or equity<=.98*base:blocks['DAILY_LOSS:'+module]+=1;continue
            if equity<=.85*peak:blocks['DRAWDOWN:'+module]+=1;continue
            plan,why=quote_plan(c,op[s])
            if not plan:blocks[why+':'+module]+=1;continue
            e,sl=plan['entry'],plan['sl'];margin_used=sum(p['remaining']*p['entry']/20 for p in positions.values())
            available=max(0,min(cash,equity)-margin_used)
            if module==HUNTER:
                loss=abs(e-sl)+FEE*(e+sl)+EXEC_RESERVE*e
                qty=math.floor(min(min(cash,equity)*.0025/loss,min(20,available*.95)*20/e)*1e8)/1e8
            else:qty=risk_size(e,sl,min(cash,equity),available,20,FEE)
            if qty<=0:blocks['NO_SIZE:'+module]+=1;continue
            positions[s]=dict(module=module,side=c['side'],sign=c['sign'],entry=e,stop=sl,initial_stop=sl,
              risk=plan['risk'],tp1=plan['tp1'],tp2=plan['tp2'],trimmed=False,ts=t*1000,entry_time=t,
              qty=qty,remaining=qty,net=0.,gross=0.,cost=0.)
            module_counts[module]+=1;maxopen=max(maxopen,len(positions))
        # Conservative intrabar exits for all positions using completed OHLC
        # after entry decision; no newer trail until next bar.
        for s,p in list(positions.items()):
            x=b[s];sg=p['sign'];adv=x.l if sg==1 else x.h;fav=x.h if sg==1 else x.l
            if p['module']==HUNTER:
                if sg*(adv-p['stop'])<=0:close_piece(s,p,p['stop'],ct,1,'SL')
                elif sg*(fav-p['tp1'])>=0:close_piece(s,p,p['tp1'],ct,1,'TP')
            else:
                events=v5.exit_events(p,SBar(t*1000,x.o,x.h,x.l,x.c,x.v),RUNNER,t*1000,p['entry_time']==t)
                for reason,price,fraction in events:
                    if s in positions:close_piece(s,p,price,ct,fraction,reason)
        # Close-to-close mark-to-market DD; includes accrued estimated
        # exit cost, does not claim worst intrabar equity.
        endeq=eq(cl,ct,True);peak=max(peak,endeq);maxdd=max(maxdd,(peak-endeq)/peak);equity_curve.append((ct,endeq))
    marked=equity_curve[-1][1];r=[x['net_r'] for x in trades];pnl=[x['net_usd'] for x in trades]
    wins=sum(p>0 for p in pnl);losses=sum(p<0 for p in pnl);neg=-sum(p for p in pnl if p<0);pos=sum(p for p in pnl if p>0)
    def subgroup(group):
        n=len(group);z=[p['net_usd'] for p in group];nr=sum(p['net_r'] for p in group);neg=-sum(p for p in z if p<0)
        return dict(n=n,wr=100*sum(p>0 for p in z)/n if n else None,pnl=sum(z),net_r=nr,pf=sum(p for p in z if p>0)/neg if neg else None)
    out=dict(trades=len(trades),entries=sum(module_counts.values()),wins=wins,losses=losses,wr=100*wins/len(trades) if trades else None,
        realized_usd=sum(pnl),net_r=sum(r),pf=pos/neg if neg else None,end_cash=cash,end_marked_equity=marked,dd_pct=100*maxdd,
        open_count=len(positions),max_positions=maxopen,stress_realized_usd=sum(x['gross_usd']-1.5*x['cost_usd'] for x in trades),
        by_module={m:subgroup([p for p in trades if p['module']==m]) for m in (*BASE_MODULES,HUNTER)},
        by_symbol={s:subgroup([p for p in trades if p['symbol']==s]) for s in SYMS},blocks=dict(blocks),entry_by_module=dict(module_counts),
        open=[dict(symbol=s,module=p['module'],side=p['side'],entry=p['entry'],mark=cl[s],remaining=p['remaining']) for s,p in positions.items()],
        trade_detail=trades)
    assert math.isclose(cash-300,sum(pnl)+sum(p['net'] for p in positions.values()),abs_tol=1e-7)
    return out
if __name__=='__main__':
    data={s:source(s) for s in SYMS};files={s:json.load(open(f'signals_{s}.json')) for s in SYMS}
    sigs={s:{int(k):v for k,v in f['signals'].items()} for s,f in files.items()}
    trails={s:{int(k):v for k,v in f['trail'].items()} for s,f in files.items()}
    res={}
    for days,start in [(60,START60),(30,START30)]:
        res[str(days)]={}
        for name,hs in [('V5.2',set()),('V5.3_ALL',set(SYMS)),('V5.3_CRYPTO',{'BTCUSDT','SOLUSDT'})]:
            x=replay(data,sigs,trails,start,END,hs);res[str(days)][name]=x
            print(days,name,json.dumps({k:v for k,v in x.items() if k!='trade_detail'}),flush=True)
    pathlib.Path('comparison_results.json').write_text(json.dumps(res,separators=(',',':')))
