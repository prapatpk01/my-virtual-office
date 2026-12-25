"""Chronological portfolio replay of Adaptive V9.2 predeclared profiles.
Same closed M5/15M/1H indicator code as production, adverse-first OHLC,
next-open order fill, actual funding, cost stress. No trading APIs.
"""
from __future__ import annotations
import bisect,collections,concurrent.futures,datetime,hashlib,json,math,pickle,statistics,sys,time
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo
from trading import indicator_engine as ind,aegis
from trading.adaptive_v92 import PROFILES,entry_plan,runner_lock,early_decision
STEP=300000;DAY=86400000;HOUR=3600000;SYMS=('BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT');ROOT=Path('/tmp/adaptive-v92-market')
def utc(d):return int(datetime.datetime.fromisoformat(d+'T00:00:00+00:00').timestamp()*1000)
WINDOWS={'train':(utc('2026-10-11'),utc('2026-11-20')),'validation':(utc('2026-11-20'),utc('2026-12-10')),
         'holdout':(utc('2026-12-10'),int(datetime.datetime.fromisoformat('2026-12-25T09:00:00+00:00').timestamp()*1000)),
         'earlier_check':(utc('2026-09-27'),utc('2026-10-11'))}

def aggregate(rows,tf):
 groups=collections.defaultdict(list)
 for r in rows:groups[r[0]//tf*tf].append(r)
 return [[t,z[0][1],max(x[2] for x in z),min(x[3] for x in z),z[-1][4],sum(x[5] for x in z)] for t,z in sorted(groups.items()) if len(z)==tf//STEP and all(x[0]==t+j*STEP for j,x in enumerate(z))]
def get_data(sym):
 p=ROOT/f'{sym}-5m.json';raw=json.load(open(p));b=[[int(r[0]),*map(float,r[1:6])] for r in raw]
 assert all(y[0]-x[0]==STEP for x,y in zip(b,b[1:]))
 assert all(min(x[1:5])>0 and x[2]>=max(x[1],x[4]) and x[3]<=min(x[1],x[4]) and x[5]>=0 and all(math.isfinite(z) for z in x) for x in b)
 return b,dict(n=len(b),first=b[0][0],last=b[-1][0],sha256=hashlib.sha256(p.read_bytes()).hexdigest())
def prep(sym):
 data,meta=get_data(sym);h=aggregate(data,HOUR);m=aggregate(data,3*STEP);ht=[r[0]+HOUR for r in h];mt=[r[0]+3*STEP for r in m]
 # Cache expensive identical H1/M15 calculations by last closed bar;
 # returned dictionaries are not mutated by compute().
 for nm in ('_trend_1h','_structure_15m','_context_15m'):
  orig=getattr(ind,nm);cache={}
  def memo(orig=orig,cache=cache):
   def f(rows,*args):
    key=rows[-1][0] if rows else None
    if key not in cache:
     cache.clear();cache[key]=orig(rows,*args)
    return dict(cache[key])
   return f
  setattr(ind,nm,memo())
 out={}
 keys=('long_signal','short_signal','sl','tss_bias','structure','structure_bias','amd_phase','amd_cycle_id','atr5','close','quality_long','quality_short','zone_long','zone_short','sweep_long','sweep_short','mss_long','mss_short','micro_long','micro_short','runner_exit_long','runner_exit_short','runner_trail_long','runner_trail_short','runner_momentum_long','runner_momentum_short','v92_m15_ts','v92_micro_long','v92_micro_short','v92_event_long','v92_event_short')
 for j in range(179,len(data)):
  r=data[j];t=r[0]+STEP
  if t<min(x[0] for x in WINDOWS.values()):continue
  ih=bisect.bisect_right(ht,t);im=bisect.bisect_right(mt,t)
  b=data[j-178:j+1];ii=ind.compute(b,m[max(0,im-139):im],h[max(0,ih-89):ih])
  if ii:
   out[t]=(dict((k,ii[k]) for k in keys if k in ii),aegis.inspect_m5(b,t/1000+1))
  if j%5000==0:print('PREP',sym,j,len(data),flush=True)
 pickle.dump((meta,out),open(ROOT/f'{sym}-features.pkl','wb'),protocol=4)
 print('PREP_DONE',sym,len(out),flush=True)
def funding():
 fund={};meta={}
 for s in SYMS:
  f=ROOT/f'fund-{s}.json';d={int(k):float(v) for k,v in json.load(open(f)).items()};ts=sorted(d);cad=statistics.median(y-x for x,y in zip(ts,ts[1:]))
  assert min(ts)<=min(x[0] for x in WINDOWS.values()) and max(ts)+cad>=WINDOWS['holdout'][1]
  assert all(t%STEP==0 for t in ts) and all(y-x==cad for x,y in zip(ts,ts[1:])),s
  fund[s]=d;meta[s]=dict(n=len(ts),first=min(ts),last=max(ts),cadence=cad,sha256=hashlib.sha256(f.read_bytes()).hexdigest())
 return fund,meta
NY=ZoneInfo('America/New_York')
def session(s,t):
 if s not in ('XAUUSDT','CLUSDT'):return True
 d=datetime.datetime.fromtimestamp(t/1000,NY)
 return d.weekday()<4 or (d.weekday()==4 and d.hour<17) or (d.weekday()==6 and d.hour>=17)
def stats(trades,dd):
 vals=[v['pnl'] for v in trades];w=sum(x for x in vals if x>0);l=-sum(x for x in vals if x<0)
 return dict(n=len(vals),wins=sum(x>0 for x in vals),losses=sum(x<0 for x in vals),net=round(sum(vals),5),pf=round(w/l,4) if l else None,dd=round(dd*100,4),avg_r=round(sum(x['r'] for x in trades)/max(1,len(vals)),5))
def simulate(data,pre,fund,start,end,profile,cost=1.):
 old=profile.name=='v91_baseline';fee=.0006*cost;slip=.0001*cost
 pos={};mark={};cash=1000.;peak=1000.;dd=0.;day=None;daycash=0.;daily=0.;counts=collections.Counter();trades=[];cool={};cycle={};recent=collections.defaultdict(list);paid=0.;fund_net=0.
 ev={s:{b[0]:b for b in data[s] if start<=b[0]<end} for s in SYMS}
 def equity():return cash+sum(p['remaining']*(p['sg']*(mark.get(s,p['entry'])-p['fill'])-mark.get(s,p['entry'])*fee) for s,p in pos.items())
 def margin():return sum(p['remaining']*p['entry']/20 for p in pos.values())
 def book(s,px,frac,reason,t,full=False):
  nonlocal cash,paid,daily
  p=pos[s];qty=p['remaining']*frac;fill=px*(1-p['sg']*slip);c=fill*qty*fee
  pnl=p['sg']*(fill-p['fill'])*qty-c;cash+=pnl;paid+=c;p['pnl']+=pnl;p['remaining']-=qty
  counts['exit:'+reason]+=1
  if not full:
   p['tp1_hit']=True
   if old:
    p['stop']=p['entry']+p['sg']*.10*p['risk'] # polling normally takes TP1 before indicator update
   else:p['stop']=runner_lock(p['entry'],p['sl'],p['side'],fee,slip) if profile.cost_lock else p['entry']+p['sg']*.10*p['risk']
   return
  assert abs(p['remaining'])<1e-8;pos.pop(s)
  tr=dict(symbol=s,side=p['side'],entry_ts=p['ts'],exit_ts=t,pnl=p['pnl'],reason=reason,r=p['pnl']/p['risk_dollars'],tp1=p['tp1_hit'],zone=p['zone'],hours=(t-p['ts'])/HOUR);trades.append(tr);daily+=p['pnl']
  recent[s]=(recent[s]+[p['pnl']>0])[-3:]
  if old:
   if reason in ('SL','LOCKED_SL','GAP_SL'):cool[s]=t+STEP;cycle[s]=p['cycle']
   if reason=='AEGIS':cool[s]=max(cool.get(s,0),t+15*60_000)
  else:
   cool[s]=t+profile.cooldown_min*60_000;cycle[s]=p['cycle']
  if len(recent[s])==3 and not any(recent[s]):cool[s]=max(cool.get(s,0),t+45*60_000)
 for t in range(start,end,STEP):
  if day!=t//DAY:day=t//DAY;daycash=cash;daily=0.
  for s in SYMS:
   if t in ev[s]:mark[s]=ev[s][t][1]
  for s,p in list(pos.items()):
   if t in fund[s]:
    x=-p['sg']*p['remaining']*mark[s]*fund[s][t];p['pnl']+=x;cash+=x;fund_net+=x
  # At boundary: hard stop/TP first; closed-M5 shock/runner/early exit second.
  for s in list(pos):
   b=ev[s].get(t)
   if not b:continue
   p=pos[s];sg=p['sg'];op=b[1]
   p['mfe']=max(p['mfe'],sg*(op-p['entry']))
   if sg*(op-p['stop'])<=0:book(s,op,1.,'LOCKED_SL' if p['tp1_hit'] else 'GAP_SL',t,True);continue
   if not p['tp1_hit'] and sg*(op-p['tp1'])>=0:book(s,op,.5,'TP1',t)
   if p['tp1_hit'] and sg*(op-p['tp2'])>=0:book(s,op,1.,'TP2',t,True);continue
   record=pre[s].get(t)
   if not record:continue
   i,shock=record
   if profile.aegis_exit:
    pp=SimpleNamespace(direction=p['side'],opened_at=p['ts']/1000,entry=p['entry'],initial_sl=p['sl'],sl=p['stop'],tp1=p['tp1'],tp2=p['tp2'],tp1_hit=p['tp1_hit'])
    if aegis.should_exit(shock,pp,op):book(s,op,1.,'AEGIS',t,True);continue
   if p['tp1_hit']:
    suffix='long' if sg==1 else 'short';trail=float(i.get('runner_trail_'+suffix) or 0)
    if trail>0 and sg*(trail-p['stop'])>0 and sg*(op-trail)>0:p['stop']=trail
    if i.get('runner_exit_'+suffix):book(s,op,1.,'M15_CHOCH',t,True);continue
    if i.get('amd_phase')=='DISTRIBUTION_'+('SHORT' if sg==1 else 'LONG'):book(s,op,1.,'OPPOSITE_DISTRIBUTION',t,True);continue
   else:
    why,p['m15'],p['opposing']=early_decision(profile,p['side'],p['entry'],p['sl'],p['ts']/1000,p['mfe'],t/1000,i,op,p['m15'],p['opposing'])
    if why:book(s,op,1.,why,t,True);continue
  # New entry at next M5 open using prior closed features, no intrabar future.
  for s in SYMS:
   b=ev[s].get(t);rec=pre[s].get(t)
   if not b or not rec or s in pos:continue
   i,shock=rec
   if not i.get('long_signal') and not i.get('short_signal'):continue
   counts['candidates']+=1
   if not session(s,t) or shock.block:counts['block:session_or_shock']+=1;continue
   if t<cool.get(s,0):counts['block:cooldown']+=1;continue
   if len(pos)>=2:counts['block:max_positions']+=1;continue
   side='LONG' if i.get('long_signal') else 'SHORT';sg=1 if side=='LONG' else -1
   if profile.correlated and s in ('BTCUSDT','SOLUSDT') and any(x in ('BTCUSDT','SOLUSDT') and p['side']==side for x,p in pos.items()):counts['block:correlated']+=1;continue
   e=equity();base=cash-daily
   if not old and (e<=.98*base or daily<=-.02*base or e<=.85*peak):counts['block:risk']+=1;continue
   c=i.get('amd_cycle_id') if old else i.get('v92_event_long' if sg==1 else 'v92_event_short')
   if c and c==cycle.get(s):counts['block:rearm']+=1;continue
   r=recent[s];required=80. if len(r)==3 and sum(r)<=1 else 65.
   p,why=entry_plan(i,b[1],profile,required,risk_budget=5 if old else min(5.,max(0.,min(cash,e))*.005),margin=min(20.,max(0.,(min(cash,e)-margin())*.95)),leverage=20,fee=fee,slip=slip)
   if not p:counts['block:'+why]+=1;continue
   fill=p['entry']*(1+sg*slip);qty=p['size'];entry_fee=fill*qty*fee;cash-=entry_fee;paid+=entry_fee
   pos[s]=dict(p,sg=sg,side=side,fill=fill,remaining=qty,stop=p['sl'],risk=abs(p['entry']-p['sl']),risk_dollars=p['net_risk_usdt'] if not old else p['risk_usdt'],pnl=-entry_fee,ts=t,tp1_hit=False,mfe=0.,m15=None,opposing=0,cycle=c)
   counts['fills']+=1
  # Adverse-first OHLC. If TP1 and new lock touch in same sub-bar, pessimistic.
  for s,p in list(pos.items()):
   b=ev[s].get(t)
   if not b:continue
   sg=p['sg'];adv=b[3] if sg==1 else b[2];fav=b[2] if sg==1 else b[3];fin=t+STEP-1
   if sg*(adv-p['stop'])<=0:book(s,p['stop'],1.,'LOCKED_SL' if p['tp1_hit'] else 'SL',fin,True);continue
   p['mfe']=max(p['mfe'],sg*(fav-p['entry']))
   if not p['tp1_hit'] and sg*(fav-p['tp1'])>=0:
    book(s,p['tp1'],.5,'TP1',fin)
    if sg*(adv-p['stop'])<=0:book(s,p['stop'],1.,'LOCKED_SL',fin,True);continue
   if p['tp1_hit'] and sg*(fav-p['tp2'])>=0:book(s,p['tp2'],1.,'TP2',fin,True)
  for s in SYMS:
   if t in ev[s]:mark[s]=ev[s][t][4]
  e=equity();peak=max(peak,e);dd=max(dd,(peak-e)/peak)
 for s in list(pos):book(s,mark[s],1.,'END_MARK',end,True)
 dd=max(dd,(peak-cash)/peak);result=stats(trades,dd);result.update(fees=round(paid,5),funding=round(fund_net,5),counts=dict(counts),symbol={s:stats([t for t in trades if t['symbol']==s],0) for s in SYMS},trades=trades,avg_hours=round(sum(t['hours'] for t in trades)/max(1,len(trades)),2))
 assert abs(result['net']-(cash-1000))<1e-4
 return result
def main():
 meta={};data={};pre={}
 for s in SYMS:
  data[s],meta[s]=get_data(s)
  old,pre[s]=pickle.load(open(ROOT/f'{s}-features.pkl','rb'));assert old==meta[s]
 f,fm=funding();report=dict(data=meta,funding=fm,windows=WINDOWS,results={},method='same closed indicator engine, next M5 open, adverse first, actual funding, no historical news/holiday quotes, two positions, 1k equity, 20 margin x20, base fee/slip 0.06%/0.01% per side')
 # First score each candidate on train and validation only.
 for p in PROFILES:
  res={}
  for w in ('train','validation'):
   res[w]=simulate(data,pre,f,*WINDOWS[w],p,1.)
   res[w+'_stress']=simulate(data,pre,f,*WINDOWS[w],p,1.5)
  report['results'][p.name]=res
  a,b,sa,sb=[res[k] for k in ('train','validation','train_stress','validation_stress')]
  print('FIT',p.name,a['n'],a['net'],a['pf'],b['n'],b['net'],b['pf'],'stress',sa['net'],sb['net'],flush=True)
 def qualifies(r):
  a,b,sa,sb=[r[k] for k in ('train','validation','train_stress','validation_stress')]
  return a['n']>=30 and b['n']>=12 and min(a['net'],b['net'],sa['net'],sb['net'])>0 and min(a['pf'] or 0,b['pf'] or 0)>1.10 and max(a['dd'],b['dd'])<10
 def grade(p):
  r=report['results'][p.name];a,b,sa,sb=[r[k] for k in ('train','validation','train_stress','validation_stress')]
  n=a['n']+b['n']
  if a['n']<15 or b['n']<6:return (-1e9,False)
  # Penalize fragile stress, drawdowns and very small samples; never use holdout for selection.
  score=min(a['net']/40,b['net']/20)+.25*min(sa['net']/40,sb['net']/20)-.015*(a['dd']+b['dd'])
  return (score,qualifies(r))
 candidates=[p for p in PROFILES if p.name!='v91_baseline']
 picked=max(candidates,key=lambda p:(grade(p)[1],grade(p)[0]))
 report['selected']=picked.name;report['fit_qualified']=qualifies(report['results'][picked.name]);print('LOCKED',picked.name,report['fit_qualified'],flush=True)
 for p in (PROFILES[0],picked):
  for w in ('holdout','earlier_check'):
   r=simulate(data,pre,f,*WINDOWS[w],p,1.);s=simulate(data,pre,f,*WINDOWS[w],p,1.5);report['results'][p.name][w]=r;report['results'][p.name][w+'_stress']=s
   print('HOLDOUT',p.name,w,r['n'],r['net'],r['pf'],r['dd'],'stress',s['net'],flush=True)
 r=report['results'][picked.name];report['qualified']=report['fit_qualified'] and all(r[w]['n']>=10 and r[w]['net']>0 and (r[w]['pf'] or 0)>1.1 and r[w+'_stress']['net']>0 for w in ('holdout','earlier_check'))
 json.dump(report,open('/tmp/adaptive-v92-report.json','w'),indent=2)
 print('QUALIFIED',report['qualified'],flush=True)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='prepare':
  with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(prep,SYMS))
 else:main()
