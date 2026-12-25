"""Deterministic fresh-zone fix after original predeclared selection: IFVG
becomes valid at inversion and OB at displacement. Keep originally locked
profile. Recompute candidate metadata (not price history or signal logic).
"""
import concurrent.futures,json,pickle,bisect
from adaptive_v92_backtest import ROOT,SYMS,get_data,funding,simulate,WINDOWS
from trading import indicator_engine as ind
from trading.adaptive_v92 import active_profile
def one(s):
 b,m=get_data(s);path=ROOT/f'{s}-features.pkl';meta,pre=pickle.load(open(path,'rb'));assert meta==m
 t0=b[0][0];n=0
 for t,(i,shock) in pre.items():
  if not i.get('long_signal') and not i.get('short_signal'):continue
  j=(t-t0)//300000-1;bars=b[max(0,j-178):j+1]
  direction='LONG' if i.get('long_signal') else 'SHORT';suffix=direction.lower()
  old=i['zone_'+suffix];new=ind._entry_zone_5m(bars,direction,ind._ifvg_5m(bars,direction))
  for k in ('valid','type','zone_low','zone_high','index','age'):assert old.get(k)==new.get(k),(s,t,k,old,new)
  i['zone_'+suffix]=new;n+=1
 pickle.dump((meta,pre),open(path,'wb'),protocol=4);print('corrected',s,n,flush=True)
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(one,SYMS))
 f,fm=funding();data={};pre={}
 for s in SYMS:
  data[s],_=get_data(s);_,pre[s]=pickle.load(open(ROOT/f'{s}-features.pkl','rb'))
 r=json.load(open('/tmp/adaptive-v92-first-report.json'));p=active_profile();assert p.name==r['selected']
 r['initial_locked_results']=r['results'][p.name].copy()
 for w,(a,b) in WINDOWS.items():
  normal=simulate(data,pre,f,a,b,p);stress=simulate(data,pre,f,a,b,p,1.5)
  r['results'][p.name][w]=normal;r['results'][p.name][w+'_stress']=stress
  print('CORRECTED LOCKED',p.name,w,normal['n'],normal['net'],normal['pf'],normal['dd'],'stress',stress['net'],flush=True)
 r['correction']='IFVG freshness starts at inversion, OB at displacement. Fixed original locked profile, no retuning. Results after fix are diagnostic reuse of the holdout; not a fresh test.'
 r['qualified']=False
 json.dump(r,open('/tmp/adaptive-v92-report.json','w'),indent=2)
