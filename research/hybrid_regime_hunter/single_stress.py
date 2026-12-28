from single_tp import *
from pathlib import Path
out={}
mapped={'BTCUSDT':.20,'SOLUSDT':.25,'XAUUSDT':.35,'CLUSDT':.35}
configs={'unified025':{s:.25 for s in SYMBOLS},'unified035':{s:.35 for s in SYMBOLS},'mixed_exploratory':mapped}
combined={}
for sym in SYMBOLS:
 base,_=load(Path('data')/(sym+'.json'));ctx=context(base,sym,'flex');sig,_=signals(base,sym,15,'score',ctx,'flex',math.inf,min_room=1.35)
 for label,caps in configs.items():
  for mult in (1.0,1.5,2.0):
   for period,start,end in [('60D',START,END),('REC30',MID,END)]:
    ts,_=simulate_single(base,sym,sig,start,end,1.5,caps[sym],fee=FEE*mult,slip=SLIP*mult)
    combined.setdefault((label,mult,period),[]).extend(ts)
for (label,mult,p),rows in combined.items():
 out[f'{label}/{mult}/{p}']=metrics(sorted(rows,key=lambda x:x['exit_time']),1200)
 print(label,mult,p,out[f'{label}/{mult}/{p}'],flush=True)
Path('single_stress_results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
