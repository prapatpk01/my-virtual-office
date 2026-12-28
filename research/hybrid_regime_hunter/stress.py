from research import *
import json
result={}
for s in SYMBOLS:
 base,_=load('data/'+s+'.json')
 ctx=context(base,s,'flex');sig,_=signals(base,s,15,'score',ctx,'flex',.20)
 for scale in (1.0,1.5,2.0):
  for name,a,b in [('60D',START,END),('VAL30',MID,END)]:
   key=f'{scale}/{name}/{s}'
   result[key]=simulate(base,s,sig,a,b,fee=FEE*scale,slip=SLIP*scale)
for scale in (1.0,1.5,2.0):
 for name in ('60D','VAL30'):
  rows=sorted([x for s in SYMBOLS for x in result[f'{scale}/{name}/{s}']],key=lambda x:x['exit_time'])
  print(scale,name,metrics(rows,1200),flush=True)
Path('stress_results.json').write_text(json.dumps({'metrics':{f'{scale}/{name}':metrics(sorted([x for s in SYMBOLS for x in result[f'{scale}/{name}/{s}']],key=lambda x:x['exit_time']),1200) for scale in (1.0,1.5,2.0) for name in ('60D','VAL30')},'trades':result},indent=2,allow_nan=False))
