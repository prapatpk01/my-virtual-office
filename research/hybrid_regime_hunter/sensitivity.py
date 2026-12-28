from research import *
import json
out={}
for s in SYMBOLS:
 b,_=load('data/'+s+'.json')
 ctx=context(b,s,'flex')
 for cap in (.20,.25):
  sig,c=signals(b,s,15,'score',ctx,'flex',cap)
  for label,a,z in [('60D',START,END),('VAL30',MID,END)]:
   rows=simulate(b,s,sig,a,z,costcap=cap)
   out[f'{cap}/{label}/{s}']=dict(metrics(rows),diagnostics=c,trades=rows)
   print(cap,label,s,metrics(rows),flush=True)
for cap in (.20,.25):
 for label in ('60D','VAL30'):
  rows=sorted([x for s in SYMBOLS for x in out[f'{cap}/{label}/{s}']['trades']],key=lambda x:x['exit_time'])
  out[f'{cap}/{label}/ALL']=metrics(rows,1200)
  print(cap,label,'ALL',metrics(rows,1200),flush=True)
Path('sensitivity_results.json').write_text(json.dumps(out,indent=2,allow_nan=False))
