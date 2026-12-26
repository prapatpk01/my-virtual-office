import os,sys,concurrent.futures,json
from pathlib import Path
os.environ['FAST_MEMO']='1'
os.environ['FAST_GATES']='1'
import replay as n
CFG={'V8.4 cost15':{'cost':.15}}
Base=n.NativeBook
class Tuned(Base):
 def callback(self,sym,kind,payload):
  cfg=CFG[self.name]
  if kind.startswith('OPEN'):
   price=float(self.ref);sl=float(payload['sl']);risk=abs(price-sl)
   # enforce modeled round-trip friction relative to original gross stop-distance.
   if 'cost' in cfg and (risk<=0 or 2*(self.fee+self.slip)*price/risk>cfg['cost']):
    self.counts['BLOCK:NET_COST_R']+=1;raise n.Reject()
  return super().callback(sym,kind,payload)
n.NativeBook=Tuned
W={'recent30':(n.utc('2026-11-25')+9*3600,n.utc('2026-12-25')+9*3600),'prior30':(n.utc('2026-10-26')+9*3600,n.utc('2026-11-25')+9*3600)}
v=[(x,'0c96fd4','5') for x in CFG]
if __name__=='__main__':
 with concurrent.futures.ProcessPoolExecutor(2) as e:
  results=list(e.map(n.run_group,[(v,{k:window},1.) for k,window in W.items()]))
 out={k:{} for k in CFG}
 for result in results:
  for k,r in result.items():out[k].update(r)
 (n.RESULT/"selected.json").write_text(json.dumps(out,indent=2))
