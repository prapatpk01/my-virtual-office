"""Reproduce V6 known/fresh public 15M data without fabricating pre-coverage CL.

The first available CL candle in this requested fresh window was verified
from the Bitget history endpoint at 2026-03-16T07:15Z. Other assets have
complete Jan 1 to Apr 1 data. Explicit date bounds reproduce the study.
"""
import argparse,concurrent.futures,datetime,hashlib,json,pathlib
if __package__:
    from .sentinel_v5_fetch_bitget import fetch_slice,SYMS,DAY,STEP
else:
    from sentinel_v5_fetch_bitget import fetch_slice,SYMS,DAY,STEP

def ts(s):return int(datetime.datetime.fromisoformat(s.replace('Z','+00:00')).timestamp()*1000)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    root=pathlib.Path(a.out);root.mkdir(exist_ok=True,parents=True)
    windows={'known':(ts('2026-09-01T00:00:00Z'),ts('2026-12-25T07:00:00Z')),
             'independent':(ts('2026-01-01T00:00:00Z'),ts('2026-04-01T00:00:00Z'))}
    cl_start=ts('2026-03-16T07:15:00Z')
    jobs=[];beginnings={}
    for name,(start,end) in windows.items():
        d=root/name/'slices';d.mkdir(exist_ok=True,parents=True)
        for s in SYMS:
            begin=cl_start if name=='independent' and s=='CLUSDT' else start
            beginnings[(name,s)]=begin
            for t in range(begin,end,14*DAY):jobs.append((name,s,t,min(t+14*DAY,end),d))
    def task(item):
        name,s,t,end,d=item
        return name,fetch_slice(s,t,end,d)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:result=list(pool.map(task,jobs))
    for name,(_,end) in windows.items():
        d=root/name;meta={}
        for s in SYMS:
            rows=[]
            for _,_,p in sorted((r for w,r in result if w==name and r[0]==s),key=lambda r:r[1]):rows.extend(json.load(open(p)))
            times=[int(x[0]) for x in rows];assert times==list(range(beginnings[(name,s)],end,STEP))
            f=d/f'v5-{s}-15m.json';f.write_text(json.dumps(rows))
            meta[s]=dict(n=len(rows),first=times[0],last=times[-1],sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            print(name,s,meta[s],flush=True)
        (d/'data_manifest.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
