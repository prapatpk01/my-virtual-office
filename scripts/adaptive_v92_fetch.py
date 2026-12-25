"""Public Bitget data, no authentication/order calls, exact contiguous M5."""
import concurrent.futures,datetime,hashlib,json,pathlib,threading,time,urllib.parse,urllib.request
SYMS=('BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT');STEP=300000;DAY=86400000
lock=threading.Lock();next_request=0.
def request(endpoint,params):
 global next_request
 for attempt in range(4):
  try:
   with lock:
    now=time.monotonic()
    if next_request>now:time.sleep(next_request-now)
    next_request=time.monotonic()+.1
   url='https://api.bitget.com/api/v2/mix/market/'+endpoint+'?'+urllib.parse.urlencode(params)
   with urllib.request.urlopen(url,timeout=30) as r:d=json.load(r)
   if d.get('code')!='00000':raise ValueError(d.get('msg'))
   return d.get('data') or []
  except Exception:
   if attempt==3:raise
   time.sleep(1+attempt)
def ts(s):return int(datetime.datetime.fromisoformat(s).timestamp()*1000)
def fetch(root,start,end):
 root.mkdir(exist_ok=True,parents=True)
 def job(args):
  s,a,z=args;cur=z;rows={}
  while cur>a:
   pg=request('history-candles',dict(symbol=s,granularity='5m',productType='USDT-FUTURES',limit=200,endTime=cur))
   if not pg:break
   low=min(int(x[0]) for x in pg);assert low<cur
   rows.update({int(x[0]):x for x in pg if a<=int(x[0])<z});cur=low
  for t in sorted(set(range(a,z,STEP))-set(rows)):
   pg=request('history-candles',dict(symbol=s,granularity='5m',productType='USDT-FUTURES',limit=3,endTime=t+STEP))
   rows.update({int(x[0]):x for x in pg if a<=int(x[0])<z})
  assert sorted(rows)==list(range(a,z,STEP)),(s,a,len(rows))
  p=root/f'{s}-{a}.json';p.write_text(json.dumps([rows[t] for t in sorted(rows)]));print(s,a,len(rows),flush=True);return s,a,p
 with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:items=list(pool.map(job,[(s,t,min(t+7*DAY,end)) for s in SYMS for t in range(start,end,7*DAY)]))
 for s in SYMS:
  rows=[]
  for _,_,p in sorted((x for x in items if x[0]==s),key=lambda y:y[1]):rows.extend(json.load(open(p)))
  assert [int(x[0]) for x in rows]==list(range(start,end,STEP))
  p=root/f'{s}-5m.json';p.write_text(json.dumps(rows));print('COMPLETE',s,len(rows),hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
def funding(root):
 root.mkdir(exist_ok=True,parents=True)
 def job(s):
  rows={}
  for page in range(1,41):
   pg=request('history-fund-rate',dict(symbol=s,productType='USDT-FUTURES',pageSize=100,pageNo=page));before=len(rows)
   rows.update({int(v['fundingTime']):float(v['fundingRate']) for v in pg})
   if len(rows)==before or len(pg)<100:break
  p=root/f'fund-{s}.json';p.write_text(json.dumps(rows,sort_keys=True));print('FUND',s,len(rows),min(rows),max(rows),flush=True)
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(job,SYMS))
if __name__=='__main__':
 import sys
 root=pathlib.Path(sys.argv[1])
 funding(root)
 fetch(root,ts('2026-09-20T00:00:00+00:00'),ts('2026-12-25T09:00:00+00:00'))
