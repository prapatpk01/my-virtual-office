import urllib.request, urllib.parse, json, time, datetime, pathlib, concurrent.futures, threading, hashlib
UTC=datetime.timezone.utc
END=int(datetime.datetime(2026,12,27,tzinfo=UTC).timestamp())*1000
START=END-86*86400000
SYMS=['BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT']
root=pathlib.Path('data');root.mkdir(exist_ok=True)
# End times cover 195-candle blocks with 5-candle overlap.
ends=list(range(END,START,-195*300000))
lock=threading.Lock(); next_req=0.
def fetch(job):
 sym,cur=job
 global next_req
 q=urllib.parse.urlencode(dict(symbol=sym,productType='USDT-FUTURES',granularity='5m',limit=200,endTime=cur))
 url='https://api.bitget.com/api/v2/mix/market/history-candles?'+q
 for retry in range(5):
  try:
   with lock:
    now=time.monotonic();delay=max(0,next_req-now);next_req=max(now,next_req)+.12
   if delay:time.sleep(delay)
   with urllib.request.urlopen(url,timeout=20) as r:d=json.load(r)
   if d.get('code')!='00000' or not d['data']:raise RuntimeError(str(d)[:150])
   return sym,d['data']
  except Exception as e:
   if retry==4:raise
   time.sleep(retry+1)
allrows={s:{} for s in SYMS}
jobs=[(s,t) for t in ends for s in SYMS]
with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
 for n,f in enumerate(concurrent.futures.as_completed([pool.submit(fetch,j) for j in jobs]),1):
  s,rows=f.result()
  for x in rows:
   t=int(x[0])
   if START<=t and t+300000<=END:
    old=allrows[s].get(t)
    if old and old!=x[:7]:raise RuntimeError('conflicting historical row')
    allrows[s][t]=x[:7]
  if n%80==0:print(n,len(jobs),{s:len(x) for s,x in allrows.items()},flush=True)
for s,d in allrows.items():
 expected=set(range(START,END,300000));missing=expected-set(d)
 if missing:raise RuntimeError(f'{s} missing {len(missing)}')
 p=root/(s+'.json');p.write_text(json.dumps([d[t] for t in sorted(d)],separators=(',',':')))
 print(s,len(d),hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
