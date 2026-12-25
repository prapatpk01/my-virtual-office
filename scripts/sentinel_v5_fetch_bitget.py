"""Fetch public 15M Bitget OHLCV in disjoint shards. No credentials or orders."""
import argparse,concurrent.futures,datetime,hashlib,json,math,pathlib,threading,time,urllib.parse,urllib.request
SYMS=('BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT')
STEP=900000
DAY=86400000
_lock=threading.Lock()
_next=0.0

def request(params,endpoint='history-candles'):
    global _next
    url='https://api.bitget.com/api/v2/mix/market/'+endpoint+'?'+urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with _lock:
                now=time.monotonic()
                if _next>now:time.sleep(_next-now)
                _next=time.monotonic()+.1 # <=10 requests/s across all workers
            with urllib.request.urlopen(url,timeout=30) as response:r=json.load(response)
            if r.get('code')!='00000':raise RuntimeError(str(r.get('msg')))
            return r.get('data') or []
        except Exception:
            if attempt==3:raise
            time.sleep(1+attempt)

def fetch_slice(sym,start,end,dirpath):
    cursor=end;rows={}
    # History endTime exclusive on exact candle boundary, no -1ms.
    for _ in range(100):
        if cursor<=start:break
        page=request(dict(symbol=sym,granularity='15m',productType='USDT-FUTURES',limit=200,endTime=cursor))
        if not page:break
        oldest=min(int(x[0]) for x in page)
        if oldest>=cursor:raise RuntimeError(f'Pagination stalled {sym}')
        for x in page:
            t=int(x[0])
            if start<=t<end:rows[t]=x
        cursor=oldest
    missing=[t for t in range(start,end,STEP) if t not in rows]
    if missing:raise RuntimeError(f'{sym} range {start}-{end} missing {len(missing)} exact candles; refuse to interpolate')
    p=dirpath/f'{sym}-{start}.json';p.write_text(json.dumps([rows[t] for t in sorted(rows)]))
    print('slice',sym,start,len(rows),flush=True)
    return sym,start,p

def main():
    p=argparse.ArgumentParser();p.add_argument('--start',required=True);p.add_argument('--end',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    def ts(s):
        d=datetime.datetime.fromisoformat(s.replace('Z','+00:00'))
        if d.tzinfo is None:raise ValueError('timezone required')
        t=int(d.timestamp()*1000)
        if t%STEP:raise ValueError('15m aligned boundaries required')
        return t
    start,end=map(ts,(a.start,a.end));out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True);tmp=out/'slices';tmp.mkdir(exist_ok=True)
    tasks=[(sym,t,min(t+14*DAY,end),tmp) for t in range(start,end,14*DAY) for sym in SYMS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        items=list(pool.map(lambda x:fetch_slice(*x),tasks))
    meta={}
    for sym in SYMS:
        rows=[]
        for _,_,fp in sorted((x for x in items if x[0]==sym),key=lambda x:x[1]):rows.extend(json.load(open(fp)))
        times=[int(x[0]) for x in rows]
        assert times==list(range(start,end,STEP)),f'Invalid {sym} coverage'
        file=out/f'v5-{sym}-15m.json';file.write_text(json.dumps(rows))
        meta[sym]=dict(n=len(rows),first=times[0],last=times[-1],sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        print('complete',sym,meta[sym],flush=True)
    (out/'data_manifest.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
