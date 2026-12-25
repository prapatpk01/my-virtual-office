"""Repair public Bitget exact missing 5m timestamps; never interpolate OHLCV."""
import argparse,concurrent.futures,hashlib,json,pathlib,threading,time,urllib.parse,urllib.request
from sentinel_v4_fetch_bitget import SYMS,STEP
lock=threading.Lock();next_request=0.

def get(symbol,t):
    global next_request
    url='https://api.bitget.com/api/v2/mix/market/history-candles?'+urllib.parse.urlencode(dict(symbol=symbol,granularity='5m',productType='USDT-FUTURES',limit=1,endTime=t+STEP))
    for attempt in range(4):
        try:
            with lock:
                now=time.monotonic()
                if next_request>now:time.sleep(next_request-now)
                next_request=time.monotonic()+.10 # <=10 requests/s across workers
            with urllib.request.urlopen(url,timeout=30) as response:r=json.load(response)
            if r.get('code')!='00000':raise RuntimeError(r.get('msg'))
            row=next((z for z in r.get('data',[]) if int(z[0])==t),None)
            if row is None:raise RuntimeError(f'Missing exact {symbol} {t}')
            return symbol,t,row
        except Exception:
            if attempt==3:raise
            time.sleep(1+attempt)
def main():
    p=argparse.ArgumentParser();p.add_argument('--data-dir',required=True);p.add_argument('--overlay-dir');p.add_argument('--out',required=True);args=p.parse_args()
    source=pathlib.Path(args.data_dir);dest=pathlib.Path(args.out);dest.mkdir(exist_ok=True,parents=True)
    all_rows={};gaps=[]
    for symbol in SYMS:
        f=f'v4-{symbol}-5m.json';raw=json.load(open(source/f));rows={int(x[0]):x for x in raw};lo,hi=min(rows),max(rows)
        if args.overlay_dir:
            for x in json.load(open(pathlib.Path(args.overlay_dir)/f)):
                t=int(x[0])
                if lo<=t<=hi:
                    if t in rows and rows[t]!=x:raise RuntimeError(f'Conflicting OHLCV at {symbol} {t}')
                    rows[t]=x
        missing=[t for t in range(lo,hi+STEP,STEP) if t not in rows];gaps.extend((symbol,t) for t in missing);all_rows[symbol]=rows
        print(symbol,'missing',len(missing),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        for i,(s,t,row) in enumerate(pool.map(lambda a:get(*a),gaps),1):
            all_rows[s][t]=row
            if i%40==0:print('Repaired',i,'/',len(gaps),flush=True)
    for s,rows in all_rows.items():
        times=sorted(rows)
        assert all(b-a==STEP for a,b in zip(times,times[1:]))
        f=dest/f'v4-{s}-5m.json';f.write_text(json.dumps([rows[t] for t in times]))
        print(s,len(rows),hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
