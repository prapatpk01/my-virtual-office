"""Download public Bitget USDT-FUTURES 5m candles for research, no credentials/orders."""
import argparse,concurrent.futures,datetime,hashlib,json,pathlib,time,urllib.parse,urllib.request
SYMS=('BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT');STEP=300000;DAY=86400000

def fetch(symbol,end,start,out,history=False):
    rows={};cursor=end
    for _ in range(150 if history else 50):
        if cursor<start:break
        params=dict(symbol=symbol,granularity='5m',productType='USDT-FUTURES',limit=200 if history else 1000,endTime=cursor)
        for attempt in range(3):
            try:
                with urllib.request.urlopen('https://api.bitget.com/api/v2/mix/market/'+('history-candles' if history else 'candles')+'?'+urllib.parse.urlencode(params),timeout=30) as r: result=json.load(r)
                if result.get('code')!='00000':raise RuntimeError(str(result.get('msg')))
                break
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
        page=result.get('data') or []
        if not page:break
        oldest=min(int(x[0]) for x in page)
        if oldest>=cursor:raise RuntimeError(f'{symbol}: pagination did not advance')
        rows.update({int(x[0]):x for x in page if int(x[0])+STEP<=end and int(x[0])>=start})
        # Classic history-candles endTime is exclusive at a candle boundary.
        # Subtracting 1 ms rounds to the prior interval and drops one candle/page.
        cursor=oldest if history else oldest-1;time.sleep(.15)
    if not rows:raise RuntimeError(f'No data for {symbol}')
    values=[rows[t] for t in sorted(rows)];encoded=json.dumps(values).encode();path=out/f'v4-{symbol}-5m.json';path.write_bytes(encoded)
    return dict(symbol=symbol,rows=len(rows),start=min(rows),end=max(rows)+STEP,sha256=hashlib.sha256(encoded).hexdigest())

def main():
    p=argparse.ArgumentParser();p.add_argument('--end',required=True,help='ISO datetime with timezone, exclusive candle close cutoff');p.add_argument('--days',type=int,default=45);p.add_argument('--history',action='store_true',help='Use Classic history-candles endpoint for older periods');p.add_argument('--out',default='/tmp');a=p.parse_args();d=datetime.datetime.fromisoformat(a.end.replace('Z','+00:00'))
    if d.tzinfo is None:raise ValueError('Use explicit timezone')
    end=int(d.timestamp()*1000)//STEP*STEP;out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:meta=list(pool.map(lambda sym:fetch(sym,end,end-a.days*DAY,out,a.history),SYMS))
    print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
