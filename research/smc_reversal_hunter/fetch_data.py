import urllib.request, urllib.parse, json, time, datetime, pathlib, concurrent.futures
UTC=datetime.timezone.utc
END=int(datetime.datetime(2026,12,27,tzinfo=UTC).timestamp())*1000
START=END-86*86400000
SYMS=['BTCUSDT','SOLUSDT','XAUUSDT','CLUSDT']
root=pathlib.Path('data');root.mkdir(exist_ok=True)
def fetch(sym):
    out=root/(sym+'.json')
    if out.exists(): return (sym,'cached',len(json.loads(out.read_text())))
    cursor=END
    collected={}
    page=0
    while cursor>START:
        q=urllib.parse.urlencode(dict(symbol=sym,productType='USDT-FUTURES',granularity='5m',limit=200,endTime=cursor))
        url='https://api.bitget.com/api/v2/mix/market/history-candles?'+q
        for retry in range(5):
            try:
                with urllib.request.urlopen(url,timeout=18) as r: data=json.load(r)
                if data.get('code')!='00000': raise RuntimeError(str(data)[:250])
                rows=data['data'];break
            except Exception as e:
                if retry==4: raise
                time.sleep(1+retry)
        if not rows: raise RuntimeError(f'{sym} empty page {cursor}')
        old=min(int(x[0]) for x in rows)
        if old>=cursor: raise RuntimeError(f'{sym} pagination stalled')
        for x in rows:
            t=int(x[0])
            if START<=t and t+300000<=END:
                collected[t]=x[:7]
        cursor=old
        page+=1
        if page%25==0: print(sym,page,len(collected),datetime.datetime.fromtimestamp(cursor/1000,UTC),flush=True)
        time.sleep(.08)
    sortedrows=[collected[t] for t in sorted(collected)]
    out.write_text(json.dumps(sortedrows,separators=(',',':')))
    return sym,len(sortedrows),sortedrows[0][0],sortedrows[-1][0]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    for f in concurrent.futures.as_completed([pool.submit(fetch,s) for s in SYMS]):
        try: print('DONE',f.result(),flush=True)
        except Exception as e: print('ERROR',repr(e),flush=True)
