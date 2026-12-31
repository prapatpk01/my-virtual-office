"""Public OHLCV/funding downloader. No private account access."""
import json,sys,time
from pathlib import Path
from urllib.request import urlopen
from urllib.parse import urlencode
import pandas as pd

def read(endpoint,s,**params):
    url='https://api.bitget.com/api/v2/mix/market/'+endpoint+'?'+urlencode(dict(symbol=s+'USDT',productType='USDT-FUTURES',**params))
    for attempt in range(4):
        try:
            with urlopen(url,timeout=20) as response:
                obj=json.load(response)
            if obj.get('code')!='00000' or not obj.get('data'):raise ValueError('empty or failed data')
            return obj['data']
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)

def fetch(folder,s,start,end):
    cur=end
    i=0
    while cur>start:
        rows=read('history-candles',s,granularity='5m',limit=200,endTime=cur)
        subset=[r for r in rows if start<=int(r[0])<cur]
        nxt=min(int(r[0]) for r in rows)
        if nxt>=cur:raise ValueError('cursor did not advance')
        if subset:
            (folder/f'{s}{i}.csv').write_text(''.join(','.join(map(str,r[:6]))+'\n' for r in subset))
        cur=nxt
        i+=1
        time.sleep(.15)
    rates={}
    for page in range(1,100):
        records=read('history-fund-rate',s,pageSize=100,pageNo=page)
        old=len(rates)
        rates.update({int(r['fundingTime']):r for r in records})
        if min(rates)<=start:break
        if len(rates)==old:raise ValueError('funding incomplete')
        time.sleep(.15)
    if min(rates)>start or max(rates)<end-12*3600000:raise ValueError('funding coverage incomplete')
    (folder/(s+'.json')).write_text(json.dumps(dict(data=list(rates.values()))))

if __name__=='__main__':
    folder=Path(sys.argv[1])
    folder.mkdir(parents=True,exist_ok=False)
    start,end=[pd.Timestamp(t,tz='UTC').value//1000000 for t in sys.argv[2:4]]
    for symbol in ('BTC','SOL','CL','XAU'):fetch(folder,symbol,start,end)
