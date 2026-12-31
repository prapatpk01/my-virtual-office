"""Public USDT futures candles only. No account or execution endpoints."""
import json,sys,time,urllib.request,urllib.parse
from pathlib import Path
def download(base,path,end):
    for tf,seconds,count in [('5m',300,2600),('4h',14400,450),('1h',3600,1200),('15m',900,1400)]:
        data={}
        cursor=end*1000
        for page in range(5):
            if len(data)>=count:break
            params=dict(symbol=base+'USDT',productType='USDT-FUTURES',granularity=tf.upper(),limit=1000,endTime=cursor)
            if tf.endswith('m'):params['granularity']=tf
            endpoint='candles'
            if page and tf=='1h':
                endpoint='history-candles'
                params['limit']=200
            url='https://api.bitget.com/api/v2/mix/market/'+endpoint+'?'+urllib.parse.urlencode(params)
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url,timeout=20) as f:response=json.load(f)
                    if response['code']!='00000':raise ValueError(response.get('msg'))
                    break
                except Exception:
                    if attempt==2:raise
                    time.sleep(1)
            for r in response['data']:
                t=int(r[0])
                if t+seconds*1000<=end*1000:data[t]=[t,*map(float,r[1:6])]
            if not data or min(data)>=cursor:break
            cursor=min(data)
        times=sorted(data)[-count:]
        print(base,tf,len(times),sum(y-x!=seconds*1000 for x,y in zip(times,times[1:])),flush=True)
        if len(times)<count:raise ValueError('incomplete '+tf)
        Path(path,base+'USDT'+tf).write_text(json.dumps([data[x] for x in times]))
if __name__=='__main__':download(sys.argv[1],sys.argv[2],int(sys.argv[3]))
