"""Fetch actual Bitget public funding settlements; no keys or trading."""
import argparse, concurrent.futures, hashlib, json, pathlib, time, urllib.parse, urllib.request
from sentinel_v4_fetch_bitget import SYMS

def fetch(symbol, out):
    rows={}
    for page in range(1,41):
        params=dict(symbol=symbol,productType='USDT-FUTURES',pageSize=100,pageNo=page)
        for attempt in range(3):
            try:
                with urllib.request.urlopen('https://api.bitget.com/api/v2/mix/market/history-fund-rate?'+urllib.parse.urlencode(params),timeout=30) as r: payload=json.load(r)
                if payload.get('code')!='00000':raise RuntimeError(str(payload.get('msg')))
                break
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
        batch=payload.get('data') or []
        before=len(rows)
        for v in batch: rows[int(v['fundingTime'])]=float(v['fundingRate'])
        if not batch or len(rows)==before or len(batch)<100:break
        time.sleep(.2)
    path=out/f'funding-{symbol}.json'
    path.write_text(json.dumps(rows,sort_keys=True))
    return dict(symbol=symbol,n=len(rows),start=min(rows) if rows else None,end=max(rows) if rows else None,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);args=p.parse_args()
    out=pathlib.Path(args.out);out.mkdir(exist_ok=True,parents=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for x in pool.map(lambda s:fetch(s,out),SYMS):print(json.dumps(x),flush=True)
