import json
import urllib.parse
from unittest.mock import patch
from scripts import sentinel_v4_fetch_bitget as fetch

def test_history_end_cursor_preserves_all_bars(tmp_path):
    step=fetch.STEP;start=100000*step;end=start+401*step
    candles=[[str(t),'100','101','99','100','10','1000'] for t in range(start,end,step)]
    class Response:
        def __init__(self,url):
            q=urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            cutoff=int(q['endTime'][0])//step*step;limit=int(q['limit'][0]);self.rows=[x for x in candles if int(x[0])<cutoff][-limit:]
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def read(self):return json.dumps({'code':'00000','data':self.rows}).encode()
    with patch.object(fetch.urllib.request,'urlopen',side_effect=lambda u,timeout:Response(u)),patch.object(fetch.time,'sleep'):
        m=fetch.fetch('BTCUSDT',end,start,tmp_path,True)
    assert m['rows']==401
    assert json.load(open(tmp_path/'v4-BTCUSDT-5m.json'))==candles
