"""Replay closed signals against sampled one-minute opens."""
import sys,bisect,collections
import sentinel_grid_replay as r
from trading import smart_grid as g, basket_grid as bg
folder=sys.argv[1]
m=sorted(r.read(folder,'1m').values())
start,end=1797392700000,1798602300000
assert [x[0] for x in m]==list(range(start//3600000*3600000,end,60000))
tf={ms:r.resample(m,ms,r.read(folder,t)) for t,ms in [('5m',300000),('15m',900000),('1H',3600000)]}
b=dict(cash=300.,legs={},closed=0,cooldown=0)
peak=300
dd=0
events=collections.Counter()
counts=collections.Counter()
for t,p,*_ in m:
    if t<start:continue
    if t%300000==0:
        rows=[]
        for ms,data in tf.items():
            i=bisect.bisect_left(data,[t//ms*ms])
            rows.append(data[i-200:i])
        s=g.indicators(*rows,t)
        s['trigger']=bg.trigger(s,[x[4] for x in rows[0]])
    e=bg.advance(b,s,p,t/1000)
    events[e]+=1
    if e.startswith('CLOSE'):counts[b['history'][0]['key']]+=1
    eq=b['cash']+b.get('floating',0)
    peak=max(peak,eq)
    dd=max(dd,1-eq/peak)
print(events,counts,b.get('results'),b['cash'],eq,dd,b.get('basket'))
