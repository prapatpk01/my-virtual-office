"""Fixed-rule forward split, signal-level only. JSONL batches of OHLCV (ms), oldest first."""
import json,sys,bisect,collections
from trading import adaptive_v11,regime_live,aegis_v22
from trading.adaptive_council_shadow import Shadow
from trading.adaptive_v10_live import Gate

def replay(base,path):
    sym=base+'/USDT:USDT'
    def load(tf):
        with open(path+'/'+base+'USDT'+tf) as f:return [r for line in f for r in json.loads(line)]
    five=load('5m')
    frames={k:load(tf) for k,tf in [(900,'15m'),(3600,'1h'),(14400,'4h')]}
    shadow=Shadow()
    gates=[Gate(),Gate()]
    stats=collections.Counter()
    for i in range(576,len(five)-1):
        rows=five[i-576:i+1]
        t=rows[-1][0]//1000+300
        if t%300:raise ValueError('unaligned M5')
        def window(k,n):
            a=frames[k]
            j=bisect.bisect_right(a,(t-k)*1000,key=lambda r:r[0])
            return a[max(0,j-n):j]
        px=rows[-1][4]
        ops=shadow.opinions(sym,rows,window(900,421),window(3600,421),window(14400,421),window(3600,1200),t,px,live_entry=True)
        plans=shadow.plans[sym]
        inds=shadow.indicators[sym]
        ops=adaptive_v11.extend(sym,ops,plans,inds,rows,t,px,.0006,.0001)
        period='A' if i<576+(len(five)-577)//2 else 'B'
        stats[period]+=1
        for version,gate in enumerate(gates):
            tag=period+('old' if not version else 'new')
            if version:
                ops,regime=regime_live.prepare(sym,ops,plans,inds,rows,t,px,.0006,.0001)
                ops=regime_live.prioritize(ops,regime)
            if not any(x.candidate for x in ops):continue
            stats[tag+' setup']+=1
            em=aegis_v22.detect(rows,t)
            checks=aegis_v22.evidence(rows,t) if em.elevated else {}
            for v in checks.values():
                for fam in ('BREAKOUT','AUCTION','TREND'):v[fam]=bool(v.get('SMC84') and v.get('SIMPLE'))
            vote=aegis_v22.entry(ops,em,checks)
            plan=plans.get(vote.origin)
            vote=gate.check(sym,t,ops,em,rows,plan,vote)
            if vote.action!='PASS':continue
            stats[tag+' pass']+=1
            sg=1 if vote.side=='LONG' else -1
            sl,tp=plan['sl'],plan['tp2']
            for _,_,h,l,_,_ in five[i+1:]:
                if (l<=sl if sg>0 else h>=sl):
                    stats[tag+' SL']+=1;break
                if (h>=tp if sg>0 else l<=tp):
                    stats[tag+' TP']+=1;break
            else:stats[tag+' pending']+=1
    print(base,dict(stats),flush=True)
if __name__=='__main__':replay(*sys.argv[1:])
