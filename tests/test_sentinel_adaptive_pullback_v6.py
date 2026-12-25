import unittest
from trading.strategies.sentinel_quant_strategy import Bar,TF
from trading.strategies import sentinel_adaptive_pullback_v6 as v
from trading.strategies import sentinel_momentum_runner_v5 as v5
from scripts.sentinel_v5_backtest import simulate,utc,SYMS,STEP

class PullbackTests(unittest.TestCase):
    def fixture(self,side='long'):
        s=1 if side=='long' else -1
        return dict(reason='OK',trend=s,side=side,ts=v.HOUR,context=side.upper(),
                    m15_atr=.4,h1_atr=1.2,rvol=1.2,adx=10.,micro_bos=True,micro_level=100.,chase_atr=.7,
                    touches=[dict(age=0,extreme=100-s*1.1,any_rejection=True,current_rejection=True,touch_ts=0)],
                    signal_close=100+s*.3)
    def test_or_not_and(self):
        for a,r in ((10,1.2),(21,.8)):
            f=self.fixture();f.update(adx=a,rvol=r)
            d,p=v.decide(f);self.assertIsNotNone(p,d)
        f=self.fixture();f.update(adx=19,rvol=1.1)
        d,p=v.decide(f);self.assertIsNone(p);self.assertEqual(d['reason'],'WATCH_QUALITY')
    def test_rejection_micro_and_staged(self):
        f=self.fixture();f['micro_bos']=False
        self.assertEqual(v.decide(f)[0]['reason'],'WATCH_MICRO_BOS')
        f['micro_bos']=True;f['touches'][0].update(age=2,current_rejection=False)
        self.assertIsNone(v.decide(f,v.PROFILES[0])[1]);self.assertIsNotNone(v.decide(f,v.PROFILES[1])[1])
        f['touches'][0]['age']=4;self.assertIsNone(v.decide(f,v.PROFILES[1])[1])
    def test_direction_and_stop_mirror(self):
        for side in ('long','short'):
            d,p=v.decide(self.fixture(side));self.assertIsNotNone(p,d)
            plan,why=v.entry_at_open(p,p['signal_close']);self.assertIsNotNone(plan,why)
            sign=plan['sign'];self.assertGreater(sign*(plan['entry']-plan['sl']),0)
            self.assertGreaterEqual(plan['net_rr_reference'],1.15)
            self.assertEqual(v.entry_at_open(p,p['signal_close']+1.)[1],'ENTRY_GAP')
    def test_no_chase_and_invalid_context(self):
        f=self.fixture();f['chase_atr']=2.;self.assertEqual(v.decide(f)[0]['reason'],'NO_CHASE')
        self.assertIsNone(v.decide({'reason':'H1_WAIT_EMA_STRUCTURE'})[1])
    def test_structure_pivots_reject_flat(self):
        h=[Bar(i*v.HOUR,100,101,99,100,100) for i in range(80)]
        self.assertEqual(v.context(h)['reason'],'H1_WAIT_EMA_STRUCTURE')
        # Oscillatory rising confirmed peaks + troughs.
        seq=[0,2,4,2,0,-2,-3,-1,1,3,5,3,1,-1,-2,0]
        h=[]
        for i in range(100):
            c=100+i*.16+seq[i%len(seq)]*.4
            h.append(Bar(i*v.HOUR,c-.03,c+.12,c-.15,c,100))
        c=v.context(h);self.assertEqual(c['structure'],'HH_HL');self.assertEqual(c['trend'],1)
        self.assertEqual(v.context(h[:-2]+h[-1:])['reason'],'H1_WARMUP')
    def test_m15_stale_context_and_prefix(self):
        m=[Bar(i*TF,100,101,99,100,100) for i in range(40)]
        c=dict(reason='OK',trend=1,h1_close_ts=0,h1_atr=1.2,last_hl=90,last_lh=110,adx=20)
        self.assertEqual(v.features(m,c)['reason'],'STALE_H1')
        c['h1_close_ts']=m[38].timestamp+TF
        a=v.features(m[:39],c)
        m[39].high*=2;m[39].volume*=2
        self.assertEqual(a,v.features(m[:39],c))
    def test_custom_entry_proxy_and_staggered_symbol_coverage(self):
        t=utc('2026-10-12')
        f=self.fixture();f['ts']=t
        d,p=v.decide(f);self.assertIsNotNone(p)
        data={s:[Bar(t,100.3,100.5,100.1,100.4,1),Bar(t+STEP,100.4,103,100.2,102,1)] for s in SYMS}
        data['CLUSDT']=data['CLUSDT'][1:] # no CL before available data
        pre={s:{t:(d,p,None)} if s in ('BTCUSDT','CLUSDT') else {} for s in SYMS}
        funding={s:{} for s in SYMS};meta={s:{'first':t,'cadence':8*v.HOUR} for s in SYMS}
        result=simulate(data,pre,funding,meta,t,t+2*STEP,v5.PROFILES[1],entry_fn=v.entry_at_open)
        self.assertEqual(result['fills'],1);self.assertEqual(result['symbols']['CLUSDT']['n'],0)
if __name__=='__main__':unittest.main()
