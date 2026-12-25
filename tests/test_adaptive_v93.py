import sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from trading import adaptive_v93 as v,aegis
from trading.adaptive_v93_shadow import Book
def hour(**kwargs):
    return dict(dict(side='LONG',adx=30,chop=45,ratio=1.,spread=1.,ema9=100,ema21=99,ema55=98,atr=1,shock=False),**kwargs)
def ctx(**kwargs):
    return dict(dict(hours=[hour()]*4,stamp=90000,mstructure='LONG',m9=100,m21=99.8,m55=98,matr=.9,bos={},
                     range_low=99.,range_high=103.,highs=[101.5,102.4],lows=[96,97]),**kwargs)
def bars():
    b=[(100000+j*300,99.7,99.9,99.50,99.7,100.) for j in range(59)]
    b.append((100000+59*300,99.75,100.3,99.60,100.25,120.))
    return b
def cand(ts=300,side='LONG'):
    sg=1 if side=='LONG' else -1
    return dict(status='CANDIDATE',regime='TREND',side=side,entry_ref=100.,sl=100.-sg, tp1=100.+1.5*sg,tp2=100.+2.5*sg,
                atr5=.5,profile='balanced',stamp=ts,source='BOS',trigger='MICRO_BOS',target='LIQUIDITY',rr=1.5,reason='PASS')
class TestRegime(unittest.TestCase):
    def test_shadow_default_locked(self):
        self.assertEqual(v.ACTIVE.name,'selective')
    def test_regimes(self):
        self.assertEqual(v.regime(ctx(),v.PROFILES[0]),'TREND')
        self.assertEqual(v.regime(ctx(hours=[hour(side='NEUTRAL',adx=15,chop=62,spread=.9)]*4),v.PROFILES[0]),'RANGE')
        self.assertEqual(v.regime(ctx(hours=[hour(ratio=.7,chop=60)]*3+[hour()]),v.PROFILES[0]),'COMPRESSION')
        self.assertEqual(v.regime(ctx(hours=[hour()]*3+[hour(shock=True)]),v.PROFILES[0]),'SHOCK')
        self.assertEqual(v.regime(ctx(hours=[hour(side='NEUTRAL',adx=25,chop=50)]*4),v.PROFILES[0]),'TRANSITION')
    def test_trend_candidate_and_shock(self):
        x=v.diagnose(bars(),ctx(),v.PROFILES[0])
        self.assertEqual(x['status'],'CANDIDATE',x);self.assertEqual(x['regime'],'TREND');self.assertGreater(x['rr'],1.10)
        self.assertIsNotNone(v.plan(x,x['entry_ref'],v.PROFILES[0]))
        self.assertEqual(v.diagnose(bars(),ctx(),v.PROFILES[0],shock=aegis.Shock(fresh=True,score=90))['regime'],'SHOCK')
        self.assertIsNone(v.plan(x,x['entry_ref']+10,v.PROFILES[0]))
    def test_range_sweep_and_compression_retest(self):
        b=[(100000+j*300,99.30,99.45,99.15,99.30,100.) for j in range(58)]
        b.append((100000+58*300,99.25,99.45,98.80,99.35,100.))
        b.append((100000+59*300,99.35,99.75,99.20,99.65,120.))
        rg=ctx(hours=[hour(side='NEUTRAL',adx=15,chop=62,spread=.9)]*4)
        d=v.diagnose(b,rg,v.PROFILES[0])
        self.assertEqual(d['status'],'CANDIDATE',d);self.assertEqual(d['source'],'RANGE_SWEEP');self.assertEqual(d['target'],'RANGE_MID_EDGE')
        cp=ctx(hours=[hour(ratio=.7,chop=60)]*3+[hour()],bos={'LONG':dict(level=99.8,width=3.,age=2,stamp=90000,rvol=1.4)})
        d=v.diagnose(bars(),cp,v.PROFILES[0])
        self.assertEqual(d['status'],'CANDIDATE',d);self.assertEqual(d['source'],'BOX_RETEST')
    def test_plan_both_sides(self):
        for side in ('LONG','SHORT'):
            p=v.plan(cand(side=side),100.)
            self.assertIsNotNone(p);self.assertLessEqual(p['risk'],5.000001);self.assertLessEqual(p['qty']*100,400.000001)
            self.assertIsNone(v.plan(cand(side=side),102.))
    def test_no_future_entry_and_restart(self):
        with tempfile.TemporaryDirectory() as d:
            path=d+'/shadow.json';b=Book(path=path)
            b.step('BTCUSDT',(0,100,100.1,99.9,100,100.),cand());self.assertFalse(b.s['pos'])
            b.save();b=Book(path=path)
            b.step('BTCUSDT',(300,100,100.1,99.5,100,100.),None);self.assertIn('BTCUSDT',b.s['pos'])
            b.save();b=Book(path=path)
            b.step('BTCUSDT',(300,100,105,90,100,100.),None);self.assertIn('BTCUSDT',b.s['pos'])
            b.step('BTCUSDT',(600,100,101.6,100.4,101.5,100.),None)
            self.assertTrue(b.s['pos']['BTCUSDT']['tp1_hit'])
            b.step('BTCUSDT',(900,101.6,102.6,101.4,102.5,100.),None)
            self.assertEqual(len(b.s['trades']),1);self.assertEqual(b.s['trades'][0]['reason'],'TP2')
            self.assertGreater(b.s['trades'][0]['pnl'],0)
            self.assertAlmostEqual(b.s['cash']-1000,b.s['trades'][0]['pnl'])
    def test_same_bar_exit_cannot_free_slot_for_earlier_open(self):
        b=Book()
        for sym in ('BTCUSDT','XAUUSDT'):
            b.step(sym,(0,100,100.2,99.9,100,100.),cand())
        for sym in ('BTCUSDT','XAUUSDT'):
            b.step(sym,(300,100,100.2,99.8,100,100.),None)
        b.step('CLUSDT',(300,100,100.2,99.8,100,100.),cand(600))
        b.step('BTCUSDT',(600,100,100.2,98,99,100.),None)
        b.step('CLUSDT',(600,100,100.2,99.8,100,100.),None)
        self.assertNotIn('CLUSDT',b.s['pos']);self.assertEqual(b.s['counts']['BLOCK:PORTFOLIO_CAP'],1)
    def test_adverse_first_and_gap(self):
        b=Book();b.step('SOLUSDT',(0,100,100.2,99.9,100,100.),cand())
        b.step('SOLUSDT',(300,100,103,98,100,100.),None)
        self.assertEqual(b.s['trades'][0]['reason'],'SL');self.assertLess(b.s['trades'][0]['pnl'],0)
        b=Book();b.step('BTCUSDT',(0,100,100.2,99.9,100,100.),cand());b.step('BTCUSDT',(300,100,100.1,99.8,100,100.),None)
        b.step('BTCUSDT',(1200,100,103,98,100,100.),None)
        self.assertEqual(b.s['unverified'],1);self.assertEqual(len(b.s['trades']),0);self.assertAlmostEqual(b.s['cash'],1000.)
if __name__=='__main__':unittest.main()
