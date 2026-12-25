import math
import unittest
from trading.strategies.sentinel_quant_strategy import Bar
from trading.strategies import sentinel_momentum_runner_v51 as q
from trading.strategies import sentinel_momentum_runner_v5 as v5

class QualityTests(unittest.TestCase):
    def bars(self,trend=False,n=100):
        return [Bar(i*v5.HOUR,100+i if trend else 100,101+i if trend else 101,99+i if trend else 99,100.5+i if trend else 100,100) for i in range(n)]
    def test_rvol_excludes_current_volume(self):
        b=self.bars()
        b[-1].volume=115
        self.assertAlmostEqual(q.relative_volume(b),1.15)
        b[-1].volume=0;self.assertEqual(q.relative_volume(b),0)
        for z in b[-21:-1]:z.volume=0
        self.assertIsNone(q.relative_volume(b))
    def test_wilder_adx_trend_and_flat(self):
        a=q.wilder_adx(self.bars(True))
        self.assertAlmostEqual(a['adx'],100.0)
        self.assertAlmostEqual(a['minus_di'],0.)
        self.assertGreater(a['plus_di'],0.)
        a=q.wilder_adx(self.bars(False));self.assertAlmostEqual(a['adx'],0.)
    def test_wilder_exact_small_period(self):
        # TR=2 throughout. +DM 1 then +DM 1 then -DM 1; Wilder p/m
        # after initial two intervals 2/0, then 1/1; DX=100,0; ADX=50.
        b=[Bar(0,10,11,9,10,1),Bar(v5.HOUR,11,12,10,11,1),Bar(2*v5.HOUR,12,13,11,12,1),Bar(3*v5.HOUR,11,12,10,11,1)]
        a=q.wilder_adx(b,2);self.assertAlmostEqual(a['adx'],50.)
        self.assertAlmostEqual(a['plus_di'],25.);self.assertAlmostEqual(a['minus_di'],25.)
    def test_OR_is_not_AND(self):
        d={'reason':'CANDIDATE'};c={'side':'long','ts':1}
        for vals in (dict(rvol=1.2,adx=10.),dict(rvol=.8,adx=22.)):
            _,p=q.gate(d,c,vals,q.PROFILES[-1]);self.assertIsNotNone(p);self.assertEqual(p['side'],'long')
        diag,p=q.gate(d,c,dict(rvol=1.0,adx=19.),q.PROFILES[-1])
        self.assertIsNone(p);self.assertEqual(diag['reason'],'QUALITY_WAIT_RVOL_OR_ADX')
    def test_gates_do_not_generate_candidate_or_mutate(self):
        d={'reason':'WAIT_BREAKOUT'};c=None
        diag,p=q.gate(d,c,dict(rvol=2.,adx=40.),q.PROFILES[-1])
        self.assertIsNone(p);self.assertEqual(diag['reason'],'WAIT_BREAKOUT')
        self.assertEqual(d,{'reason':'WAIT_BREAKOUT'})
        c={'side':'short','ts':2,'stop':100}
        _,new=q.gate({'reason':'CANDIDATE'},c,dict(rvol=2.,adx=40.),q.PROFILES[0])
        self.assertEqual(new['side'],'short');self.assertEqual(new['stop'],100);self.assertNotIn('adx',c)
    def test_missing_and_prefix_guard(self):
        b=self.bars(True)
        a=q.features(b[:99]);b[99].high*=3;b[99].volume*=100
        self.assertEqual(a,q.features(b[:99]))
        self.assertIsNone(q.features(b[:-2]+b[-1:])['adx'])
        self.assertIsNone(q.gate({'reason':'CANDIDATE'},{'side':'short'},dict(rvol=None,adx=None),q.PROFILES[-1])[1])
if __name__=='__main__':unittest.main()
