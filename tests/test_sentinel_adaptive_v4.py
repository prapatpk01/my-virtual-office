import unittest
from dataclasses import replace
from trading.strategies.sentinel_quant_strategy import Bar,TF
from trading.strategies.sentinel_adaptive_v4 import DEFAULT,MODULES,MIN_NET_RR,decide,features,risk_plan
from test_sentinel_structure_strategy import sample


def feature(state='trend'):
    x=Bar(100*TF,100,101,99.8,100.9,300)
    f=dict(reason='OK',x=x,atr=1.,ha=2.0,slope=.40,hclose=110.,ema=105.,structure=1,er=.4,compression=.6,rvol=1.8,
           trend={'long':dict(side='long',impulse=3.,fib=.5,ob=False,vw=True,tl=False,confirm=True,micro=True,stop=99.,level=102.,room=6.)},breakout={},reversal={})
    if state=='breakout':f.update(compression=.2,breakout={'long':dict(side='long',level=100.,stop=99.,rv=1.8,age=0,gap=.9,room=6.,retest=True)})
    if state=='range':f.update(slope=.05,hclose=105.,structure=0,reversal={'short':dict(side='short',level=101.,stop=102.5,room=6.,age=1,micro=True)})
    return f

class V4Tests(unittest.TestCase):
    def test_only_one_market_module_active(self):
        for state,module in zip(('trend','breakout','range'),MODULES):
            d,p=decide(feature(state))
            self.assertEqual(d['active_module'],module)
            self.assertEqual(sum(v!='INACTIVE' for v in d['modules'].values()),1)
            self.assertIsNotNone(p,(state,d))
            self.assertEqual(p['module'],module)
            self.assertGreaterEqual(p['net_rr'],MIN_NET_RR)
            self.assertGreaterEqual(p['target_r'],2.)
    def test_no_mandatory_all_indicators(self):
        f=feature();c=f['trend']['long'];c.update(fib=.20,ob=True,vw=False,tl=True)
        self.assertIsNotNone(decide(f)[1])
        c.update(ob=False);self.assertIsNone(decide(f)[1]);self.assertIn('FIB_OR_OB',decide(f)[0]['wait'])
    def test_risk_not_bypassed_and_room_respected(self):
        f=feature();c=f['trend']['long'];c['room']=.1
        d,p=decide(f);self.assertIsNone(p);self.assertEqual(d['risk_reason'],'TARGET_ROOM')
        f=feature();f.update(atr=.005,ha=.01);f['trend']['long'].update(stop=100.895,room=.03)
        p,r=risk_plan(f,f['trend']['long'],MODULES[0],DEFAULT)
        self.assertIsNone(p);self.assertIn(r,('NET_RR','TARGET_ROOM','SL_DISTANCE'))
    def test_shock_and_data_gap_never_signal(self):
        self.assertIsNone(decide({'reason':'VOLATILITY_SHOCK'})[1])
        b,h=sample();i=600;bb=b[:i+1];hh=h[:(i+1)//4]
        self.assertEqual(features(bb[:-2]+bb[-1:],hh)['reason'],'SESSION_GAP_WARMUP')
    def test_no_lookahead_prefix_and_determinism(self):
        b,h=sample();i=600;bb=b[:i+1];hh=h[:(i+1)//4]
        f=features(bb,hh);a=decide(f)
        # Modify later candles not supplied to the engine.
        b[i+1].close*=3;h[(i+1)//4].high*=3
        self.assertEqual(a,decide(features(bb,hh)))
    def test_disabled_module_does_not_fall_through_to_wrong_regime(self):
        d,p=decide(feature('range'),replace(DEFAULT,enabled=(MODULES[0],)))
        self.assertEqual(d['reason'],'MODULE_DISABLED');self.assertIsNone(p)
    def test_volume_breakout_not_against_confirmed_trend(self):
        f=feature('breakout');f['breakout']={'short':dict(side='short',level=100,stop=101,rv=2.,age=0,gap=.5,room=6.,retest=True)}
        d,p=decide(f);self.assertEqual(d['active_module'],MODULES[0]);self.assertEqual(p['side'],'long')
