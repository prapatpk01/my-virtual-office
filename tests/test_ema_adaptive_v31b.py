"""V3.1B strategy, scoring, attribution and quote safety without exchange access."""
import unittest
from unittest.mock import patch
import pandas as pd
from test_ema_adaptive_v2 import strategy, frame
from adaptive_v31b import AdaptiveV31BRouter, THRESHOLDS, quote_distance_limit
from adaptive_v2 import quote_ok, record_version
from monitoring_v221 import compact_decision

class V31BTests(unittest.TestCase):
    def setUp(self):
        self.s=strategy.EMAHybridProStrategy()
        self.r=AdaptiveV31BRouter(self.s)
        self.h,self.m=frame(),frame()
        self.m['volume']=100.
        self.r._wma=lambda c,n:c+(.1 if n==10 else -.1)
        self.r._ema=lambda c,n:c+({8:.08,13:-.04,21:-.06}[n])
        self.r._adx_chop=lambda d,n=14:tuple(pd.Series(v,index=d.index) for v in (26,30,10,45,.6))
        self.r._cross_age=lambda *_:1
        self.r.smc._pivots=lambda _: ([],[])
        self.r.smc._structure_bias=lambda _: 'long'
        self.r._structural_signal=lambda d,side,why:self.r._signal(side,float(d.close.iloc[-1]),float(d.close.iloc[-1])-.9,float(d.close.iloc[-1])+1.512,"MA_CROSS",.6,why,d)

    def test_pullback_soft_volume_and_version(self):
        self.r._cross_age=lambda *_:None
        for f in (self.m,self.m.drop(columns="volume")):
            sig,s=self.r._evaluate(self.h,f,{})
            self.assertIsNotNone(sig,s)
            self.assertEqual(s['trigger'],'PULLBACK')
            self.assertEqual(s['threshold'],55)
            self.assertEqual(record_version({'trigger':sig.trigger}),'V3.1B')
            self.assertLessEqual(s['score'],100)
            self.assertEqual(s['score'],sum(s['components'].values()))
            self.assertIn('Momentum ',compact_decision(s))
            self.assertIn('/20',compact_decision(s))
            self.assertEqual(self.r._evaluate(self.h,f,{'consumed_event':s['event']})[1]['arbitration'],'DUPLICATE_SETUP')

    def test_wma_bias_controls_direction(self):
        self.r._wma=lambda c,n:c+(.1 if n==20 else -.1)
        sig,s=self.r._evaluate(self.h,self.m,{})
        self.assertEqual(s['direction'],'SHORT')
        self.assertIsNone(sig)

    def test_quote_drift_and_risk_still_block(self):
        self.assertTrue(quote_ok(100,100,99.1,1,99.1,"long",ema_distance=quote_distance_limit("PULLBACK")))
        self.assertFalse(quote_ok(100,100,99.1,1,99.1,"long"))
        self.assertFalse(quote_ok(100,99,99.1,1,99.1,"long",ema_distance=1.2))
        self.assertFalse(quote_ok(100,100,99.1,1,98,"long",ema_distance=1.2))

    def test_router_opt_in(self):
        with patch.dict("os.environ",{"EMA_STRATEGY_VERSION":"V3.1B"}):
            s=strategy.EMAHybridProStrategy()
            s.bind_v22_state("BTC",{})
            self.assertIsInstance(s._multi_engine_router,AdaptiveV31BRouter)
            self.assertEqual(THRESHOLDS,{"PULLBACK":55,"CROSS":60,"BREAKOUT":65})
