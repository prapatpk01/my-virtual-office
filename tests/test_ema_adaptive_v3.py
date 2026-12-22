"""V3 strategy tests: fixture-only, no network or exchange credentials."""
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from test_ema_adaptive_v2 import strategy, frame
from adaptive_v3 import AdaptiveV3Router, volume_profile, volume_ok, regime
from adaptive_v2 import record_version, strategy_version
from monitoring_v221 import compact_decision, trend_health

class V3Tests(unittest.TestCase):
    def setUp(self):
        self.s=strategy.EMAHybridProStrategy()
        self.r=AdaptiveV3Router(self.s)
        self.h=frame()
        self.m=frame()
        self.m["volume"]=100.
        self.m.loc[self.m.index[-1],"volume"]=160.
        self.r._ema=lambda c,n: pd.Series(c+({21:.05,55:-.2,8:.08,13:-.04}[n]),index=c.index)
        self.r._adx_chop=lambda d,n=14: tuple(pd.Series(v,index=d.index) for v in (26,30,10,45,.6))
        self.r._cross_age=lambda *_:1
        self.r._pullback=lambda *_:False
        self.r.smc._pivots=lambda _: ([],[])
        self.r.smc._structure_bias=lambda _: "long"
        self.r._structural_signal=lambda d,side,why:self.r._signal(side,float(d.close.iloc[-1]),float(d.close.iloc[-1])-.9,float(d.close.iloc[-1])+1.512,"MA_CROSS",.6,why,d)
        self.r._volume_score=lambda *args:15

    def test_cross_candidate_no_smc_wait(self):
        sig,status=self.r._evaluate(self.h,self.m,{})
        self.assertIsNotNone(sig,status)
        self.assertEqual(status["trigger"],"CROSS")
        self.assertEqual(record_version({"trigger":sig.trigger}),"V3.0")
        self.assertEqual(sum(status["components"].values()),status["score"])
        self.assertIn("RVOL=",compact_decision(status))
        self.assertEqual(self.r._evaluate(self.h,self.m,{"consumed_event":status["event"]})[1]["arbitration"],"DUPLICATE_SETUP")

    def test_pullback_bypasses_cross(self):
        self.r._cross_age=lambda *_:None
        self.r._pullback=lambda *_:True
        sig,status=self.r._evaluate(self.h,self.m,{})
        self.assertEqual(status["trigger"],"PULLBACK")
        self.assertIsNotNone(sig,status)

    def test_breakout_continuation(self):
        self.r._cross_age=lambda *_:None
        i=self.m.index[-1]
        self.m.loc[i,["open","high","low","close"]]=[100.2,100.7,100.1,100.65]
        sig,status=self.r._evaluate(self.h,self.m,{})
        self.assertEqual(status["trigger"],"BREAKOUT")
        self.assertIsNotNone(sig,status)

    def test_invalid_volume_and_no_trigger(self):
        self.r._cross_age=lambda *_:None
        self.assertEqual(self.r._evaluate(self.h,self.m,{})[1]["arbitration"],"WAIT_TRIGGER")
        self.m.loc[self.m.index[-1],"volume"]=float("nan")
        self.assertFalse(volume_ok(self.m))
        self.assertEqual(self.r._evaluate(self.h,self.m,{})[1]["arbitration"],"DATA_NOT_READY")

    def test_sideway_and_profile(self):
        self.assertEqual(regime(12,65,.3,.1),"SIDEWAY")
        self.assertEqual(regime(20,55,.1,.01),"COMPRESSION")
        pr=volume_profile(self.m)
        self.assertLessEqual(pr["val"],pr["poc"])
        self.assertLessEqual(pr["poc"],pr["vah"])
        self.r._adx_chop=lambda d,n=14:tuple(pd.Series(v,index=d.index) for v in (12,30,10,65,.6))
        self.assertEqual(self.r._evaluate(self.h,self.m,{})[1]["arbitration"],"REGIME_SIDEWAY")

    def test_monitor_does_not_change_state(self):
        self.r.status_text(self.h,self.m)
        self.assertEqual(self.r.states,{})
        with patch.dict("os.environ",{"EMA_STRATEGY_VERSION":"V3.0"}):
            self.assertEqual(strategy_version(),"V3.0")
            s=strategy.EMAHybridProStrategy()
            s.bind_v22_state("BTC",{})
            self.assertIsInstance(s._multi_engine_router,AdaptiveV3Router)
        score,checks,_=trend_health(self.h,self.m,"long","V3.0")
        self.assertIn("ROC15M",checks)
        self.assertNotIn("RSI1H",checks)
        self.assertTrue(0<=score<=100)

    def test_short_mirror(self):
        h,m=self.h.copy(),self.m.copy()
        for d in (h,m):
            d[["open","close"]]=200-d[["open","close"]]
            high=200-d.low.copy()
            d.low=200-d.high
            d.high=high
        self.r._ema=lambda c,n:pd.Series(c-({21:.05,55:-.2,8:.08,13:-.04}[n]),index=c.index)
        self.r._adx_chop=lambda d,n=14:tuple(pd.Series(v,index=d.index) for v in (26,10,30,45,.6))
        self.r.smc._structure_bias=lambda _:"short"
        self.r._structural_signal=lambda d,side,why:self.r._signal(side,float(d.close.iloc[-1]),float(d.close.iloc[-1])+.9,float(d.close.iloc[-1])-1.512,"MA_CROSS",.6,why,d)
        sig,status=self.r._evaluate(h,m,{})
        self.assertIsNotNone(sig,status)
        self.assertEqual(status["direction"],"SHORT")
