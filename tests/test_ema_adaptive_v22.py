"""Deterministic V2.2 strategy, state and execution-quality checks."""
import os
import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
from test_ema_adaptive_v2 import strategy, frame
from adaptive_v22 import AdaptiveV22Router, execution_quality
from adaptive_v2 import record_version


class V22Tests(unittest.TestCase):
    def setUp(self):
        self.s = strategy.EMAHybridProStrategy()
        self.r = AdaptiveV22Router(self.s)
        self.h, self.m = frame(), frame()
        self.m.attrs["symbol"]="BTC"
        self.r.smc._structure_bias=lambda _: "long"
        self.r.smc.build=lambda *_:None
        self.r.smc._pivots=lambda _: ([(1,100),(2,101)],[(1,99),(2,100)])
        self.r._hma=lambda s,n: pd.Series(np.linspace(100,101,len(s)) if n==16 else 99,index=s.index)
        self.ema_periods=[]
        def ema(s,n):
            self.ema_periods.append(n)
            return s-0.10+(pd.Series([-0.05]*(len(s)-2)+[0.05,0.05],index=s.index) if n==8 else 0)
        self.r._ema=ema
        self.r._adx_chop=lambda d,n=14:tuple(pd.Series(v,index=d.index) for v in (25,30,10,40,0.5))
        self.r._rsi=lambda s,n=14:pd.Series(np.linspace(45,60,len(s)),index=s.index)
        self.r._structural_signal=lambda m,side,reason:self.r._signal(
            side,float(m.close.iloc[-1]),float(m.close.iloc[-1])-0.85,
            float(m.close.iloc[-1])+1.428,"MA_CROSS",0.5,reason,m)

    def decide(self):
        sig=self.r.generate(self.h,self.m)
        return sig,self.s.last_engine_status

    def advance(self,n):
        # Preserve the same EMA wave (mock cross moved back with the candle index).
        self.m.index=self.m.index+pd.Timedelta(minutes=15*n)
        self.r._ema=lambda s,n: s-0.1+(pd.Series([-0.05]*(len(s)-2-self.offset)+[0.05]*(2+self.offset),index=s.index) if n==8 else 0)

    def test_ema8_13_confirmed_and_version(self):
        sig,status=self.decide()
        self.assertIsNotNone(sig)
        self.assertEqual(self.ema_periods,[8,13])
        self.assertEqual(sig.trigger,"MA_CROSS|V2.2|ENGINE_TP2")
        self.assertEqual(record_version({"trigger":sig.trigger}),"V2.2")
        self.assertGreaterEqual(status["score"],80)
        self.assertEqual(status["smc"],"CONFIRMED")

    def test_mandatory_adx_chop_di_rsi(self):
        for vals,key in [((20,30,10,40,.5),"ADX"),((25,30,10,58,.5),"CHOP"),((25,10,30,40,.5),"DI")]:
            self.r._adx_chop=lambda d,n=14:tuple(pd.Series(v,index=d.index) for v in vals)
            sig,s=self.decide()
            self.assertIsNone(sig)
            self.assertIn(key,s["quality_failed"])
        self.r._adx_chop=lambda d,n=14:tuple(pd.Series(v,index=d.index) for v in (25,30,10,40,.5))
        self.r._rsi=lambda s,n=14:pd.Series(np.linspace(60,45,len(s)),index=s.index)
        self.assertIn("RSI",self.decide()[1]["quality_failed"])

    def test_neutral_wait_confirmation(self):
        self.r.smc._structure_bias=lambda _:None
        sig,s=self.decide()
        self.assertIsNone(sig)
        self.assertEqual(s["arbitration"],"NEUTRAL_WAIT_CONFIRMATION")
        self.assertEqual(s["confirmation_bars"],0)
        self.r.smc._structure_bias=lambda _:"long"
        self.assertIsNone(self.decide()[0], "same candle cannot confirm")
        self.offset=1
        self.advance(1)
        sig,s=self.decide()
        self.assertIsNotNone(sig)
        self.assertEqual(s["arbitration"],"MA_TRIGGER_SMC_CONFIRMED")

    def test_expiry_and_no_rearm(self):
        self.r.smc._structure_bias=lambda _:None
        self.decide()
        self.offset=5
        self.advance(5)
        self.r.smc._structure_bias=lambda _:"long"
        self.r._pullback=lambda *_:True
        self.assertEqual(self.decide()[1]["arbitration"],"CONFIRMATION_EXPIRED")
        self.assertEqual(self.decide()[1]["arbitration"],"CONFIRMATION_EXPIRED")

    def test_consumed_wave_restart_and_symbols(self):
        _,s=self.decide()
        old={"consumed_wave":s["wave"]}
        self.r.states["BTC"]=old
        self.assertEqual(self.decide()[1]["arbitration"],"WAIT_MOMENTUM_RESET")
        self.m.attrs["symbol"]="SOL"
        self.assertIsNotNone(self.decide()[0])
        self.assertEqual(self.r.states["BTC"],old)

    def test_close_requires_new_cross(self):
        self.r.states["BTC"]={"last_close":{"side":"long","time_ms":int((self.m.index[-1]+pd.Timedelta(hours=1)).timestamp()*1000)}}
        self.assertEqual(self.decide()[1]["arbitration"],"WAIT_MOMENTUM_RESET")

    def test_monitor_does_not_change_pending(self):
        self.r.smc._structure_bias=lambda _:None
        self.r.status_text(self.h,self.m)
        self.assertEqual(self.r.states,{})

    def test_conflict(self):
        self.r.smc._structure_bias=lambda _:"short"
        self.assertEqual(self.decide()[1]["arbitration"],"CONFLICT_BLOCK")

    def test_execution_guard_both_directions(self):
        for stop,side in [(99.1,"long"),(100.9,"short")]:
            rr,why=execution_quality({"bid":99.99,"ask":100.01},100,stop,side,0.0006)
            self.assertEqual(why,"PASS")
            self.assertGreaterEqual(rr,1.0)
        self.assertEqual(execution_quality({"bid":99.99,"ask":100.01},100,99.65,"long",.0006)[1],"NET_RR_BLOCK")
        self.assertEqual(execution_quality({"bid":99.8,"ask":100.2},100,99.1,"long",.0006)[1],"SPREAD_BLOCK")
        self.assertEqual(execution_quality({"last":100},100,99.1,"long",.0006)[1],"SPREAD_UNAVAILABLE")

    def test_default_and_selectability(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(strategy.EMAHybridProStrategy().strategy_version,"V3.1B")
        with patch.dict(os.environ,{"EMA_STRATEGY_VERSION":"V2.2"}):
            s=strategy.EMAHybridProStrategy()
            s.bind_v22_state("BTC",{})
            self.assertIs(type(s._multi_engine_router),AdaptiveV22Router)
