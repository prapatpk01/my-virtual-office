"""Offline strategy/regression tests. No credentials or network required."""
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"hma_bot"), str(ROOT/"ema_hybrid_bot")]
from adaptive_v2 import AdaptiveV2Router, paper_required, quote_ok, record_version, risk_ok, strategy_version
from multi_engine import MultiEngineRouter

spec = importlib.util.spec_from_file_location("_ema_test_strategy_v2", ROOT/"ema_hybrid_bot/strategy.py")
strategy = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = strategy
spec.loader.exec_module(strategy)


def frame():
    i = pd.date_range("2026-01-01", periods=100, freq="15min", tz="UTC")
    c = 100 + np.sin(np.arange(100)*0.5)*0.15
    return pd.DataFrame(dict(open=c-0.1, high=c+0.25, low=c-0.4, close=c), index=i)


class V2Tests(unittest.TestCase):
    def setUp(self):
        self.m15 = frame()
        self.h1 = frame()
        self.strategy = strategy.EMAHybridProStrategy()
        self.router = AdaptiveV2Router(self.strategy)
        self.router.smc._structure_bias = lambda _: "long"
        self.router.smc.build = lambda *_: None
        self.router.smc._pivots = lambda _: ([(1,100),(2,101)],[(1,99),(2,100)])
        self.router._hma = lambda s,n: pd.Series(101 if n==16 else 99,index=s.index)
        self.router._ema = lambda s,n: pd.Series(s + (0.05 if n==5 else 0), index=s.index)
        self.router._cross_age = lambda *_: 1
        self.router._pullback = lambda *_: False
        self.router._adx_chop = lambda d,n=14: tuple(pd.Series(v,index=d.index) for v in (25,30,10,40,0.5))
        self.router._rsi = lambda s,n=14: pd.Series(np.linspace(45,60,len(s)),index=s.index)
        self.router._structural_signal = lambda m,side,reason: self.router._signal(
            side, float(m.close.iloc[-1]), float(m.close.iloc[-1])-0.5,
            float(m.close.iloc[-1])+0.84, "MA_CROSS", 0.5, reason,m)

    def decision(self):
        sig = self.router.generate(self.h1,self.m15)
        return sig,self.strategy.last_engine_status

    def test_confirmed_signal_geometry(self):
        sig,s = self.decision()
        self.assertIsNotNone(sig)
        self.assertEqual(s["smc"],"CONFIRMED")
        self.assertEqual(s["threshold"],60)
        self.assertGreaterEqual(s["score"],60)
        self.assertLessEqual(s["score"],100)
        self.assertEqual(sum(s["components"].values()),s["score"])
        self.assertAlmostEqual((sig.take_profit-sig.entry_price)/(sig.entry_price-sig.stop_loss),1.68)
        self.assertEqual(sig.trigger,"MA_CROSS|V2|ENGINE_TP2")
        self.assertEqual(sig.atr15,0.5)

    def test_neutral_threshold(self):
        self.router.smc._structure_bias=lambda _:None
        sig,s=self.decision()
        self.assertIsNotNone(sig)
        self.assertEqual(s["threshold"],70)
        self.assertEqual(s["smc"],"NEUTRAL")

    def test_neutral_low_score_wait(self):
        self.router.smc._structure_bias=lambda _:None
        self.router._adx_chop=lambda d,n=14:tuple(pd.Series(v,index=d.index) for v in (10,5,30,65,0.5))
        self.router._rsi=lambda s,n=14:pd.Series(np.linspace(70,40,len(s)),index=s.index)
        sig,s=self.decision()
        self.assertIsNone(sig)
        self.assertEqual(s["arbitration"],"WAIT_SCORE")

    def test_opposing_structure_veto(self):
        self.router.smc._structure_bias=lambda _:"short"
        sig,s=self.decision()
        self.assertIsNone(sig)
        self.assertEqual(s["arbitration"],"CONFLICT_BLOCK")

    def test_unavailable_smc_wait(self):
        self.router.smc._pivots=lambda _:([],[])
        sig,s=self.decision()
        self.assertIsNone(sig)
        self.assertEqual(s["arbitration"],"SMC_UNAVAILABLE")

    def test_smc_exception_wait(self):
        self.router.smc.build=lambda *_:(_ for _ in ()).throw(RuntimeError())
        self.assertEqual(self.decision()[1]["arbitration"],"SMC_UNAVAILABLE")

    def test_data_not_ready(self):
        self.h1=self.h1.iloc[:5]
        self.assertEqual(self.decision()[1]["arbitration"],"DATA_NOT_READY")

    def test_no_trigger(self):
        self.router._cross_age=lambda *_:None
        self.assertEqual(self.decision()[1]["arbitration"],"WAIT_FRESH_TRIGGER")

    def test_pullback_trigger(self):
        self.router._cross_age=lambda *_:None
        self.router._pullback=lambda *_:True
        sig,s=self.decision()
        self.assertIsNotNone(sig)
        self.assertEqual(s["trigger"],"PULLBACK_REJECTION")

    def test_anti_chase(self):
        self.router._ema=lambda s,n: s-1
        self.assertEqual(self.decision()[1]["arbitration"],"ANTI_CHASE")

    def test_oversize_candle(self):
        self.m15.loc[self.m15.index[-1],"high"]+=1
        self.assertEqual(self.decision()[1]["arbitration"],"OVERSIZE_CANDLE")

    def test_structural_sl_block(self):
        self.router._structural_signal=lambda *_:None
        self.assertEqual(self.decision()[1]["arbitration"],"STRUCTURAL_SL_BLOCK")

    def test_short_signal(self):
        self.router._hma=lambda s,n:pd.Series(99 if n==16 else 101,index=s.index)
        self.router.smc._structure_bias=lambda _:"short"
        self.router._structural_signal=lambda m,side,reason:self.router._signal(
            side,float(m.close.iloc[-1]),float(m.close.iloc[-1])+0.5,
            float(m.close.iloc[-1])-0.84,"MA_CROSS",0.5,reason,m)
        sig,s=self.decision()
        self.assertIsNotNone(sig)
        self.assertEqual(s["direction"],"SHORT")
        self.assertAlmostEqual((sig.entry_price-sig.take_profit)/(sig.stop_loss-sig.entry_price),1.68)

    def test_real_cross_age(self):
        f=AdaptiveV2Router._cross_age
        slow=pd.Series([0]*6)
        for values,expected in [([-1,-1,-1,-1,-1,1],1),([-1,-1,-1,1,1,1],3),([-1,-1,1,1,1,1],None),([1,1,1,1,1,-1],None)]:
            self.assertEqual(f(pd.Series(values),slow,"long"),expected)
            self.assertEqual(f(-pd.Series(values),slow,"short"),expected)

    def test_risk_bounds_and_quote(self):
        self.assertTrue(risk_ok(100,99.65,0.5,"long"))
        self.assertTrue(risk_ok(100,101,0.5,"short"))
        self.assertFalse(risk_ok(100,99.8,0.5,"long"))
        self.assertFalse(risk_ok(100,98.99,1,"long"))
        self.assertFalse(risk_ok(100,99.1,0.4,"long"))
        self.assertFalse(risk_ok(100,float("nan"),1,"long"))
        self.assertFalse(quote_ok(100.5,100,100,0.5,99.5,"long"))
        self.assertTrue(quote_ok(100,100,100,0.5,99.5,"long"))

    def test_version_and_paper_guard(self):
        for value in ("false","", "oops"):
            with patch.dict(os.environ,{"PAPER_TRADING":value}):
                with self.assertRaisesRegex(RuntimeError,"PAPER_TRADING"):
                    paper_required()
        with patch.dict(os.environ,{"PAPER_TRADING":"true","EMA_STRATEGY_VERSION":"V1"}):
            paper_required()
            s=strategy.EMAHybridProStrategy()
            s.entry_status(None,None,None,None)
            self.assertIs(type(s._multi_engine_router),MultiEngineRouter)
        with patch.dict(os.environ,{"EMA_STRATEGY_VERSION":"V2"}):
            s=strategy.EMAHybridProStrategy()
            s.entry_status(None,None,None,None)
            self.assertIs(type(s._multi_engine_router),AdaptiveV2Router)
        self.assertEqual(record_version({"trigger":"MA_CROSS|V2|ENGINE_TP2"}),"V2")
        self.assertEqual(record_version({"trigger":"MA_CROSS|ENGINE_TP2"}),"V1")
        self.assertEqual(record_version({"trigger":"RESTART_RECOVERY"}),"LEGACY/UNKNOWN")


if __name__ == "__main__":
    unittest.main()
