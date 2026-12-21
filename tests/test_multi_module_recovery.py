import math
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

from trading.strategies.independent_multi_strategy import (
    Arbiter, TrendStrategyModule, RangeStrategyModule, BreakoutStrategyModule,
    SMCICTStrategyModule, IndependentMultiStrategy, self_rsi,
)
from trading.signal_state import SignalState
from trading.paper_recovery_audit import EVIDENCE, repair_audited_paper_ledger, prepare_recovery
from trading.sentinel_stats import exit_kind, module_name

@dataclass
class Bar:
    timestamp:int
    open:float
    high:float
    low:float
    close:float
    volume:float=100.

def bars(n, step=300000,start=0,p=100.):
    return [Bar(start+i*step,p,p+.1,p-.1,p) for i in range(n)]

def setbar(a,i,o,h,l,c,v=100):
    a[i]=Bar(a[i].timestamp,o,h,l,c,v)

def range_ctx():
    c15=bars(45,900000,p=101.)
    # 32-bar range 100..102, last four include raid then CHOCH.
    setbar(c15,12,101,102,100,101)
    for i in range(38,45):
        setbar(c15,i,100.15,100.25,100.05,100.15)
    setbar(c15,41,100.1,100.18,99.8,100.12)
    setbar(c15,42,100.12,100.36,100.1,100.34)
    c5=bars(45,300000,start=c15[-1].timestamp+900000-45*300000,p=100.32)
    setbar(c5,-3,100.4,100.49,100.37,100.47)
    setbar(c5,-2,100.47,100.5,100.43,100.48)
    setbar(c5,-1,100.43,100.55,100.40,100.52)
    return dict(c15=c15,c5=c5,h1=bars(45,3600000),price=100.52,atr15=.45,atr5=.3)

def breakout_ctx():
    c15=bars(48,900000)
    setbar(c15,-3,100,100.55,99.98,100.45)
    setbar(c15,-2,100.45,100.51,100.2,100.40)
    setbar(c15,-1,100.40,100.48,100.20,100.35)
    c5=bars(42,300000,start=c15[-1].timestamp+900000-42*300000,p=100.16)
    setbar(c5,-4,100.11,100.21,100.09,100.18)
    setbar(c5,-3,100.16,100.22,100.14,100.19)
    setbar(c5,-2,100.19,100.23,100.17,100.21)
    setbar(c5,-1,100.21,100.43,100.20,100.40,150)
    return dict(c15=c15,c5=c5,h1=bars(45,3600000),price=100.4,atr15=.5,atr5=.5)

def smc_ctx():
    c5=bars(40,p=100.)
    # Gap on sweep, displacement next bar, fresh first retest at end.
    setbar(c5,-7,100,100.2,99.85,100.1)
    setbar(c5,-6,100.1,100.25,99.99,100.12)
    setbar(c5,-5,99.85,99.88,99.6,99.84)
    # Sweep earlier low from prior bars, then sell-side low reclaimed.
    setbar(c5,-4,99.84,99.95,99.5,99.87)
    setbar(c5,-3,99.87,100.65,99.86,100.60)
    setbar(c5,-2,100.60,100.67,100.05,100.20)
    setbar(c5,-1,99.96,100.35,99.9,100.32)
    return dict(c5=c5,c15=bars(45,900000),h1=bars(45,3600000),price=100.32,atr5=.6,atr15=1.)

def trend_ctx():
    h1=bars(45,3600000)
    for i in range(45):
        p=95+i*.12+(.15 if i%3==0 else -.15 if i%3==1 else 0)
        setbar(h1,i,p-.02,p+.3,p-.3,p)
    for i in range(42,45):
        p=100+(i-42)*.25
        setbar(h1,i,p-.1,p+.3,p-.3,p)
    c15=bars(45,900000)
    for i in range(45):
        p=99+.024*i
        setbar(c15,i,p-.01,p+.1,p-.1,p)
    c5=bars(45)
    setbar(c5,-1,99.98,100.15,99.95,100.12)
    return dict(h1=h1,c15=c15,c5=c5,atr5=.5,atr15=.5,price=100.12,structure15={"direction":"long"})

class ModulesAndRecovery(unittest.TestCase):
    def test_all_modules_long_and_short_actual_candidates(self):
        for cls,make in ((TrendStrategyModule,trend_ctx),(RangeStrategyModule,range_ctx),
                         (BreakoutStrategyModule,breakout_ctx),(SMCICTStrategyModule,smc_ctx)):
            ctx=make()
            for direction in ("long","short"):
                if direction=="short":
                    for k in ("h1","c15","c5"):
                        for b in ctx[k]:
                            b.open,b.high,b.low,b.close=200-b.open,200-b.low,200-b.high,200-b.close
                    ctx["price"]=200-ctx["price"]
                    ctx["structure15"]={"direction":"short"}
                m=cls()
                candidate=m.evaluate(ctx)
                self.assertIsNotNone(candidate,(cls.__name__,direction,m.last_diagnostic))
                self.assertEqual(candidate["direction"],direction)
                chosen,_=Arbiter().choose([candidate])
                self.assertIsNotNone(chosen)
    def test_each_module_can_win_alone(self):
        for module,conf in (("TREND",.70),("RANGE",.78),("BREAKOUT",.75),("SMC_ICT",.82)):
            for regime in ("TREND","RANGE","EXPANSION","NEUTRAL"):
                selected,_=Arbiter().choose([dict(module=module,direction="long",confidence=conf,rr=2.)],regime)
                self.assertEqual(selected["module"],module)
    def test_range_positive_and_time_order(self):
        c=range_ctx();m=RangeStrategyModule();x=m.evaluate(c)
        self.assertIsNotNone(x,m.last_diagnostic)
        self.assertEqual(x["module"],"RANGE")
        self.assertLess(x["stop_loss"],99.8)
        for b in c["c5"]: b.timestamp-=900000*3
        self.assertIsNone(m.evaluate(c))
    def test_breakout_positive_and_time_order(self):
        c=breakout_ctx();m=BreakoutStrategyModule();x=m.evaluate(c)
        self.assertIsNotNone(x,m.last_diagnostic)
        self.assertEqual(x["direction"],"long")
        for b in c["c5"]: b.timestamp-=900000*5
        self.assertIsNone(m.evaluate(c))
    def test_smc_positive_and_stale_rejected(self):
        c=smc_ctx();m=SMCICTStrategyModule();x=m.evaluate(c)
        self.assertIsNotNone(x,m.last_diagnostic)
        self.assertEqual(x["module"],"SMC_ICT")
        # Touch the flipped gap before current bar: no first retest left.
        c["c5"][-2].low=99.82
        self.assertIsNone(m.evaluate(c))
    def test_flat_rsi(self):
        self.assertEqual(self_rsi([100]*40)[-1],50)
        self.assertEqual(self_rsi(list(range(40)))[-1],100)
    def test_recovery_keeps_tp1_and_locked_sl(self):
        with tempfile.TemporaryDirectory() as t:
            path=str(Path(t)/"journal.json")
            s=SignalState(path)
            s.open_paper_position("BTC","short",100,105,"S",amount=2,tp1=95,tp=90)
            s.record_paper_partial("BTC",95,.5,"S",filled_amount=1,reason="TP1",new_sl=99.25)
            saved=SignalState(path)._paper_positions["BTC||S"]
            strat=IndependentMultiStrategy("BTC")
            prepare_recovery(saved,strat)
            strat.attach_existing_position("short",100,saved["sl"],saved["tp"])
            strat._initial_risk=saved["risk_price"]
            strat._tp1_done=saved["tp1_hit"]
            self.assertEqual(saved["amount"],1)
            self.assertEqual(saved["sl"],99.25)
            self.assertNotEqual(strat.tick_open_position(94).action,"partial_tp")
    def test_audit_identity_guard_and_idempotence(self):
        with tempfile.TemporaryDirectory() as t:
            s=SignalState(str(Path(t)/"journal.json"))
            e=next(x for x in EVIDENCE if x["closed"] is None and len(x["partial"])==3)
            key=s._paper_key(e["symbol"],e["strategy"])
            s._paper_positions[key]=dict(side=e["side"],entry=e["entry"],ts=e["opened"],init_amount=.02,amount=.0025,realized=2.,paper_mode=True,sl=e["sl"],tp=e["tp2"])
            self.assertEqual(repair_audited_paper_ledger(s),(0,1))
            pp=s._paper_positions[key]
            self.assertEqual(pp["amount"],.004409)
            self.assertTrue(pp["tp1_hit"])
            self.assertAlmostEqual(pp["sl"],45323.43797335,places=6)
            self.assertIn("legacy_original",pp)
            cash=s.paper_balance
            self.assertEqual(repair_audited_paper_ledger(s),(0,0))
            self.assertEqual(s.paper_balance,cash)
    def test_audit_closed_and_labels(self):
        with tempfile.TemporaryDirectory() as t:
            s=SignalState(str(Path(t)/"journal.json"))
            e=next(x for x in EVIDENCE if x["closed"] and x["partial"])
            s._outcomes=[dict(symbol=e["symbol"],strategy=e["strategy"],side=e["side"],entry=e["entry"],exit=e["entry"],sl=e["entry"],reason="stop_loss",pnl_usd=999,ts=e["closed"])]
            self.assertEqual(repair_audited_paper_ledger(s),(1,0))
            o=s._outcomes[0]
            self.assertEqual(module_name(o),"TREND")
            self.assertEqual(exit_kind(o),"locked_sl")
            self.assertNotEqual(o["pnl_usd"],999)
            self.assertEqual(o["legacy_original"]["pnl_usd"],999)
            self.assertEqual(repair_audited_paper_ledger(s),(0,0))

if __name__=="__main__":
    unittest.main()
