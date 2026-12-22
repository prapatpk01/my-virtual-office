import asyncio
import math
import time
import unittest
from unittest.mock import patch
from trading.strategies.sentinel_quant_strategy import (
    Bar, TF, QUANT_MODULES, SentinelQuantStrategy, aggregate30, closed,
    evaluate, net_rr, quality, risk_size, FEE, EXEC_RESERVE
)
from trading.strategies.base import SignalType
from trading.paper_recovery_audit import prepare_recovery
from trading.sentinel_stats import module_name, apply_paper_stats_window
from trading.signal_state import SignalState
import tempfile

T=1800000000000
def bars(cl,tf,vol=None,t=T):
    return [Bar(t+i*tf,x-.02,x+.08,x-.08,x,vol[i] if vol is not None else 100) for i,x in enumerate(cl)]

def mirror(b):
    return [Bar(x.timestamp,200-x.open,200-x.low,200-x.high,200-x.close,x.volume) for x in b]

class QuantTest(unittest.TestCase):
    def setUp(self):
        self.h=bars([100+2*math.sin(i*1.8) for i in range(80)],4*TF)
        self.b=bars([100+2*math.sin(i*.5) for i in range(120)]+[97,97.6],TF)
    def test_mean_reversion_long_short_real_logic(self):
        d,p=evaluate(self.b,self.h)
        self.assertEqual(p["module"],QUANT_MODULES[0]);self.assertEqual(p["side"],"long")
        # Mirror candle bodies with price axis; equivalent short setup.
        d,p=evaluate(mirror(self.b),mirror(self.h))
        self.assertEqual(p["side"],"short");self.assertIsNone(p["tp1"])
    def test_expansion_requires_compression_and_volume(self):
        cl=[100+2*math.sin(i*.6) for i in range(100)]+[100+.1*math.sin(i) for i in range(20)]+[100.25]
        b=bars(cl,TF,[100]*120+[300])
        d,p=evaluate(b,self.h)
        self.assertEqual(p["kind"],"breakout")
        self.assertEqual(p["side"],"long")
        d,p=evaluate(bars(cl,TF),self.h)
        self.assertIsNone(p)
    def test_shock_and_directional_no_fade(self):
        b=bars([x.close for x in self.b[:-1]]+[85],TF)
        self.assertEqual(evaluate(b,self.h)[0]["regime"],"SHOCK")
        h=bars([100+i*.1 for i in range(80)],4*TF)
        self.assertIsNone(evaluate(self.b,h)[1])
    def test_missing_gap_and_unclosed(self):
        b=self.b[:-4]+self.b[-3:]
        self.assertEqual(evaluate(b,self.h)[0]["reason"],"SESSION_GAP_WARMUP")
        self.assertEqual(len(closed(self.b,TF,self.b[-1].timestamp+TF-1)),len(self.b)-1)
        self.assertEqual(len(aggregate30([self.b[0],self.b[2]])),0)
    def test_costs_and_risk_cap(self):
        self.assertLess(net_rr(100,99.8,100.4,"long"),1.5)
        self.assertGreater(net_rr(100,98.5,103.75,"long",102.25),1.8)
        a=risk_size(100,99,200,200,20)
        self.assertLessEqual(a*(1+FEE*199+EXEC_RESERVE*100),1.000000001)
        self.assertLessEqual(a*100/20,20)
    def test_limit_wait_and_frozen_target(self):
        st=SentinelQuantStrategy("BTC")
        b=self.b; now=b[-1].timestamp+TF+2000
        h=[Bar((b[-1].timestamp+TF)//(4*TF)*(4*TF)-(len(self.h)-i)*4*TF,x.open,x.high,x.low,x.close,x.volume) for i,x in enumerate(self.h)]
        with patch("trading.strategies.sentinel_quant_strategy.time.time",return_value=now/1000):
            s=asyncio.run(st.analyze(b,97.6,{"1h":h}))
        self.assertEqual(s.type,SignalType.HOLD)
        target=st.quant_plan["tp"]
        with patch("trading.strategies.sentinel_quant_strategy.time.time",return_value=(now+3000)/1000):
            s=asyncio.run(st.analyze(b,97.57,{"1h":h}))
        self.assertEqual(s.type,SignalType.BUY)
        self.assertEqual(s.metadata["take_profit"],target)
        st.cancel_pending_entry()
        self.assertIsNone(st._open_position)
    def test_expansion_retest_waits_then_limit(self):
        st=SentinelQuantStrategy("BTC")
        b=self.b
        last=b[-1].timestamp
        now=last+TF+2000
        h=[Bar((last+TF)//(4*TF)*(4*TF)-(len(self.h)-i)*4*TF,x.open,x.high,x.low,x.close,x.volume) for i,x in enumerate(self.h)]
        diag={"regime":"EXPANSION","reason":"BREAKOUT_WAIT_RETEST"}
        plan={"module":QUANT_MODULES[1],"side":"long","level":98.5,"atr":1.5,"kind":"breakout","ts":last}
        with patch("trading.strategies.sentinel_quant_strategy.evaluate",return_value=(diag,plan)), patch("trading.strategies.sentinel_quant_strategy.time.time",return_value=now/1000):
            self.assertEqual(asyncio.run(st.analyze(b,99,{"1h":h})).type,SignalType.HOLD)
        b=b+[Bar(last+TF,98.8,100.1,98.5,100,100)]
        now+=TF
        # Use aligned 1H series for the new completed 15m.
        h=[Bar((b[-1].timestamp+TF)//(4*TF)*(4*TF)-(len(self.h)-i)*4*TF,x.open,x.high,x.low,x.close,x.volume) for i,x in enumerate(self.h)]
        with patch("trading.strategies.sentinel_quant_strategy.evaluate",return_value=({"regime":"DIRECTIONAL"},None)), patch("trading.strategies.sentinel_quant_strategy.time.time",return_value=now/1000):
            self.assertEqual(asyncio.run(st.analyze(b,100,{"1h":h})).type,SignalType.HOLD)
        self.assertEqual(st.quant_plan["kind"],"limit")
        with patch("trading.strategies.sentinel_quant_strategy.time.time",return_value=(now+3000)/1000):
            s=asyncio.run(st.analyze(b,99.97,{"1h":h}))
        self.assertEqual(s.type,SignalType.BUY)
        self.assertAlmostEqual(s.metadata["tp1_close_pct"],.3)

    def test_legacy_partial_and_quant_recovery(self):
        st=SentinelQuantStrategy("BTC")
        st.attach_existing_position("long",100,98,104)
        self.assertEqual(st.tick_open_position(102.1).close_pct,.5)
        st.attach_existing_position("long",100,98.5,103.75)
        saved={"module":QUANT_MODULES[1],"ts":time.time()*1000,"sl":98.5,"tp1":102.25,"risk_price":1.5,"tp1_hit":False}
        st.restore_quant_position(saved)
        u=st.tick_open_position(102.3)
        self.assertEqual(u.action,"partial_tp");self.assertEqual(u.close_pct,.3)
        saved.update(sl=100.225,tp1_hit=True)
        self.assertFalse(prepare_recovery(saved,st))
        st.restore_quant_position(saved)
        self.assertEqual(st.tick_open_position(102.3).action,"hold")
    def test_mean_exit_no_partial(self):
        st=SentinelQuantStrategy("BTC")
        st.attach_existing_position("short",100,101,97)
        st.restore_quant_position({"module":QUANT_MODULES[0],"ts":time.time()*1000,"sl":101,"risk_price":1,"tp1_hit":False})
        self.assertEqual(st.tick_open_position(98).action,"hold")
        st.quant_opened-=13*TF
        self.assertEqual(st.tick_open_position(98).reason,"QUANT_TIME_EXIT")
    def test_fee_ledger_separates_legacy(self):
        with tempfile.TemporaryDirectory() as d:
            s=SignalState(d+"/state.json")
            s.open_paper_position("BTC","long",100,99,"S",tp=102,amount=1,leverage=20,module=QUANT_MODULES[0],paper_fee_rate=.0006)
            o=s.record_outcome(symbol="BTC",side="long",entry=100,exit_price=102,sl=99,tp=102,reason="take_profit",strategy="S",paper_mode=True)
            self.assertAlmostEqual(o["pnl_usd"],1.88)
            self.assertEqual(module_name(o),QUANT_MODULES[0])
            snap=apply_paper_stats_window({"_ledger":[o,dict(o,module="TREND")],"_fired":[]})
            self.assertEqual(snap["quant_only"]["trades"],1)

if __name__=="__main__": unittest.main()
