import asyncio
import math
import time
import unittest
from unittest.mock import patch
from trading.strategies.sentinel_quant_strategy import (
    Bar, TF, QUANT_MODULES, SentinelQuantStrategy, aggregate30, closed,
    evaluate, net_rr, quality, risk_size, FEE, EXEC_RESERVE, expansion_target_profile, min_net_rr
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
        self.assertGreater(net_rr(100,98.5,103.75,"long",102.25,trim=.3),1.8)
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
        plan={"module":QUANT_MODULES[1],"side":"long","level":98.5,"atr":1.5,"kind":"breakout","ts":last,"target_tier":"MODERATE","target_r":1.8,"tp1_close_pct":.5}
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
        self.assertAlmostEqual(s.metadata["tp1_close_pct"],.5)
        self.assertAlmostEqual(s.metadata["rr_ratio"],1.8)
        self.assertEqual(s.metadata["target_tier"],"MODERATE")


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
    def test_adaptive_target_tiers_and_weighted_cost_gate(self):
        for tier,r,d in [
            ("MODERATE",1.8,dict(rvol=1.9,er=.6,atr_percentile=.8)),
            ("STRONG",2.0,dict(rvol=2.1,er=.4,atr_percentile=.6)),
            ("VERY_STRONG",2.2,dict(rvol=2.5,er=.5,atr_percentile=.75)),
        ]:
            self.assertEqual(expansion_target_profile(d),(tier,r))
            p=dict(module=QUANT_MODULES[1],entry=100,sl=98,tp=100+2*r,
                   tp1=103,tp1_close_pct=.5,side="long",atr=1)
            self.assertTrue(quality(p))
            p.update(side="short",sl=102,tp=100-2*r,tp1=97)
            self.assertTrue(quality(p))
        self.assertAlmostEqual(net_rr(100,98,104,"long",103,trim=.5),
                               (3.5-FEE*203.5-EXEC_RESERVE*100)/(2+FEE*198+EXEC_RESERVE*100))
        self.assertLess(net_rr(100,99.7,100.66,"long",100.45),min_net_rr(QUANT_MODULES[1]))
        self.assertEqual(min_net_rr(QUANT_MODULES[0]),1.3)

    def test_v21_trim_is_persisted_and_restored_without_retrim(self):
        with tempfile.TemporaryDirectory() as d:
            path=d+"/state.json"
            for side,sl,tp1,tp2,mark,locked in [
                ("long",98,103,104.4,103.01,100.3),
                ("short",102,97,95.6,96.99,99.7),
            ]:
                s=SignalState(path)
                s.open_paper_position("BTC",side,100,sl,"S",tp=tp2,tp1=tp1,amount=2,
                                      module=QUANT_MODULES[1],tp1_close_pct=.5,
                                      quant_version="QUANT2.1",target_tier="VERY_STRONG")
                s=SignalState(path);saved=s._paper_positions["BTC||S"]
                st=SentinelQuantStrategy("BTC");st.attach_existing_position(side,100,sl,tp2)
                st.restore_quant_position(saved)
                u=st.tick_open_position(mark)
                self.assertEqual(u.action,"partial_tp");self.assertEqual(u.close_pct,.5)
                self.assertAlmostEqual(u.new_sl,locked)
                s.record_paper_partial("BTC",mark,.5,"S",filled_amount=1,reason=u.reason,new_sl=u.new_sl)
                s=SignalState(path);saved=s._paper_positions["BTC||S"]
                self.assertEqual(saved["amount"],1)
                st.restore_quant_position(saved)
                self.assertEqual(st.tick_open_position(mark).action,"hold")
                outcome=s.record_outcome("BTC",side,100,tp2,locked,tp2,"take_profit","S",paper_mode=True)
                self.assertEqual(outcome["quant_version"],"QUANT2.1")
                self.assertEqual(outcome["tp1_close_pct"],.5)
                self.assertEqual(outcome["target_tier"],"VERY_STRONG")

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

class QuantV22Test(unittest.TestCase):
    def test_same_bar_data_recovery_recalculates(self):
        b=bars([100+2*math.sin(i*.5) for i in range(120)]+[97,97.6],TF)
        now=b[-1].timestamp+TF+2000
        end=(b[-1].timestamp+TF)//(4*TF)*(4*TF)
        h=bars([100+2*math.sin(i*1.8) for i in range(80)],4*TF,t=end-80*4*TF)
        st=SentinelQuantStrategy("BTC")
        with patch("trading.strategies.sentinel_quant_strategy.time.time",return_value=now/1000):
            asyncio.run(st.analyze(b,97.6,{"1h":h}))
            self.assertIsNotNone(st.quant_plan)
            self.assertEqual(asyncio.run(st.analyze(b,97.6,{})).metadata["hold_reason"],"STALE_OR_MISSING")
            self.assertIsNone(st.quant_bar)
            self.assertIsNone(st.quant_plan)
            asyncio.run(st.analyze(b,97.6,{"1h":h}))
            self.assertNotEqual(st.quant_diag["regime"],"WAIT_DATA")
            self.assertIsNotNone(st.quant_plan)

    def test_session_gap_policy_and_cost_blocks(self):
        from trading.strategies.sentinel_quant_strategy import quality_reason,limit_price_valid
        b=bars([100+2*math.sin(i*.5) for i in range(140)],TF)
        h=bars([100+2*math.sin(i*1.8) for i in range(80)],4*TF)
        past_gap=b[:-31]+b[-30:]
        self.assertEqual(evaluate(past_gap,h,symbol="BTC")[0]["reason"],"SESSION_GAP_WARMUP")
        self.assertNotEqual(evaluate(past_gap,h,symbol="XAU/USDT:USDT")[0]["reason"],"SESSION_GAP_WARMUP")
        self.assertEqual(evaluate(b[:-4]+b[-3:],h,symbol="CL")[0]["reason"],"SESSION_GAP_WARMUP")
        self.assertTrue(limit_price_valid(100,100,"long","CONFIRMED_RETEST"))
        self.assertTrue(limit_price_valid(100,100,"short","CONFIRMED_RETEST"))
        self.assertFalse(limit_price_valid(100.01,100,"long","CONFIRMED_RETEST"))
        self.assertFalse(limit_price_valid(99.99,100,"short","CONFIRMED_RETEST"))
        self.assertFalse(limit_price_valid(100,100,"long","OBSERVED_LIMIT_TOUCH"))
        p=dict(module="VOLATILITY_EXPANSION",entry=100,sl=99.7,tp=100.66,tp1=100.45,side="long",atr=1)
        self.assertEqual(quality_reason(p),"NET_RR_BLOCK")

    def test_replay_is_closed_only_and_counts_equal(self):
        from trading.quant_setup_replay import compare_setups
        b=bars([100+2*math.sin(i*.5) for i in range(320)],TF)
        end=b[-1].timestamp+TF
        h=bars([100+2*math.sin(i*1.8) for i in range(100)],4*TF,t=end//(4*TF)*(4*TF)-100*4*TF)
        res=compare_setups(b,h,"BTC",end+2000)
        self.assertGreater(res["closed_bars"],0)
        self.assertLessEqual(res["closed_bars"],96)
        self.assertEqual(sum(res["counts"]["V2.1"].values()),res["closed_bars"])
        self.assertEqual(sum(res["counts"]["V2.2"].values()),res["closed_bars"])

    def test_shock_threshold_blocks_extreme(self):
        h=bars([100+2*math.sin(i*1.8) for i in range(80)],4*TF)
        b=bars([100+2*math.sin(i*.6) for i in range(100)]+[100+.1*math.sin(i) for i in range(20)]+[105],TF,[100]*120+[400])
        d,p=evaluate(b,h)
        self.assertEqual(d["regime"],"SHOCK")
        self.assertIsNone(p)
