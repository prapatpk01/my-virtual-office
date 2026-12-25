import asyncio
import random
import time
import unittest
from unittest.mock import patch

from trading.strategies.sentinel_quant_strategy import Bar, TF, QUANT_MODULES
from trading.strategies.sentinel_structure_strategy import (
    V3_MODULES, MIN_NET_RR, SentinelStructureStrategy, evaluate, volume_profile, arbitrate, pivots, active_prior_watch
)
from trading.strategies.base import SignalType
from trading.paper_recovery_audit import prepare_recovery
from trading.sentinel_stats import apply_paper_stats_window


def sample():
    rng=random.Random(28)
    b=[]; p=100
    for i in range(1830):
        trend=.005 if (i//160)%3==0 else -.004 if (i//160)%3==1 else 0
        o=p;p=o*(1+trend+rng.gauss(0,.004))
        b.append(Bar(i*TF,o,max(o,p)*(1+rng.random()*.003),min(o,p)*(1-rng.random()*.003),p,100+rng.random()*80))
    h=[Bar(i*TF,b[i].open,max(z.high for z in b[i:i+4]),min(z.low for z in b[i:i+4]),b[i+3].close,sum(z.volume for z in b[i:i+4])) for i in range(0,len(b)-3,4)]
    return b,h


class V3Tests(unittest.TestCase):
    def test_three_modules_both_directions_real_indicators(self):
        b,h=sample()
        for module,side,i in ((V3_MODULES[0],"long",358),(V3_MODULES[0],"short",394),
                              (V3_MODULES[1],"long",345),(V3_MODULES[1],"short",292),
                              (V3_MODULES[2],"long",367),(V3_MODULES[2],"short",1821)):
            with self.subTest(module=module,side=side):
                d,p=evaluate(b[max(0,i-299):i+1],h[:(i+1)//4][-100:])
                self.assertEqual(d["modules"][module],side.upper())
                self.assertIn(p["module"],V3_MODULES)
                self.assertEqual(p["side"],side)
                self.assertGreaterEqual(p["net_rr"],MIN_NET_RR)
                self.assertGreater((p["entry"]-p["sl"])*(1 if side=="long" else -1),0)
    def test_pass_single_neutral_other_engines_and_same_direction(self):
        a={"side":"long","score":.74,"net_rr":1.6}
        b={"side":"long","score":.81,"net_rr":1.3}
        self.assertEqual(arbitrate([a], "short"), (a,"PASS"))
        self.assertEqual(arbitrate([a,b], "neutral"), (b,"PASS"))
        self.assertEqual(arbitrate([]), (None,"WAIT_SETUP"))
        # An invalid opposing setup is not a veto.
        self.assertEqual(arbitrate([a,{"side":"short","score":.99,"net_rr":1.0}], "short"),(a,"PASS"))

    def test_soft_veto_quality_or_reward_edge_matches_hourly_context(self):
        long={"side":"long","score":.83,"net_rr":1.40}
        short={"side":"short","score":.74,"net_rr":1.49}
        self.assertEqual(arbitrate([long,short],"long"),(long,"SOFT_VETO"))
        self.assertEqual(arbitrate([long,short],"short"),(None,"HARD_VETO"))
        # Reverse direction has identical behavior.
        short2={"side":"short","score":.80,"net_rr":1.60}
        long2={"side":"long","score":.76,"net_rr":1.30}
        self.assertEqual(arbitrate([short2,long2],"short"),(short2,"SOFT_VETO"))

    def test_hard_veto_close_scores_neutral_or_net_rr_inferiority(self):
        long={"side":"long","score":.80,"net_rr":1.4}
        short={"side":"short","score":.78,"net_rr":1.4}
        for htf in ("long","short","neutral"):
            self.assertEqual(arbitrate([long,short],htf),(None,"HARD_VETO"))
        long.update(score=.85,net_rr=1.2); short.update(score=.72,net_rr=1.5)
        self.assertEqual(arbitrate([long,short],"long"),(None,"HARD_VETO"))
        long.update(net_rr=1.5)
        self.assertEqual(arbitrate([long,short],"neutral"),(None,"HARD_VETO"))
        # Duplicating the opposite direction doesn't turn it into a majority vote.
        self.assertEqual(arbitrate([long,short,dict(short)],"long"),(long,"SOFT_VETO"))

    def test_hard_veto_never_reuses_old_setup_waits_closed_bar(self):
        b,h=sample();i=345
        b=b[:i+2];h=h[:(i+2)//4]
        initial=b[:-1]; hi=h[:(i+1)//4]
        now=initial[-1].timestamp+TF+2000
        st=SentinelStructureStrategy("BTC")
        with patch("trading.strategies.sentinel_structure_strategy.evaluate",
                   return_value=({"regime":"LONG","veto":"HARD_VETO","reason":"HARD_VETO_WAIT_NEXT_BAR"},None)) as ev:
            with patch("trading.strategies.sentinel_structure_strategy.time.time",return_value=now/1000):
                self.assertEqual(asyncio.run(st.analyze(initial,initial[-1].close,{"1h":hi})).metadata["hold_reason"],"HARD_VETO_WAIT_NEXT_BAR")
            with patch("trading.strategies.sentinel_structure_strategy.time.time",return_value=(now+3000)/1000):
                self.assertEqual(asyncio.run(st.analyze(initial,initial[-1].close,{"1h":hi})).type,SignalType.HOLD)
            self.assertEqual(ev.call_count,1)
            self.assertIsNone(st.quant_plan)
        # A new closed bar is re-evaluated, not delayed by an arbitrary timer.
        with patch("trading.strategies.sentinel_structure_strategy.evaluate",
                   return_value=({"regime":"LONG","reason":"WAIT_SETUP","veto":"WAIT_SETUP"},None)) as ev:
            with patch("trading.strategies.sentinel_structure_strategy.time.time",return_value=(now+TF)/1000):
                self.assertEqual(asyncio.run(st.analyze(b,b[-1].close*1.002,{"1h":h})).type,SignalType.HOLD)
            self.assertEqual(ev.call_count,1)
            self.assertIsNone(st.quant_plan)

    def test_pending_opposite_watch_is_valid_for_one_bar_and_never_executable(self):
        b,h=sample()
        i=367; bar=b[i]
        prior=dict(side="short",module=V3_MODULES[0],score=.74,net_rr=1.4,kind="limit",
                   ts=bar.timestamp-TF,sl=bar.high+1,tp=bar.low-1)
        d,p=evaluate(b[max(0,i-299):i+1],h[:(i+1)//4][-100:],prior_plan=prior)
        self.assertEqual(d["veto"],"SOFT_VETO")
        self.assertTrue(d["veto_candidates"]["short"]["watch"])
        self.assertEqual(p["side"],"long")
        self.assertFalse(p.get("veto_watch",False))
        prior.update(ts=bar.timestamp-2*TF)
        self.assertIsNone(active_prior_watch(prior,bar))
        prior.update(ts=bar.timestamp-TF,sl=bar.high)
        self.assertIsNone(active_prior_watch(prior,bar))
        # If the old watch has the stronger aligned context, wait rather than
        # resurrecting its expired executable plan.
        i=345; bar=b[i]
        prior.update(ts=bar.timestamp-TF,sl=bar.high+1,tp=bar.low-1,score=.88,net_rr=1.6)
        d,p=evaluate(b[max(0,i-299):i+1],h[:(i+1)//4][-100:],prior_plan=prior)
        self.assertEqual(d["veto"],"HARD_VETO")
        self.assertIsNone(p)

    def test_profile_and_pivots(self):
        b=[Bar(i*TF,10,11,9,10,100) for i in range(20)]
        d=volume_profile(b)
        self.assertTrue(9<=d["val"]<=d["poc"]<=d["vah"]<=11)
        b[-1].high=50
        self.assertEqual(pivots(b)[0],[])
    def test_closed_signal_and_paper_metadata(self):
        b,h=sample();i=345
        b=b[:i+1];h=h[:(i+1)//4]
        now=b[-1].timestamp+TF+2000
        st=SentinelStructureStrategy("BTC")
        with patch("trading.strategies.sentinel_structure_strategy.time.time",return_value=now/1000):
            self.assertEqual(asyncio.run(st.analyze(b,b[-1].close*1.002,{"1h":h})).type,SignalType.HOLD)
        plan=st.quant_plan
        self.assertIsNotNone(plan)
        with patch("trading.strategies.sentinel_structure_strategy.time.time",return_value=(now+3000)/1000):
            s=asyncio.run(st.analyze(b,plan["entry"],{"1h":h}))
            self.assertEqual(s.type,SignalType.BUY)
            self.assertEqual(s.metadata["version"],"STRUCTURE3.2")
            self.assertEqual(s.metadata["veto"],"PASS")
            self.assertEqual(s.metadata["tp1_close_pct"],.5)
        st.cancel_pending_entry()
        self.assertIsNone(st._open_position)
    def test_recovery_without_duplicate_partial_and_legacy(self):
        for module in (*V3_MODULES,QUANT_MODULES[1]):
            st=SentinelStructureStrategy("BTC")
            st.attach_existing_position("long",100,98,104)
            saved=dict(module=module,ts=time.time()*1000,sl=98,tp1=103,risk_price=2,tp1_hit=False,tp1_close_pct=.5)
            st.restore_quant_position(saved)
            self.assertEqual(st.tick_open_position(103.1).action,"partial_tp")
            saved.update(tp1_hit=True,sl=100.3)
            self.assertFalse(prepare_recovery(saved,st))
            st.restore_quant_position(saved)
            self.assertEqual(st.tick_open_position(103.1).action,"hold")
    def test_version_isolated_stats(self):
        s=apply_paper_stats_window({"_ledger":[dict(ts=1,module=V3_MODULES[0],quant_version="STRUCTURE3.0",pnl_usd=1),dict(ts=2,module=QUANT_MODULES[0],quant_version="QUANT2.2",pnl_usd=-1),dict(ts=3,module=V3_MODULES[1],quant_version="STRUCTURE3.1",pnl_usd=2)],"_fired":[]})
        self.assertEqual(s["structure_v3"]["trades"],2)
        self.assertEqual(s["quant_only"]["trades"],1)
    def test_router_paper_guard(self):
        import run_strategy_router as router
        base=dict(exchange="bitget",futures=True,hedge_mode=True,paper=False,symbols=["BTC/USDT:USDT"])
        with patch.object(router,"_BASE_BUILD_CONFIG",return_value=base):
            with self.assertRaisesRegex(RuntimeError,"PAPER-only"): router._build_config()
        self.assertEqual(router._make_strategies(["BTC"],{})[0].VERSION,"STRUCTURE3.2")
