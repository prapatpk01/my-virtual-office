import unittest
from trading.engines.adaptive_position_intelligence import AdaptivePositionIntelligence, MODULE_MIN, BAR
from trading.strategies.independent_multi_strategy import IndependentMultiStrategy
from trading.signal_state import classify_exit_reason
from trading.sentinel_stats import exit_kind

T = 1_800_000_000_000

def fixture(side="long", n=0, modules=("RANGE", "SMC_ICT")):
    opposite = "short" if side == "long" else "long"
    b = T + n*BAR
    return dict(ready=True, bar5_close_ms=b, bar15_close_ms=b//900_000*900_000,
                bar1h_close_ms=b//3_600_000*3_600_000, closed_price=99.5 if side=="long" else 100.5,
                structure_direction=opposite, momentum_direction=opposite,
                htf_1h=dict(bias="BEARISH" if side=="long" else "BULLISH",
                            rsi=40 if side=="long" else 60, smarsi=50),
                module_status={k:"NO_SETUP" for k in MODULE_MIN}, module_errors={},
                module_candidates=[dict(module=m, direction=opposite, confidence=.85) for m in modules],
                direction=opposite, arbiter_reason="SELECTED", selected_score=.82, score_threshold=.62)

def position(side="long"):
    return dict(symbol="BTC", strategy="SentinelV9(BTC)", side=side, entry=100,
                stop_loss=98 if side=="long" else 102)

class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.engine = AdaptivePositionIntelligence()

    def eval(self, n=0, side="long", paper=True, **changes):
        a = fixture(side, n)
        a.update(changes)
        return self.engine.evaluate(a, position(side), 2, paper=paper, now_ms=T+n*BAR+1000)

    def test_two_distinct_bars(self):
        self.assertEqual(self.eval()["decision"], "CONFIRMING")
        self.assertEqual(self.eval()["confirmation"], 1)
        self.assertEqual(self.eval(1)["decision"], "EARLY_EXIT")

    def test_short_and_live_shadow(self):
        self.eval(side="short", paper=False)
        self.assertEqual(self.eval(1,side="short",paper=False)["decision"], "SHADOW_EXIT")

    def test_single_without_trend_confirmation(self):
        a = dict(htf_1h=dict(bias="BULLISH",rsi=65,smarsi=55),
                 module_candidates=[dict(module="RANGE",direction="short",confidence=.9)])
        self.assertEqual(self.eval(**a)["decision"], "WATCH")
        self.assertEqual(self.eval(1,**a)["confirmation"], 0)

    def test_score_alone_does_not_exit(self):
        for n in range(2):
            self.assertEqual(self.eval(n,module_candidates=[],arbiter_reason="NO_SIGNAL")["decision"],"WATCH")

    def test_conflict_blocks(self):
        a=fixture()
        a["module_candidates"].append(dict(module="TREND",direction="long",confidence=.9))
        self.assertEqual(self.eval(module_candidates=a["module_candidates"])["confirmation"],0)
        self.assertEqual(self.eval(1,arbiter_reason="DIRECTION_CONFLICT")["confirmation"],0)

    def test_gap_and_bad_data_reset(self):
        self.eval()
        self.assertEqual(self.eval(2)["confirmation"],1)
        self.assertEqual(self.eval(3,module_errors={"TREND":"error"})["decision"],"WAIT_DATA")
        self.assertEqual(self.eval(4)["confirmation"],1)

    def test_stale_and_future_bars(self):
        for now in [T+361_000,T-1]:
            self.assertEqual(self.engine.evaluate(fixture(),position(),2,paper=True,now_ms=now)["decision"],"WAIT_DATA")

    def test_stop_priority(self):
        self.assertNotEqual(self.eval(closed_price=97)["decision"],"EARLY_EXIT")
        self.assertEqual(self.eval(1,closed_price=97)["confirmation"],0)

    def test_strategy_integration_and_reset(self):
        s=IndependentMultiStrategy("BTC")
        s.attach_existing_position("long",100,98,104)
        s._latest_analysis=fixture()
        self.assertIsNone(s.adaptive_position_update(position(),paper=True,now_ms=T+1000))
        s._latest_analysis=fixture(n=1)
        self.assertIsNone(s.adaptive_position_update(position(),paper=False,now_ms=T+BAR+1000))
        u=s.adaptive_position_update(position(),paper=True,now_ms=T+BAR+1000)
        self.assertEqual(u.action,"close")
        self.assertEqual(u.close_pct,1)
        self.assertEqual(exit_kind({"reason":u.reason}),"adaptive")
        self.assertEqual(classify_exit_reason(u.reason,False)[0],"Adaptive Position Exit")
        s.attach_existing_position("long",100,98,104)
        self.assertIsNone(s.adaptive_position_update(position(),paper=True,now_ms=T+BAR+1000))

    def test_existing_tp1(self):
        s=IndependentMultiStrategy("BTC")
        s.attach_existing_position("long",100,98,104)
        u=s.tick_open_position(102.1)
        self.assertEqual(u.action,"partial_tp")
        self.assertEqual(u.close_pct,.5)

if __name__=="__main__":
    unittest.main()
