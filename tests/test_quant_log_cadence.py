import unittest
from unittest.mock import patch
from trading.quant_log_cadence import QuantLogCadence
from trading.position_monitor import PositionMonitor


class QuantLogCadenceTest(unittest.TestCase):
    def test_market_closed_candle_once_despite_minute_reason_changes(self):
        c=QuantLogCadence()
        emissions=[]
        for minute in range(61):
            now=1_800_000_000_000+minute*60_000
            bar=(now//900_000-1)*900_000
            emit,transition=c.market("BTC",bar_ms=bar,now_ms=now,signal_type="hold",
                 reason="WAIT_LIMIT_TOUCH" if minute%2 else "WAIT_ZSCORE_REENTRY",regime="BALANCED")
            if emit: emissions.append(minute)
            self.assertIsNone(transition)
        self.assertEqual(emissions,[0,15,30,45,60])

    def test_candidates_immediate_and_symbols_independent(self):
        c=QuantLogCadence()
        args=dict(bar_ms=900000,now_ms=1800000,reason="SETUP",regime="EXPANSION")
        self.assertTrue(c.market("BTC",signal_type="hold",**args)[0])
        self.assertFalse(c.market("BTC",signal_type="hold",**args)[0])
        self.assertTrue(c.market("BTC",signal_type="buy",**args)[0])
        self.assertTrue(c.market("BTC",signal_type="sell",**args)[0])
        self.assertTrue(c.market("SOL",signal_type="hold",**args)[0])

    def test_unavailable_transition_and_recovery(self):
        c=QuantLogCadence()
        def scan(now,reason,regime):
            return c.market("BTC",bar_ms=900000,now_ms=now,signal_type="hold",reason=reason,regime=regime)
        self.assertEqual(scan(1800000,"WAIT","BALANCED"),(True,None))
        self.assertEqual(scan(1860000,"STALE_OR_MISSING","WAIT_DATA"),(True,"DATA_UNAVAILABLE"))
        self.assertEqual(scan(1920000,"STALE_OR_MISSING","WAIT_DATA"),(False,None))
        self.assertEqual(scan(2700000,"STALE_OR_MISSING","WAIT_DATA"),(True,None))
        self.assertEqual(scan(2760000,"WAIT","BALANCED"),(True,"DATA_RECOVERED"))

    def test_heartbeat_once_per_30_minutes(self):
        c=QuantLogCadence()
        self.assertEqual([m for m in range(91) if c.heartbeat(m*60)], [0,30,60,90])

    def test_position_health_every_five_minutes(self):
        m=PositionMonitor(interval_seconds=300)
        p=dict(symbol="BTC",strategy="S",side="long",entry=100,amount=1,stop_loss=99,take_profit=103)
        with patch.object(m,"_event") as event:
            for minute in range(16):
                with patch("trading.position_monitor.time.time",return_value=1800000000+minute*60):
                    m.observe(p,101)
            self.assertEqual(event.call_count,4)
            self.assertTrue(all(call.args[0]=="MONITOR" for call in event.call_args_list))
