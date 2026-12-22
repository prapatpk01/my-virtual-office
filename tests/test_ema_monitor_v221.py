"""Read-only monitor, actual indicator path and offline Telegram fault injection."""
import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from test_ema_adaptive_v2 import frame
from monitoring_v221 import compact_decision, DecisionHistory, trend_health, position_risk
from telegram_poll_monitor import TelegramPollMonitor
import test_ema_adaptive_v22 as fixtures


class MonitorTests(unittest.TestCase):
    def test_quality_skip_and_smc_error_labels(self):
        fixture = fixtures.V22Tests()
        fixture.setUp()
        fixture.r.smc.build = Mock(side_effect=RuntimeError("bad"))
        sig, status = fixture.decide()
        self.assertIsNone(sig)
        self.assertEqual(status["smc"], "DATA_ERROR")
        self.assertIn("DATA_ERROR(RuntimeError)", compact_decision(status))
        self.assertEqual(status["arbitration"], "SMC_UNAVAILABLE")
        fixture.r._adx_chop = lambda d,n=14: tuple(d.close*0+v for v in (19,30,10,40,.5))
        sig,status = fixture.decide()
        self.assertIsNone(sig)
        self.assertEqual(status["smc"], "NOT_EVALUATED")
        self.assertIn("SCORE=N/E", compact_decision(status))
        self.assertEqual(fixture.r.smc.build.call_count, 1)

    def test_insufficient_structure(self):
        fixture = fixtures.V22Tests()
        fixture.setUp()
        fixture.r.smc._pivots=lambda _: ([],[])
        sig,status=fixture.decide()
        self.assertIsNone(sig)
        self.assertEqual(status["smc"],"INSUFFICIENT_STRUCTURE")
        self.assertEqual(status["arbitration"],"SMC_UNAVAILABLE")

    def test_history_dedup_and_outcomes(self):
        now=[100000.]
        h=DecisionHistory(lambda:now[0])
        h.record("BTC","bar1",{"arbitration":"QUALITY_BLOCK","quality_failed":["DI","ADX"]})
        h.record("BTC","bar1",{"arbitration":"QUALITY_BLOCK","quality_failed":["DI"]})
        h.record("BTC","bar2",{"arbitration":"MA_TRIGGER","selected":"MA_CROSS"})
        h.outcome("BTC","bar2","NET_RR_BLOCK")
        self.assertIn("decisions: 2 | candidates: 1",h.report())
        self.assertIn("DI=1, ADX=1",h.report())
        self.assertIn("NET_RR_BLOCK=1",h.report())
        self.assertEqual(h.latest("BTC"),"NET_RR_BLOCK")
        now[0]+=86401
        self.assertIn("decisions: 0",h.report())

    def test_stop_buffer_and_lock(self):
        self.assertEqual(position_risk("long",100,99.16,1,99,"ALIGNED")[:2],(84,"CRITICAL"))
        self.assertEqual(position_risk("short",100,100.84,1,101,"ALIGNED")[:2],(84,"CRITICAL"))
        self.assertEqual(position_risk("long",100,101.22,1,100.15,"ALIGNED")[:2],(0,"LOW"))
        self.assertEqual(position_risk("long",100,101.22,1,100.15,"OPPOSITE")[:2],(60,"HIGH"))
        self.assertEqual(position_risk("long",100,100,1,0,"ALIGNED")[:2],(None,"UNKNOWN"))

    def test_indicators_and_unavailable(self):
        h,m=frame(),frame()
        score,checks,structure=trend_health(h,m,"long")
        self.assertTrue(0<=score<=100)
        self.assertEqual(set(checks),{"HMA1H","EMA15M","RSI1H","DI1H","ADX1H","CHOP1H"})
        self.assertEqual(trend_health(None,m,"long"),(None,{},"NOT_AVAILABLE"))


class TelegramTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_and_recovery(self):
        now=[100.]
        delays=[]
        async def sleep(delay):
            delays.append(delay)
            now[0]+=delay
        class Response:
            def __init__(self,status,data): self.status,self.data=status,data
            async def __aenter__(self): return self
            async def __aexit__(self,*args): pass
            async def json(self,**kwargs): return self.data
        responses=iter([Response(429,{"parameters":{"retry_after":7}}),Response(502,{}),
                        Response(409,{}),Response(200,{"ok":True,"result":[{"update_id":1}]})])
        class Session:
            async def __aenter__(self): return self
            async def __aexit__(self,*args): pass
            def get(self,*args,**kwargs): return next(responses)
        tg=TelegramPollMonitor(SimpleNamespace(enabled=True,token="fake",_poll_locks={}),lambda:now[0],sleep,Session)
        for reason in ("429","502","409"):
            self.assertEqual(await tg.get_updates(0),[])
            self.assertIn(reason,tg.status())
        self.assertEqual(delays,[7,6,120])
        self.assertEqual(await tg.get_updates(0),[{"update_id":1}])
        self.assertEqual(tg.failures,0)
        self.assertIn("CONNECTED",tg.status())

    async def test_cancel_is_propagated(self):
        async def sleep(_): raise asyncio.CancelledError
        tg=TelegramPollMonitor(SimpleNamespace(enabled=False),sleep=sleep)
        with self.assertRaises(asyncio.CancelledError):
            await tg.get_updates(0)
