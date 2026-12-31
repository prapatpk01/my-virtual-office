import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import pandas as pd
import five_vote as f

class FlexTest(unittest.TestCase):
    def test_score_band(self):
        ts=1798502400//14400*14400
        def frame(n):
            t=pd.date_range(end=pd.Timestamp(ts,unit='s',tz='UTC'),periods=301,freq=f'{n}min')
            return pd.DataFrame(dict(open=100,high=101,low=99,close=100,volume=10),index=t)
        frames=list(map(frame,[5,15,60,240]))
        nv=NS(bias=1,candidate=1,ready=True)
        hv=NS(bias=1,candidate=0,ready=True)
        pair=NS(native_signal=NS(stop_loss=98.96,atr15=.8),native_status=dict(event='x',score=76),hunter_signal=None,hunter_status={},votes=[nv,hv])
        def run():return f.evaluate(pair,'BTCUSDT',frames,ts,99.99,100)[0].action
        evidence={k:f.engine_v52.Evidence(1 if k in ('EMA_V31B','TH_V22','REGIME') else 0,True,'TEST',{}) for k in f.NAMES}
        with patch.object(f.single,'opposing_room',return_value=None),patch.object(f.engine_v52,'evaluate',return_value=(evidence,False)),patch.object(f.regime,'evaluate',return_value=({'bias':1,'reason':'WAIT'},None)),patch.object(f.fib,'evaluate',return_value=({'reason':'WAIT'},None)) as fib:
            # Chief keeps its existing score floor 75; 3/5 suffices.
            self.assertEqual(run(),'ENTER')
            fib.return_value=({'regime':'LONG','reason':'WAIT'},None)
            self.assertEqual(run(),'ENTER')
            pair.native_signal.stop_loss=99.8
            self.assertEqual(run(),'WAIT')
            pair.native_signal.stop_loss=98.96
            pair.native_status['score']=74
            self.assertEqual(run(),'WAIT')
            pair.native_status['score']=80
            fib.return_value=({'reason':'WAIT'},None)
            self.assertEqual(run(),'ENTER')

    def test_fee_guard(self):
        for d,side in [(1,'long'),(-1,'short')]:
            for risk,expected in [(1,'PASS'),(.4,'COST_R')]:
                rr,reason=f.execution_quality(dict(bid=99.99,ask=100),100,100-d*risk,side,.0006,.6,2)
                self.assertEqual(reason,expected)
                if rr is not None:self.assertGreaterEqual(rr,1)

    def test_live_cost_and_reward_limits(self):
        from trend_hunter_v22.entry_base import PB
        self.assertEqual(PB.cost_r,.25)
        self.assertEqual(f.regime.COST_CAPS['BTCUSDT'],.25)
        for side,d in [('long',1),('short',-1)]:
            for risk,expected in [(.65,'PASS'),(.58,'NET_RR_BLOCK'),(.55,'COST_R')]:
                rr,reason=f.execution_quality(dict(bid=99.99,ask=100),100,100-d*risk,side,.0006,.6,2.)
                self.assertEqual(reason,expected)
                if rr is not None:self.assertEqual(rr>=1.05,reason=='PASS')
            self.assertEqual(f.execution_quality(dict(bid=99.8,ask=100),100,100-d,side,.0006,.6,2.)[1],'SPREAD_BLOCK')
