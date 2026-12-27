"""Research catalog tests; no exchange, network, or orders."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'ema_hybrid_bot'))
sys.path.insert(0,str(root/'hma_bot'))
import replay_v3
from engine_catalog import ENGINES,ACTIVE_ENGINE,evaluate_trend_hunter,evaluate_native_candidate
from trend_hunter_v22.health import entry_score,adverse_health
from trend_hunter_v22.core import Candle

class EngineCatalogTest(unittest.TestCase):
    def test_two_public_engines(self):
        self.assertEqual(set(ENGINES),{'EMA_V31B','TH_V22'})
        self.assertEqual(ACTIVE_ENGINE,'EMA_V31B')
        self.assertEqual(ENGINES['TH_V22'].role,'PRIMARY_PAPER')
        self.assertEqual(ENGINES['EMA_V31B'].role,'PAPER_CANDIDATE_BOTH_POLICIES')
        with self.assertRaises(TypeError):ENGINES['old']=None
    def test_active_native_route_unchanged(self):
        with patch.dict(os.environ,{'EMA_STRATEGY_VERSION':'V3.1B'}):
            s=replay_v3.EMAHybridProStrategy()
            state={'consumed_event':'fixture'}
            s.bind_v22_state('BTC',state)
            self.assertEqual(s.strategy_version,'V3.1B')
            self.assertEqual(s.engine_id,'EMA_V31B')
            self.assertIs(s._router().states['BTC'],state)
            a,st=evaluate_native_candidate(s,None,None,state)
            self.assertIsNone(a);self.assertEqual(st['arbitration'],'DATA_NOT_READY')
            self.assertEqual(state,{'consumed_event':'fixture'})
    def test_retired_not_catalog(self):
        with patch.dict(os.environ,{'EMA_STRATEGY_VERSION':'V2.2'}):
            s=replay_v3.EMAHybridProStrategy()
            self.assertEqual(s.engine_id,'LEGACY_COMPAT')
    def test_xau_disabled_only_th(self):
        self.assertEqual(evaluate_trend_hunter('XAU/USDT:USDT',[],[],as_of=1).reason,'SYMBOL_DISABLED')
    def test_soft_score_and_health(self):
        self.assertEqual(entry_score(1,-1,60,.14),90)
        self.assertTrue(adverse_health(1,-1,5,44,98,100))
        self.assertFalse(adverse_health(1,1,5,44,98,100))
    def test_closed_bar_input_and_no_orders(self):
        t=1800000000
        b=[Candle(t-(199-j)*900,100+j*.1,100.2+j*.1,99.9+j*.1,100.1+j*.1) for j in range(200)]
        h=[Candle(t-(199-j)*3600,80+j*.2,80.2+j*.2,79.9+j*.2,80.1+j*.2) for j in range(200)]
        a=evaluate_trend_hunter('BTC',b,h,as_of=t)
        future=Candle(t+900,120,121,119,120)
        self.assertEqual(a,evaluate_trend_hunter('BTC',b+[future],h,as_of=t))
        self.assertIn(a.action,('WAIT','ENTER'))

if __name__=='__main__':unittest.main()

