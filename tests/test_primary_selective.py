import sys, unittest
from pathlib import Path
from unittest.mock import patch
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'ema_hybrid_bot'),str(root/'hma_bot')]
from primary_selective import evaluate_primary_selective, evaluate_first_valid
from dual_engine import Vote, arbitrate

class PresetTests(unittest.TestCase):
    def test_preset_exact_replay_config(self):
        with patch('primary_selective.evaluate_pair') as evaluate:
            evaluate_primary_selective(None,'BTC',None,None,[],[],as_of=1800000000,price=100,bid=99,ask=101)
            self.assertEqual(evaluate.call_args.kwargs['policy'],'VETO_CONTEXT')
            self.assertEqual(evaluate.call_args.kwargs['prefer'],'TH_V22')
            self.assertEqual(evaluate.call_args.kwargs['native_min_score'],80)
            self.assertTrue(evaluate.call_args.kwargs['native_support_required'])
            self.assertTrue(evaluate.call_args.kwargs['native_entry_enabled'])
    def test_first_valid_preset_no_peer_gate(self):
        with patch('primary_selective.evaluate_pair') as evaluate:
            evaluate_first_valid(None,'BTC',None,None,[],[],as_of=1800000000,price=100,bid=99,ask=101)
            kw=evaluate.call_args.kwargs
            self.assertEqual(kw['policy'],'FIRST_VALID')
            self.assertEqual(kw['native_min_score'],80)
            self.assertFalse(kw['native_support_required'])
            self.assertEqual(kw['prefer'],'TH_V22')
    def test_primary_only_keeps_veto(self):
        with patch('primary_selective.evaluate_pair') as evaluate:
            evaluate_primary_selective(None,'BTC',None,None,[],[],as_of=1800000000,price=100,bid=99,ask=101,allow_secondary=False)
            self.assertFalse(evaluate.call_args.kwargs['native_entry_enabled'])
            self.assertEqual(evaluate.call_args.kwargs['policy'],'VETO_CONTEXT')
    def test_primary_priority_and_strong_veto(self):
        self.assertEqual(arbitrate([Vote('EMA_V31B',1,1,True),Vote('TH_V22',1,1,True)]).selected,'TH_V22')
        self.assertEqual(arbitrate([Vote('EMA_V31B',0,-1,True),Vote('TH_V22',1,1,True)]).reason,'OPPOSING_STRONG_CONTEXT')
    def test_secondary_not_duplicate_position(self):
        self.assertEqual(arbitrate([Vote('EMA_V31B',1,1,True),Vote('TH_V22',0,1,True)],position_open=True).action,'HOLD')

class CandidatePolicyTests(unittest.TestCase):
    def fixture(self,score=80,th_bias=1,th_candidate=0,symbol='BTC',native_bias=1,evaluator=evaluate_primary_selective):
        from types import SimpleNamespace
        import pandas as pd
        from trend_hunter_v22.core import Candle
        from contextlib import ExitStack
        t=1800000000
        df=lambda dt,freq: pd.DataFrame({'close':[100]*60},index=pd.date_range(end=pd.Timestamp(t-dt,unit='s',tz='UTC'),periods=60,freq=freq))
        bars=[Candle(t-(170-i)*900,100,101,99,100) for i in range(171)]
        context=[Candle(t-(170-i)*3600,100,101,99,100) for i in range(171)]
        ns=SimpleNamespace(side=SimpleNamespace(value='long'),stop_loss=99,entry_price=100,atr15=1)
        nst=dict(arbitration='CANDIDATE',direction='LONG' if native_bias==1 else 'SHORT',adx=25,chop=50,pdi=30 if native_bias==1 else 10,mdi=10 if native_bias==1 else 30,ema13=100,score=score)
        hs=SimpleNamespace(action='ENTER' if th_candidate else 'WAIT',side='LONG' if th_candidate==1 else 'SHORT' if th_candidate==-1 else 'NEUTRAL',reason='PASS',to_dict=lambda:{'action':'ENTER' if th_candidate else 'WAIT'})
        with ExitStack() as st:
            for name,value in [('evaluate_native_candidate',(ns,nst)),('quote_ok',True),('execution_quality',(None,'PASS')),('quote_distance_limit',1),('structure_series',[(th_bias,1)]),('_atr_adx',([1]*171,[25]*171)),('evaluate_trend_hunter',hs)]:
                st.enter_context(patch('dual_candidate.'+name,return_value=value))
            st.enter_context(patch('dual_candidate._ema',side_effect=[[101 if th_bias==1 else 99],[100]]))
            return evaluator(None,symbol,df(3600,'h'),df(900,'15min'),bars,context,as_of=t,price=100,bid=99.99,ask=100.01)
    def test_secondary_requires_80_and_same_strong_context(self):
        self.assertEqual(self.fixture(score=80).decision.selected,'EMA_V31B')
        self.assertEqual(self.fixture(score=79).decision.action,'WAIT')
        self.assertEqual(self.fixture(th_bias=-1).decision.action,'WAIT')
    def test_primary_wins_agreement(self):
        self.assertEqual(self.fixture(th_candidate=1).decision.selected,'TH_V22')
    def test_primary_respects_native_opposing_context(self):
        self.assertEqual(self.fixture(score=79,native_bias=-1,th_candidate=1).decision.reason,'OPPOSING_STRONG_CONTEXT')
    def test_first_valid_ema_despite_opposing_th(self):
        a=self.fixture(th_bias=-1,evaluator=evaluate_first_valid)
        self.assertEqual(a.decision.selected,'EMA_V31B')
        self.assertEqual(self.fixture(score=79,th_bias=-1,evaluator=evaluate_first_valid).decision.action,'WAIT')
    def test_first_valid_simultaneous_opposition_th_priority(self):
        a=self.fixture(th_bias=-1,th_candidate=-1,evaluator=evaluate_first_valid)
        self.assertEqual((a.decision.selected,a.decision.side),('TH_V22',-1))
    def test_xau_no_qualified_secondary(self):
        self.assertEqual(self.fixture(symbol='XAU').decision.action,'WAIT')

if __name__=='__main__':unittest.main()
