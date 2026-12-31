import unittest
from trading import regime_live as r
from trading.adaptive_council import LIVE_VERSIONS,Opinion,entry
from trading.adaptive_risk_guard import evaluate
from trading.adaptive_cost_audit import single_tp_plan
from trading.adaptive_v11 import extend

class TestRegime(unittest.TestCase):
    def test_migration(self):
        state={"protect_until":200,"mode":"PROTECT","recovery_until":0}
        for t,eq,mode in [(199,43.06,"PROTECT"),(200,43.06,"DEFENSIVE"),
                          (30000,43.06,"DEFENSIVE"),(30100,42.07,"PROTECT")]:
            d=evaluate(eq,52.59,t,state)
            self.assertEqual(d.mode,mode)
            state=d.state
        self.assertEqual(evaluate(41,52.59,60000,state).max_positions,0)

    def test_preferred_preserves_veto(self):
        votes=[Opinion(k,k,'LONG',True) for k in LIVE_VERSIONS]
        self.assertEqual(entry(r.prioritize(votes,'BREAKOUT')).origin,'E4')
        votes[-1]=Opinion('E5','AUCTION','SHORT',True)
        self.assertEqual(entry(r.prioritize(votes,'TREND')).action,'VETO')

    def test_repricing(self):
        for rr in (1.15,1.2,1.25,1.3,1.35):
            p=single_tp_plan(dict(entry=100,sl=101,side="SHORT",regime_rr=rr))
            self.assertAlmostEqual(single_tp_plan(p)['tp'],100-rr)
        with self.assertRaises(ValueError):
            single_tp_plan(dict(entry=100,sl=101,side="SHORT",regime_rr=2))

    def test_breakout_and_stale(self):
        rows=[[1700000100+i*300,100,101,99,100,10] for i in range(100)]
        rows[-1][1:]=[100,102,99.5,101.5,20]
        bar=rows[-1][0]+300
        plans={};inds={}
        votes=[Opinion(k,k,'LONG') for k in LIVE_VERSIONS[:3]]
        args=(rows,bar,101.5,.0006,.0001)
        ops=extend("SOL",votes,plans,inds,*args)
        ops,regime=r.prepare("SOL",ops,plans,inds,*args)
        self.assertEqual(regime,'BREAKOUT')
        self.assertEqual(plans['E4']['regime_rr'],1.35)
        ops,regime=r.prepare("SOL",ops,plans,inds,rows,bar+300,101.5,.0006,.0001)
        self.assertFalse(plans)
        self.assertFalse(any(x.candidate for x in ops))
