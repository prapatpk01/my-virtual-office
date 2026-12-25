import unittest
from trading.strategies import sentinel_v6_exit_variants as v
from trading.strategies.sentinel_quant_strategy import Bar

class ExitTests(unittest.TestCase):
    def candidate(self,risk=1.5):
        return dict(side='long',sign=1,entry=100,signal_close=100,level=99.8,m15_atr=.4,h1_atr=1.,structural_stop=100-risk,ts=0)
    def position(self,profile):
        p,why=v.entry_at_open(self.candidate(),100,profile)
        self.assertIsNotNone(p,why)
        return dict(p,stop=p['sl'],trimmed=False)
    def test_single_full_close_no_trim(self):
        p=self.position(v.PROFILES[0]);bar=Bar(0,100,104,99,103,1)
        self.assertEqual(v.exit_events(p,bar,v.PROFILES[0],0),[('TP_SINGLE',p['tp2'],1.)])
        self.assertIsNone(p['tp1'])
    def test_stop_first_even_both_hit(self):
        p=self.position(v.PROFILES[0]);bar=Bar(0,100,104,98,103,1)
        self.assertEqual(v.exit_events(p,bar,v.PROFILES[0],0),[('SL',p['sl'],1.)])
    def test_two_target_prices_and_partial(self):
        p=self.position(v.PROFILES[1])
        self.assertAlmostEqual(p['tp1'],101.875);self.assertAlmostEqual(p['tp2'],103.)
        bar=Bar(0,101,103.2,100.5,102.8,1)
        self.assertEqual(v.exit_events(p,bar,v.PROFILES[1],0),[('TP1',p['tp1'],.5),('TP2',p['tp2'],1.)])
    def test_lower_targets_gate_costs_honestly(self):
        c=self.candidate(.65);c['h1_atr']=1.
        p,reason=v.entry_at_open(c,100,v.PROFILES[1]);self.assertIsNone(p);self.assertIn(reason,('EXIT_TARGET_NET_RR','NET_RR'))
        p,reason=v.entry_at_open(c,100,v.PROFILES[2]);self.assertIsNotNone(p)
if __name__=='__main__':unittest.main()
