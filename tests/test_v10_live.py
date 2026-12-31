import unittest
from trading.adaptive_v10_live import Gate
from trading.adaptive_council import entry,Opinion,VERSIONS
from trading.aegis_v22 import Emergency

class TestLive(unittest.TestCase):
    def setUp(self):
        self.g=Gate()
        self.ops=[Opinion(v,v,"LONG",True) for v in VERSIONS]
        self.rows=[[1700000100+i*300,100,101,99,100,1] for i in range(25)]
        self.plan=dict(entry=101.1,tp2=103)
    def run_gate(self,mode="NORMAL",vote=None):
        return self.g.check("BTC",self.rows[-1][0]+300,self.ops,Emergency(mode),self.rows,self.plan,vote or entry(self.ops,require_independent=False))
    def test_normal(self):
        self.assertEqual(self.run_gate().action,"PASS")
        self.assertNotEqual(self.run_gate("CRITICAL").action,"PASS")
    def test_duplicates(self):
        for family in ("SIMPLE","SMC92"):
            self.ops=[Opinion(v,family,"LONG",True) for v in VERSIONS[:2]]+[Opinion(VERSIONS[2],"SMC84")]
            self.assertNotEqual(self.run_gate().action,"PASS")
    def test_veto(self):
        v=entry(self.ops,aegis_block=True)
        self.assertIs(self.run_gate(vote=v),v)
    def test_levels_extension_gap(self):
        self.plan["entry"]=100
        self.assertIn("PRIOR_LEVEL",self.run_gate().reason)
        self.rows[-1][2]=105;self.rows[-1][4]=104
        self.assertIn("EXTENDED",self.run_gate().reason)
        self.rows[-2][0]-=1
        self.assertIn("GAP",self.run_gate().reason)
    def test_retest(self):
        for _ in range(2):self.assertEqual(self.run_gate("ELEVATED").action,"WATCH")
        self.rows.append([self.rows[-1][0]+300,100,102,99,101.1,1])
        self.assertEqual(self.run_gate("ELEVATED").action,"PASS")
        self.rows[-1][4]=99
        self.assertEqual(self.run_gate().action,"WATCH")
    def test_short(self):
        self.ops=[Opinion(v,v,"SHORT",True) for v in VERSIONS]
        self.plan=dict(entry=98.9,tp2=97)
        self.assertEqual(self.run_gate().action,"PASS")
        self.plan["entry"]=100
        self.assertIn("PRIOR_LEVEL",self.run_gate().reason)
    def test_sol84_replay(self):
        for side in ("LONG","SHORT"):
            for strong in (True,False):
                ops=[Opinion(VERSIONS[0],"SK","NEUTRAL"),Opinion(VERSIONS[1],"SMC92",side,False,True,strong),Opinion(VERSIONS[2],"SMC84",side,True)]
                vote=entry(ops)
                self.assertEqual(vote.action,"PASS")
                plan=self.plan if side=="LONG" else dict(entry=98.9,tp2=97)
                for symbol in ("SOL/USDT:USDT","XAU/USDT:USDT"):
                    result=self.g.check(symbol,self.rows[-1][0]+300,ops,Emergency(),self.rows,plan,vote)
                    self.assertEqual(result.action,"WATCH" if symbol.startswith("SOL") and not strong else "PASS")
