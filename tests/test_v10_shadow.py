import unittest
from trading.adaptive_v10_shadow import inspect,diagnostics
from trading.adaptive_council import Opinion,VERSIONS
from trading.aegis_v22 import Emergency
class Tests(unittest.TestCase):
    def test_duplicate(self):
        for f in ("SIMPLE","SMC92"):
            ops=[Opinion(v,f,"LONG",True) for v in VERSIONS[:2]]+[Opinion(VERSIONS[2],"SMC84")]
            self.assertEqual(inspect(ops,Emergency(),[],{}),"WAIT_INDEPENDENT_VOTE")
    def test_no_estimated_net(self):
        self.assertIsNone(next(diagnostics([dict(mode="LIVE",event="CLOSE",pnl=10)]))["net_pnl"])
    def test_elevated(self):
        ops=[Opinion(v,v,"LONG",True) for v in VERSIONS]
        rows=[[1700000000+300*i,100,101,99,100,1] for i in range(25)]
        self.assertIn("WAIT_M5",inspect(ops,Emergency("ELEVATED"),rows,dict(entry=100,tp2=102)))
