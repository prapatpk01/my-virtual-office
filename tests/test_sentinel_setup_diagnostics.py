import unittest
from collections import Counter
from unittest.mock import patch
from test_sentinel_structure_strategy import sample
from trading.strategies.sentinel_structure_strategy import evaluate, V3_MODULES
from trading.sentinel_log_format import module_details,scan


class DiagnosticsTest(unittest.TestCase):
    def test_observation_does_not_change_signal_or_veto(self):
        b,h=sample()
        # Test a representative set of closed-bar paths and both long/short modules.
        indices=sorted(set(range(120,1829,13)) | {292,345,358,367,394,1821})
        ready=Counter(); seen_shock=0
        for i in indices:
            bb=b[max(0,i-299):i+1];hh=h[:(i+1)//4][-100:]
            base,p=evaluate(bb,hh)
            d,q=evaluate(bb,hh,diagnostics=True)
            self.assertEqual(p,q)
            for k,v in base.items():
                self.assertEqual(d[k],v)
            if d["regime"]=="WARMUP": continue
            self.assertEqual(set(d["details"]),set(V3_MODULES),d.get("diagnostic_error"))
            seen_shock+=d["regime"]=="SHOCK"
            for name,item in d["details"].items():
                self.assertEqual(item["total"]-item["passed"],len(item["missing"]))
                if d["modules"].get(name) in ("LONG","SHORT"):
                    ready[name]+=1
                    self.assertEqual(item["passed"],item["total"],(i,name,item))
                    self.assertEqual(item["risk"]["reason"],"PASS")
                if d["modules"].get(name)=="RISK_BLOCK":
                    self.assertNotEqual(item["risk"]["reason"],"PASS")
        self.assertEqual(set(ready),set(V3_MODULES))

    def test_wait_has_values_not_fake_scores(self):
        b,h=sample()
        d,p=evaluate(b[:301],h[:301//4],diagnostics=True)
        self.assertEqual(len(d["details"]),3)
        lines=module_details("STRUCTURE3.1","SOL/USDT:USDT","02:00 UTC",d)
        self.assertEqual(len(lines),3)
        for line in lines:
            self.assertIn("Checks=",line)
            self.assertIn("Missing=",line)
            self.assertNotIn("\n",line)
        self.assertIn("BBmid=",lines[0])
        self.assertIn("BOSlevel=",lines[1])
        self.assertIn("VWAP=",lines[1])
        self.assertIn("FibPct=",lines[2])
        self.assertIn("POC=",lines[2])

    def test_diagnostics_failure_does_not_block_or_create_setup(self):
        b,h=sample();i=345
        base,p=evaluate(b[:i+1],h[:(i+1)//4])
        with patch("trading.sentinel_setup_diagnostics.explain",side_effect=ValueError("telemetry only")):
            d,q=evaluate(b[:i+1],h[:(i+1)//4],diagnostics=True)
        self.assertEqual(p,q)
        self.assertEqual(d["veto"],base["veto"])
        self.assertEqual(d["diagnostic_error"],"UNAVAILABLE")

    def test_shock_is_never_executable_and_is_explicit_in_logs(self):
        b,h=sample();i=345; bb=b[:i+1];hh=h[:(i+1)//4]
        bb[-1].high*=1.4
        d,p=evaluate(bb,hh,diagnostics=True)
        self.assertIsNone(p)
        self.assertEqual(d["regime"],"SHOCK")
        self.assertGreater(d["shock_ratios"]["15M"],3.5)
        self.assertTrue(all("BLOCKED:VOLATILITY_SHOCK" in x for x in module_details("STRUCTURE3.1","BTC","02:00 UTC",d)))
