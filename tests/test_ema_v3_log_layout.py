"""V3 log rendering is read-only and mobile-readable."""
import copy
import unittest
from test_ema_adaptive_v2 import strategy  # existing import path setup
from monitoring_v221 import compact_decision


class V3LogLayoutTests(unittest.TestCase):
    def test_sol_example_ordered_points_and_units(self):
        s = dict(strategy_version="V3.0", selected=None, arbitration="WAIT_TRIGGER",
                 bar="2026-12-22 10:00:00+00:00", direction="SHORT", regime="DEVELOPING",
                 trigger="NONE", score=63, threshold=65, roc=.588, rvol=.29,
                 adx=29.18, chop=58.33, structure="short",
                 components=dict(trend=30, momentum=7, volume=0, location=14, trigger=12))
        original=copy.deepcopy(s)
        line=compact_decision(s)
        self.assertEqual(line, "15M | WAIT [WAIT_TRIGGER] | Score=63/100 (min 65) | Bias=SHORT · Regime=DEVELOPING | Setup=NONE · Structure=SHORT | Points: Trend 30/30 · Momentum 7/15 · Volume 0/15 · Location 14/20 · Trigger 12/20 | ROC=+0.588% · RVOL=0.29x | ADX=29.18 · CHOP=58.33 | Bar=2026-12-22 10:00 UTC")
        self.assertEqual(s,original)
        self.assertNotIn("\n",line)

    def test_missing_fields_not_zero(self):
        line=compact_decision(dict(strategy_version="V3.0", arbitration="DATA_NOT_READY", threshold=65))
        self.assertIn("Score=N/E (min 65)",line)
        self.assertIn("Trend N/E",line)
        self.assertIn("RVOL=N/A",line)

    def test_candidate_does_not_imply_fill(self):
        line=compact_decision(dict(strategy_version="V3.0", selected="MA_CROSS",
                                  arbitration="V3_PULLBACK", score=80, threshold=65, roc=-.3))
        self.assertIn("CANDIDATE [V3_PULLBACK]",line)
        self.assertIn("ROC=-0.300%",line)
        self.assertNotIn("FILLED",line)
