import unittest
from trading.quant_setup_replay import format_setup_replay


class ReplayFormatTest(unittest.TestCase):
    def test_sol_report_is_readable_and_complete(self):
        result = dict(closed_bars=96, counts={
            "V2.1": dict(NOT_BALANCED=20, WAIT_EXPANSION=14, WAIT_ZSCORE_REENTRY=59,
                         NET_RR_OR_RISK_BLOCK=2, VOLATILITY_SHOCK=1),
            "V2.2": dict(NOT_BALANCED=16, WAIT_EXPANSION=18, WAIT_ZSCORE_REENTRY=57,
                         NET_RR_BLOCK=3, VOLATILITY_SHOCK=1, VOLATILITY_EXPANSION=1)})
        report = format_setup_replay("SOL/USDT:USDT", result)
        for text in ("15M closed bars: 96", "Setup only — no trades/PnL", "V2.1 → V2.2",
                     "SETUPS: 0 → 1 (+1)", "Mean Reversion: 0 → 0",
                     "Volatility Expansion: 0 → 1", "Market not balanced: 20 → 16",
                     "Wait expansion: 14 → 18", "Wait Z-score reentry: 59 → 57",
                     "RR / Risk blocks: 2 → 3", "V2.2 detail: Net RR block 3",
                     "Volatility shock: 1 → 1"):
            self.assertIn(text, report)
        self.assertNotIn("\n", report)
        self.assertNotIn("{", report)

    def test_zero_bars_and_future_reason(self):
        empty = format_setup_replay("BTC", {"closed_bars":0,"counts":{}})
        self.assertIn("No eligible historical bars", empty)
        report = format_setup_replay("BTC", {"closed_bars":1,"counts":{"V2.2":{"FUTURE_REASON":1}}})
        self.assertIn("FUTURE_REASON: 0 → 1", report)
