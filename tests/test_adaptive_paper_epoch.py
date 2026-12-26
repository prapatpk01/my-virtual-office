import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trading.paper_account_epoch import (
    ACCOUNT_EPOCH, ACCOUNT_NAME, LEDGER_NAME, STATS_NAME, MANIFEST_NAME,
    prepare_paper_epoch, entry_after_reset,
)
from trading.adaptive_council_bot import CouncilPaperBot
from run_bot import simple_stats_text, save_json, apply_council_account_event
from test_adaptive_council_bot import plan, vote


class PaperEpochTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.symbol = "SOL/USDT:USDT"
        self.old_ledger = self.root / "external-legacy-ledger.json"
        self.old_state = self.root / "SOL_USDT_USDT.json"
        self.old_ledger.write_text(json.dumps([{"event": "CLOSE", "pnl": -12}]))
        self.old_state.write_text(json.dumps({
            "position": {"style": "SMC_MTF_V2", "direction": "LONG"},
            "council_outbox": [{"event": "CLOSE", "pnl": -9}],
            "simple_pending": {"side": "LONG"},
            "symbol_pause_until": 10000000,
            "recent_outcomes": ["L", "L"],
        }))
        (self.root / ACCOUNT_NAME).write_text(json.dumps({"starting_balance": 1000,
                                                        "realized_pnl": -100, "v92_peak_equity": 1100}))

    def tearDown(self):
        self.temp.cleanup()

    def prepare(self, capital=300, at=601, paper=True):
        return prepare_paper_epoch(self.root, self.old_ledger, [self.symbol],
                                   paper=paper, starting_balance=capital, now=at)

    def test_clean_start_archive_untouched_and_stats(self):
        original = {p: p.read_bytes() for p in (self.old_ledger, self.old_state, self.root / ACCOUNT_NAME)}
        active, account, trades, stats, manifest, created = self.prepare()
        self.assertTrue(created)
        self.assertEqual(active, self.root / ACCOUNT_EPOCH)
        self.assertEqual(account["starting_balance"], 300)
        self.assertEqual(account["realized_pnl"], 0)
        self.assertEqual(account["v92_peak_equity"], 300)
        self.assertEqual(trades, [])
        self.assertEqual(stats["started_at"], 601)
        self.assertEqual(manifest["archived_positions"], [self.symbol])
        for p, data in original.items():
            self.assertEqual(p.read_bytes(), data)
        bot = CouncilPaperBot(self.symbol,20,20,True,str(active / self.old_state.name),lambda *a: {"paper": True},5)
        self.assertIsNone(bot.position)
        self.assertIsNone(bot.simple_pending)
        self.assertEqual(bot.council_outbox, [])
        self.assertEqual(bot.recent_outcomes, [])
        self.assertEqual(bot.symbol_pause_until, 0)
        stats_text = simple_stats_text(trades, {self.symbol: bot}, {}, account, stats["started_at"])
        self.assertIn("Starting balance: $300.00", stats_text)
        self.assertIn("Equity: $300.00 | Available: $300.00", stats_text)
        self.assertIn("Trades: 0", stats_text)

    def test_restart_preserves_settled_trade_and_capital(self):
        active, account, _, stats, manifest, _ = self.prepare()
        bot = CouncilPaperBot(self.symbol,20,20,True,str(active / self.old_state.name),lambda *a: {"paper": True},5)
        opened = bot.council_open("V8.4",plan(),vote(),100.,900,300,300,0,5,20,True)
        self.assertIsNotNone(opened)
        self.assertLessEqual(opened["risk_usdt"], 1.5)
        bot.acknowledge_event(opened)
        closed = bot.check_price(98.9)
        apply_council_account_event(account,str(active / ACCOUNT_NAME),closed,"close")
        bot.acknowledge_event(closed)
        save_json(str(active / LEDGER_NAME), [opened, closed])
        restarted = CouncilPaperBot(self.symbol,20,20,True,str(active / self.old_state.name),lambda *a: {"paper": True},5)
        self.assertIsNone(restarted.position)
        self.assertGreater(restarted.symbol_pause_until,0)
        _, again, trades, again_stats, again_manifest, created = self.prepare(1000,1800)
        self.assertFalse(created)
        self.assertEqual(again["starting_balance"], 300)
        self.assertAlmostEqual(again["realized_pnl"], closed["pnl"])
        self.assertEqual(again_stats, stats)
        self.assertEqual(again_manifest, manifest)
        self.assertEqual(len(trades), 2)

    def test_reset_guard_only_subsequent_closed_bar(self):
        self.assertFalse(entry_after_reset(600,601))
        self.assertFalse(entry_after_reset(601,601))
        self.assertTrue(entry_after_reset(900,601))

    def test_live_and_bad_capital_fail_closed(self):
        with self.assertRaises(RuntimeError): self.prepare(paper=False)
        with self.assertRaises(ValueError): self.prepare(float("nan"))
        self.assertFalse((self.root / ACCOUNT_EPOCH).exists())

    def test_incomplete_or_corrupt_epoch_not_overwritten(self):
        active,_,_,_,_,_ = self.prepare()
        (active / LEDGER_NAME).write_text("not json")
        with self.assertRaises(ValueError): self.prepare()
        self.assertEqual((active / LEDGER_NAME).read_text(),"not json")

    def test_failed_snapshot_publication_retries_cleanly(self):
        with patch("trading.paper_account_epoch.os.rename",side_effect=OSError("disk full")):
            with self.assertRaises(OSError): self.prepare()
        self.assertFalse((self.root / ACCOUNT_EPOCH).exists())
        self.assertTrue(self.prepare()[-1])


if __name__ == "__main__": unittest.main()
