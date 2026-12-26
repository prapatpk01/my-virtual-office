"""PAPER account epoch cannot reset LIVE or overwrite its own archive."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ema_hybrid_bot"))
import paper_epoch


class PaperEpochTests(unittest.TestCase):
    def fixture(self, path):
        env={"STATE_DIR":str(path), "PAPER_TRADING":"true", "EMA_PAPER_RESET_ID":"fresh",
             "EMA_PAPER_START_BALANCE":"300", "SYMBOLS":"BTC/USDT:USDT,SOL/USDT:USDT"}
        (path/"hma_state.json").write_text(json.dumps({
          "BTC/USDT:USDT":{"pos":{"side":"long"}, "last_bar":"old","v31b":{"consumed_event":"old"}},
          "SOL/USDT:USDT":{"pending":{"order_id":"old"}}}))
        (path/"ema_hybrid_paper_account.json").write_text(json.dumps({
            "balance":{"USDT":9999}, "positions":{"BTC/USDT:USDT||long":{"amount":1}}}))
        (path/"ema_hybrid_trades.jsonl").write_text('{"pnl":5}\n')
        (path/"trade_journal.jsonl").write_text('{"pnl":5}\n')
        (path/"symbol_cooldowns.json").write_text('{"BTC/USDT:USDT":999999}')
        return env

    def test_archive_and_reset(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); env=self.fixture(root)
            originals={p.name:p.read_bytes() for p in root.iterdir()}
            info=paper_epoch.reset_if_requested(env)
            self.assertTrue(info["applied_now"])
            self.assertEqual(info["archived_positions"],["BTC/USDT:USDT"])
            self.assertEqual(info["archived_pending"],["SOL/USDT:USDT"])
            for name,payload in originals.items():
                self.assertEqual((root/"paper_archive"/"fresh"/name).read_bytes(),payload)
            account=json.loads((root/"ema_hybrid_paper_account.json").read_text())
            self.assertEqual(account["balance"],{"USDT":300})
            self.assertEqual(account["positions"],{})
            self.assertEqual((root/"ema_hybrid_trades.jsonl").read_bytes(), b"")
            self.assertEqual(json.loads((root/"symbol_cooldowns.json").read_text()),{})
            state=json.loads((root/"hma_state.json").read_text())
            self.assertTrue(all(set(row)=={"last_bar","pos"} and row["pos"] is None for row in state.values()))
            (root/"ema_hybrid_paper_account.json").write_text('{"balance":{"USDT":305},"positions":{}}')
            self.assertFalse(paper_epoch.reset_if_requested(env)["applied_now"])
            self.assertEqual(json.loads((root/"ema_hybrid_paper_account.json").read_text())["balance"]["USDT"],305)

    def test_crash_after_first_write_retry_does_not_rearchive(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); env=self.fixture(root)
            original=(root/"hma_state.json").read_bytes()
            atomic=paper_epoch._atomic
            def interrupted(path, data):
                if path == root/"ema_hybrid_trades.jsonl":
                    raise OSError("interrupted reset")
                atomic(path,data)
            with patch.object(paper_epoch,"_atomic",side_effect=interrupted):
                with self.assertRaises(OSError):
                    paper_epoch.reset_if_requested(env)
            self.assertTrue((root/"paper_archive"/"fresh"/"prepared.json").exists())
            self.assertFalse((root/"paper_archive"/"fresh"/"applied.json").exists())
            self.assertNotEqual((root/"hma_state.json").read_bytes(),original)
            self.assertTrue(paper_epoch.reset_if_requested(env)["applied_now"])
            self.assertEqual((root/"paper_archive"/"fresh"/"hma_state.json").read_bytes(),original)

    def test_live_and_invalid_capital_fail_before_touch(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); env=self.fixture(root)
            with self.assertRaises(RuntimeError):
                paper_epoch.reset_if_requested(dict(env,PAPER_TRADING="false"))
            with self.assertRaises(ValueError):
                paper_epoch.reset_if_requested(dict(env,EMA_PAPER_START_BALANCE="nan"))
            self.assertFalse((root/"paper_archive").exists())
