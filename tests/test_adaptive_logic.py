"""Offline Telegram handler checks: real poll_commands body, no live network/order calls."""
import ast
import asyncio
import copy
import inspect
import unittest
from types import SimpleNamespace

import run_bot

SYMBOLS = [f"{s}/USDT:USDT" for s in ("BTC", "SOL", "XAU", "CL")]


class LogicCommandTest(unittest.IsolatedAsyncioTestCase):
    def make_handler(self, updates, active=True):
        # Extract the actual nested handler without starting the exchange loop.
        main = ast.parse(inspect.getsource(run_bot.main)).body[0]
        poll = next(node for node in main.body if isinstance(node, ast.AsyncFunctionDef)
                    and node.name == "poll_commands")
        bind = ast.parse("def bind():\n    update_offset = 0\n    stats_started_at = 1\n").body[0]
        bind.body.extend([poll, ast.Return(ast.Name("poll_commands", ast.Load()))])
        module = ast.fix_missing_locations(ast.Module(body=[bind], type_ignores=[]))
        queue = asyncio.Queue()
        account = {"starting_balance": 300., "realized_pnl": 7.}
        trades = [{"event": "CLOSE", "position_id": "test", "timestamp": 2.0, "pnl": 7.}]
        calls = []
        def fake_telegram(method, fields):
            calls.append(method)
            self.assertEqual(method, "getUpdates")
            return {"result": updates}
        bots = {symbol: SimpleNamespace(_required_quality=lambda: 65.)
                for symbol in SYMBOLS}
        ns = dict(vars(run_bot), queue=queue, telegram_enabled=True, telegram_api=fake_telegram,
                  chat_id="owner", symbols=SYMBOLS, paper=True, council_active=active,
                  max_positions=2, leverage=20, margin=20., risk_usdt=5.,
                  paper_account=account, exchange_id="bitget", trades=trades, bots=bots)
        exec(compile(module, "<offline poll_commands>", "exec"), ns)
        return ns["bind"](), queue, account, trades, calls

    @staticmethod
    def update(i, text, chat="owner"):
        return {"update_id": i, "message": {"chat": {"id": chat}, "text": text}}

    async def test_logic_help_read_only(self):
        fn, queue, account, trades, calls = self.make_handler([
            self.update(1, "/logic", "other-chat"),
            self.update(2, "/logic"),
            self.update(3, "/help")])
        prior = copy.deepcopy([account, trades])
        await fn()
        messages = []
        while not queue.empty():
            item = queue.get_nowait()
            self.assertEqual(item["kind"], "text")
            self.assertLessEqual(len(item["text"]), 3500)
            messages.append(item["text"])
        report = "\n".join(messages)
        self.assertEqual(report.count("ADAPTIVE COUNCIL — STRATEGY LOGIC"), 1)
        self.assertIn("/logic —", report)
        for text in ("V9.3H-SK", "V9.3S", "V8.4", "2/3", "NOT a voter",
                     "BTC: Simple / Simple / SMC84", "XAU: Special K / Strict SMC92 / SMC84",
                     "TP 1.8R single", "TP2 2.5R", "TP2 2.1R", "max 2 positions",
                     "300.00 USDT", "PAPER", "read-only", "CL 65"):
            self.assertIn(text, report)
        self.assertEqual([account, trades], prior)
        self.assertEqual(calls, ["getUpdates"])

    async def test_logic_shadow_not_claim_active(self):
        fn, queue, *_ = self.make_handler([self.update(1, "/logic")], active=False)
        await fn()
        report = "\n".join(queue.get_nowait()["text"] for _ in range(queue.qsize()))
        self.assertIn("SHADOW ONLY", report)
        self.assertIn("Council is advisory only", report)
