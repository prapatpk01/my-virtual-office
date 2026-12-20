"""Isolate actual Telegram methods from optional chart/strategy dependencies."""
import ast
import asyncio
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from ema_hybrid_bot.bitget_preflight import Result


def actual_method(name):
    source = Path(__file__).resolve().parents[1] / "ema_hybrid_bot/main.py"
    tree = ast.parse(source.read_text())
    bot = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Bot")
    method = next(n for n in bot.body if isinstance(n, ast.AsyncFunctionDef) and n.name == name)
    namespace = {"asyncio": asyncio}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
    return namespace[name]


class BalanceCommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_balance_dispatch_uses_read_only_probe(self):
        bot = types.SimpleNamespace(
            cfg=types.SimpleNamespace(exchange_id="bitget", paper=True),
            client=types.SimpleNamespace(fetch_balance_usdt=AsyncMock(return_value=10000)),
            tg=types.SimpleNamespace(send_text=AsyncMock()))
        probe = AsyncMock(return_value=Result("ok", "USDT-FUTURES"))
        with patch.dict(sys.modules, {"bitget_preflight": types.SimpleNamespace(run_probe=probe)}):
            await actual_method("_handle_cmd")(bot, "/balance")
        probe.assert_awaited_once_with(account_only=True)
        self.assertIn("PAPER simulator: 10,000.0000", bot.tg.send_text.await_args.args[0])
        self.assertIn("BITGET REAL", bot.tg.send_text.await_args.args[0])

    async def test_command_loop_rejects_unconfigured_chat(self):
        bot = types.SimpleNamespace(cfg=types.SimpleNamespace(telegram_chat_id="123"),
                                    _running=True, _tg_offset=0, _handle_cmd=AsyncMock())
        async def get_updates(offset):
            bot._running = False
            return [{"update_id": 1, "message": {"chat": {"id": 999}, "text": "/balance"}},
                    {"update_id": 2, "message": {"chat": {"id": 123}, "text": "/balance@bot"}}]
        bot.tg = types.SimpleNamespace(get_updates=get_updates)
        await actual_method("_command_loop")(bot)
        bot._handle_cmd.assert_awaited_once_with("/balance")
        self.assertEqual(bot._tg_offset, 2)
