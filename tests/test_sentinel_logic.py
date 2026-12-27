import asyncio
import unittest
from unittest.mock import AsyncMock, Mock, patch

from trading import sentinel_v51_config as cfg
from trading.telegram_notifier import TelegramNotifier
from trading.sentinel_logic import render_logic


def config(**changes):
    result = {
        "sentinel_display_version": cfg.ACTIVE_VERSION, "paper": True,
        "symbols": ["BTC/USDT:USDT", "SOL/USDT:USDT", "XAU/USDT:USDT", "CL/USDT:USDT"],
        "margin_mode": "cross", "max_positions": 2, "leverage": 20,
        "fx_sleep_mode": True, "fx_early_open_hours": 4,
        "fx_market_open_hour": 17, "fx_market_close_hour": 17, "interval": 60,
        "telegram_token": "not-for-display", "api_secret": "also-not-for-display",
    }
    result.update(changes)
    return result


class LogicCommandTest(unittest.TestCase):
    def notifier(self):
        forbidden = Mock(side_effect=AssertionError("Read-only command called trading state"))
        with patch.object(TelegramNotifier, "_load_stats_reset"):
            notifier = TelegramNotifier("test", "0", get_state_fn=forbidden,
                                        get_stats_fn=forbidden, get_insights_fn=forbidden,
                                        start_bot_fn=forbidden, stop_bot_fn=forbidden)
        notifier.get_okx_stats_fn = AsyncMock(side_effect=AssertionError("Exchange queried"))
        notifier._send = AsyncMock(return_value=True)
        return notifier, forbidden

    def test_production_factory_and_actual_command_handler(self):
        import run_strategy_router as router
        n, forbidden = self.notifier()
        c = config()
        original = c.copy()
        with patch.object(router, "_BASE_MAKE_TELEGRAM", return_value=n):
            actual = router.run_bot._make_telegram(c)
        self.assertIs(actual, n)
        self.assertEqual(c, original)
        self.assertEqual(n.get_logic_fn(), render_logic(c))
        asyncio.run(n._handle_command("/logic@SentinelBot"))
        n._send.assert_awaited_once_with(render_logic(c), parse_mode="")
        forbidden.assert_not_called()
        n.get_okx_stats_fn.assert_not_awaited()
        self.assertIsNone(n._stats_reset_baseline)
        self.assertIsNone(n._stats_reset_at)
        n._send.reset_mock()
        asyncio.run(n._handle_command("/help"))
        self.assertIn("/logic", n._send.call_args.args[0])

    def test_summary_actual_policy_and_safe_config(self):
        c = config(max_positions=4, leverage=25)
        t = render_logic(c)
        for expected in ("SENTINEL V5.2", "PAPER", "DONCHIAN MOMENTUM", "EMA/FIB PULLBACK",
                         "ADX14 ≥20 OR RVOL20 ≥1.15", "neutral allowed", "0.618–0.786",
                         "0.20R", "90s", "Donchian priority", "veto", "1.5R (50%)",
                         "BE+0.15R", "Chandelier H1 (22/3 ATR)", "not a fixed TP2",
                         "48h", "0.5% equity", "margin ≤$20", "≤x20", "max 2 positions",
                         "Daily loss gate 2%", "cooldown 30 min", "BTC/SOL 24/7",
                         "retired for entries", "CL/USDT:USDT"):
            self.assertIn(expected, t)
        self.assertNotIn("not-for-display", t)
        self.assertNotIn("also-not-for-display", t)
        self.assertLess(len(t), 4096)
        self.assertIn("max 1 positions", render_logic(config(max_positions=1)))
        self.assertIn("≤x8", render_logic(config(leverage=8)))
        self.assertIn("gate disabled", render_logic(config(fx_sleep_mode=False)))
        self.assertIn("unavailable", render_logic(config(paper=False)))
        self.assertIn("unavailable", render_logic(config(sentinel_display_version=cfg.VERSION)))

    def test_unconfigured_notifier_is_honest(self):
        n, forbidden = self.notifier()
        asyncio.run(n._handle_command("/logic"))
        n._send.assert_awaited_once_with(
            "Strategy logic summary unavailable for this runner.", parse_mode="")
        forbidden.assert_not_called()


if __name__ == "__main__":
    unittest.main()
