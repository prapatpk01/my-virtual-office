"""EMA Hybrid BeSight V2.6 runtime — 1H bias / 5M entry / 15M quality.

1H EMA5/9 + RSI14/SMARSI14 directional bias
5M EMA8/13 fresh crossover aligned with 1H bias
15M Structure + MACD + CHOP14 + ADX14 dynamic context score (60/100 minimum)

Keeps the proven EMA Hybrid runtime/journal/Telegram lifecycle code in main_core.py,
plus XAU/XAG correlation protection and sync/async client compatibility.
"""
from __future__ import annotations

import asyncio
import inspect
import os
import re
import signal
from datetime import datetime, timezone

import main_core as core
import strategy as besight_strategy
from spike_reversal_guard import analyze_spike_reversal
from entry_alert_guard import EntryAlertGuardMixin
from fx_session import fx_entry_session, format_next_open

_LOG = core._LOG


# Extend the existing runtime attribution without rewriting main_core.py.
_BASE_SETUP_KEY = core._setup_key_from_trigger
_BASE_SETUP_LABEL = core._setup_label_from_trigger
_BASE_SETUP_TEXT = core._setup_label_from_text
_BASE_RUNTIME_TEXT = core._ema_runtime_text


def _setup_key_from_trigger(trigger: str) -> str:
    t = str(trigger or "").upper()
    if "MACD_VOLUME_" in t:
        return "E_MACD_VOLUME"
    if "MA5_MA20_" in t:
        return "D_MA5_MA20"
    if "BOLL_MACD_KDJ_" in t:
        return "C_BOLL_MACD_KDJ"
    return _BASE_SETUP_KEY(trigger)


def _setup_label_from_trigger(trigger: str) -> str:
    key = _setup_key_from_trigger(trigger)
    if key == "E_MACD_VOLUME":
        return "E · MACD+VOLUME CONFIRM"
    if key == "D_MA5_MA20":
        return "D · MA5/MA20 TREND PULLBACK"
    if key == "C_BOLL_MACD_KDJ":
        return "C · BOLL+MACD+KDJ REVERSAL"
    return _BASE_SETUP_LABEL(trigger)


def _setup_label_from_text(text: str) -> str | None:
    upper = str(text or "").upper()
    if "MACD_VOLUME_" in upper:
        return "E · MACD+VOLUME CONFIRM"
    if "MA5_MA20_" in upper:
        return "D · MA5/MA20 TREND PULLBACK"
    if "BOLL_MACD_KDJ_" in upper:
        return "C · BOLL+MACD+KDJ REVERSAL"
    return _BASE_SETUP_TEXT(text)


def _v25_runtime_text(text: str) -> str:
    """Normalize inherited alert text to EMA Hybrid BeSight V2.6 and remove stale HMA context."""
    text = _BASE_RUNTIME_TEXT(text)
    if not isinstance(text, str):
        return text

    text = re.sub(
        r"EMA Hybrid A\+B QUALITY V2\.1",
        "EMA Hybrid BeSight V2.6",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bA\+B QUALITY V2\.1\b",
        "BeSight V2.6",
        text,
        flags=re.IGNORECASE,
    )

    cleaned = []
    for line in text.splitlines():
        plain = line.replace("`", "").strip()
        # Legacy inherited HMA line; V2.6 uses 1H bias, 5M entry and 15M quality context.
        if plain.startswith("4H ") and "1H Q" in plain:
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


core._setup_key_from_trigger = _setup_key_from_trigger
core._setup_label_from_trigger = _setup_label_from_trigger
core._setup_label_from_text = _setup_label_from_text
core._ema_runtime_text = _v25_runtime_text


class Bot(EntryAlertGuardMixin, core.Bot):
    # Apply the FX 24/5 calendar only to commodity symbols. Crypto remains 24/7.
    COMMODITY_SESSION_ROOTS = {"XAU", "XAG", "CL"}

    async def _handle_cmd(self, cmd):
        """Refresh trade statistics from the configured source on demand."""
        if cmd == "/restats":
            if self.cfg.paper:
                # Reload the PAPER journal from persistent storage before reporting.
                self.ema_journal = self._load_ema_journal()
                _LOG.info("[RESTATS] reloaded %d PAPER trades from %s", len(self.ema_journal), self._ema_journal_path)
                await self.tg.send_text(
                    "🔄 *PAPER trade stats refreshed*\n"
                    f"Journal records loaded: `{len(self.ema_journal)}`"
                )
            else:
                await self.tg.send_text(
                    "🔄 *Refreshing trade statistics*\n"
                    "Source: OKX trade history (fresh query)."
                )
            report = await self._build_stats_report()
            await self.tg.send_text(report)
            return
        return await super()._handle_cmd(cmd)

    async def _look_for_entry(self, symbol: str, st: dict):
        """Gate only new commodity entries; crypto scans remain 24/7."""
        root = str(symbol).split("/")[0].upper()
        if not self.fx_24_5_enabled or root not in self.COMMODITY_SESSION_ROOTS:
            return await super()._look_for_entry(symbol, st)

        session = fx_entry_session(preopen_hours=self.fx_preopen_hours)
        if self._fx_session_status != session.status:
            self._fx_session_status = session.status
            if session.entries_allowed:
                _LOG.info(
                    "[COMMODITY SESSION] new entries enabled now_ny=%s",
                    session.now_ny.isoformat(),
                )
                await self.tg.send_text(
                    "🟢 *Commodity Entry Session — ACTIVE*\n"
                    "XAU / XAG / CL entries enabled. Crypto remains 24/7; "
                    "all open positions are managed 24/7."
                )
            else:
                next_open = format_next_open(session)
                _LOG.info(
                    "[COMMODITY SESSION] new entries paused until %s",
                    next_open,
                )
                await self.tg.send_text(
                    "😴 *Commodity Entry Session — PAUSED*\n"
                    "New XAU / XAG / CL entries are paused for the FX weekend.\n"
                    "Crypto entries and management of all open positions continue 24/7.\n"
                    f"Commodity entries resume: `{next_open}`."
                )

        if not session.entries_allowed:
            self._view[symbol] = (
                f"COMMODITY SESSION CLOSED | no new {root} entries | "
                f"resume {format_next_open(session)} | positions managed 24/7"
            )
            return

        return await super()._look_for_entry(symbol, st)
    METAL_CORR_GUARD = os.getenv("EMA_METAL_CORR_GUARD", "true").strip().lower() in {
        "1", "true", "yes", "on",
    }

    def __init__(self):
        super().__init__()
        self.fx_24_5_enabled = os.getenv("FX_24_5_ENABLED", "true").strip().lower() in {
            "1", "true", "yes", "on",
        }
        try:
            self.fx_preopen_hours = max(0, min(int(os.getenv("FX_PREOPEN_HOURS", "4")), 23))
        except (TypeError, ValueError):
            self.fx_preopen_hours = 4
        self._fx_session_status = None
        self._ema_alert_logger = _LOG
        self._install_client_await_compat()
        self.strat.correlation_guard = self._metal_correlation_blocked
        self._cooldown_seconds = max(60, int(os.getenv('EMA_SYMBOL_COOLDOWN_MINUTES', '30')) * 60)
        self._cooldown_path = os.path.join(self.cfg.state_dir, 'symbol_cooldowns.json')
        self._symbol_cooldowns = self._load_symbol_cooldowns()

    async def _entry_frames(self, symbol: str):
        """Observe closed-candle strategy-library signals without affecting live entries."""
        frames = await super()._entry_frames(symbol)
        try:
            from strategy_library import StrategyLibrary
            import json
            import os
            df5, df15, df1h, df4h = frames
            if not hasattr(self, "_strategy_library"):
                self._strategy_library = StrategyLibrary()
                self._strategy_library_last_bar = {}
                self._strategy_library_pending = {}
                self._strategy_library_path = os.path.join(self.cfg.state_dir, "strategy_library_paper.jsonl")
            if df5 is None or len(df5) < 50:
                return frames
            bar_key = df5.index[-1].isoformat() if hasattr(df5.index[-1], "isoformat") else str(df5.index[-1])
            if self._strategy_library_last_bar.get(symbol) == bar_key:
                return frames
            self._strategy_library_last_bar[symbol] = bar_key
            price = float(df5.close.iloc[-1])
            pending = self._strategy_library_pending.setdefault(symbol, [])
            for item in list(pending):
                item["_remaining"] = int(item.get("_remaining", 12)) - 1
                if item["_remaining"] <= 0:
                    direction = 1.0 if item["direction"] == "LONG" else -1.0
                    item["forward_return_pct"] = direction * (price / item["price"] - 1.0) * 100.0
                    item["forward_bars"] = 12
                    item["outcome"] = "UP" if item["forward_return_pct"] > 0 else "DOWN" if item["forward_return_pct"] < 0 else "FLAT"
                    item.pop("_remaining", None)
                    os.makedirs(self.cfg.state_dir, exist_ok=True)
                    with open(self._strategy_library_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"type": "outcome", **item}, separators=(",", ":")) + chr(10))
                    pending.remove(item)
            signals = self._strategy_library.evaluate(symbol, df5, df15, df1h)
            for signal in signals:
                row = signal.to_dict()
                row["_remaining"] = 12
                pending.append(row)
                os.makedirs(self.cfg.state_dir, exist_ok=True)
                with open(self._strategy_library_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"type": "signal", **signal.to_dict()}, separators=(",", ":")) + chr(10))
                _LOG.info("[STRATEGY LIBRARY PAPER] %s %s %s confidence=%.1f data=%s",
                          symbol, signal.strategy_id, signal.direction, signal.confidence, signal.data_quality)
        except Exception as exc:
            _LOG.warning("[%s] strategy library paper observer unavailable: %s", symbol, exc)
        return frames

    def _install_client_await_compat(self) -> None:
        """Wrap legacy sync helpers so awaited EMA lifecycle code is safe."""
        quantize = getattr(self.client, "quantize_amount", None)
        if callable(quantize) and not inspect.iscoroutinefunction(quantize):
            async def _quantize_amount(*args, __fn=quantize, **kwargs):
                result = __fn(*args, **kwargs)
                if result is None:
                    _LOG.warning("[EMA COMPAT] quantize_amount returned None; using zero-sized result")
                    return 0.0, 0.0
                return result
            self.client.quantize_amount = _quantize_amount
            _LOG.info("[EMA COMPAT] wrapped sync quantize_amount as awaitable")

        move_sl = getattr(self.client, "move_sl_to_breakeven", None)
        if callable(move_sl) and not inspect.iscoroutinefunction(move_sl):
            async def _move_sl_to_breakeven(*args, __fn=move_sl, **kwargs):
                result = __fn(*args, **kwargs)
                return bool(result) if result is not None else False
            self.client.move_sl_to_breakeven = _move_sl_to_breakeven
            _LOG.info("[EMA COMPAT] wrapped sync move_sl_to_breakeven as awaitable")

    async def _entry_frames(self, symbol: str):
        frames = await super()._entry_frames(symbol)
        for frame in frames:
            try:
                frame.attrs["symbol"] = symbol
            except Exception:
                pass

        # Independent research observer: no order, risk, or production strategy writes.
        try:
            if not hasattr(self, "_besight_improved_paper"):
                from besight_improved_paper import BeSightImprovedPaperObserver
                self._besight_improved_paper = BeSightImprovedPaperObserver(
                    self.cfg.state_dir, self.cfg.strategy_config(), type(self.strat)
                )
                _LOG.info(
                    "[BESIGHT IMPROVED PAPER] initialized | 1H=HMA16/32+Structure+RSI | "
                    "15M=Structure+EMA20+ADX+CHOP | 5M=existing BeSight trigger | "
                    "journal=%s/besight_improved_paper.jsonl",
                    self.cfg.state_dir,
                )
            df5, df15, df1h, df4h = frames
            self._besight_improved_paper.observe(symbol, df5, df15, df1h, df4h)
        except Exception as exc:
            _LOG.warning("[%s] BeSight Improved PAPER observer unavailable: %s", symbol, exc)

        return frames

    def _load_symbol_cooldowns(self) -> dict:
        import json
        try:
            with open(self._cooldown_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return {str(k): float(v) for k, v in data.items()}
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return {}

    def _save_symbol_cooldowns(self) -> None:
        import json
        os.makedirs(self.cfg.state_dir, exist_ok=True)
        tmp = self._cooldown_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._symbol_cooldowns, f, separators=(",", ":"))
        os.replace(tmp, self._cooldown_path)

    def _symbol_cooldown_remaining(self, symbol: str) -> int:
        import time
        expiry = float(self._symbol_cooldowns.get(symbol) or 0.0)
        remaining = int(expiry - time.time())
        if remaining <= 0 and symbol in self._symbol_cooldowns:
            self._symbol_cooldowns.pop(symbol, None)
            self._save_symbol_cooldowns()
        return max(0, remaining)

    async def _report_close(self, symbol: str, st: dict, hint=None):
        import time
        # Set cooldown on every completed close path, including exchange-side SL/TP.
        self._symbol_cooldowns[symbol] = time.time() + self._cooldown_seconds
        self._save_symbol_cooldowns()
        return await super()._report_close(symbol, st, hint=hint)

    def _metal_correlation_blocked(self, symbol: str, side) -> bool:
        """Do not add XAU and XAG in the same direction at the same time."""
        remaining = self._symbol_cooldown_remaining(symbol)
        if remaining > 0:
            self._view[symbol] = f"COOLDOWN | re-entry blocked {remaining // 60}m {remaining % 60}s"
            return True

        if not self.METAL_CORR_GUARD:
            return False

        root = str(symbol).split("/")[0].upper()
        if root not in {"XAU", "XAG"}:
            return False

        peer_root = "XAG" if root == "XAU" else "XAU"
        peer_symbol = next(
            (s for s in self.cfg.symbols if str(s).split("/")[0].upper() == peer_root),
            None,
        )
        if not peer_symbol:
            return False

        peer_pos = (self.state.get(peer_symbol) or {}).get("pos") or {}
        peer_side = str(peer_pos.get("side") or "").lower()
        wanted = str(getattr(side, "value", side) or "").lower()
        blocked = peer_side in {"long", "short"} and peer_side == wanted

        if blocked:
            self._view[symbol] = (
                f"CORR BLOCK | {root} {wanted.upper()} blocked because "
                f"{peer_root} {peer_side.upper()} is already open"
            )
            _LOG.info(
                "[%s] correlation block: %s %s already open",
                symbol, peer_root, peer_side.upper(),
            )
        return blocked

    async def _manage(self, symbol: str, st: dict):
        pos = st.get("pos") or {}
        side_txt = str(pos.get("side") or "").lower()
        if side_txt in {"long", "short"}:
            try:
                df5, df15, _df1h, _df4h = await self._entry_frames(symbol)
                side = besight_strategy.Side.LONG if side_txt == "long" else besight_strategy.Side.SHORT
                guard = analyze_spike_reversal(df15, df5, side_txt)
                warning, detail = bool(guard["confirmed"]), str(guard["detail"])
                if warning:
                    # Confirm both timeframe signals, then close only this position via reduce-only.
                    live_amount = await self.client.fetch_position_amount(symbol, side_txt)
                    if live_amount > 0:
                        ticker = await self.client.fetch_ticker(symbol)
                        exit_price = float((ticker or {}).get("last") or 0.0)
                        if exit_price > 0:
                            close_side = "sell" if side_txt == "long" else "buy"
                            order = await self.client.create_order(
                                symbol, close_side, live_amount, pos_side=side_txt, reduce_only=True
                            )
                            row = self._paper_trade_finalize(symbol, pos, order, "EARLY_REVERSAL")
                            await self._send_exit_alert(symbol, pos, "EARLY_REVERSAL", exit_price, row)
                            self._save_state()
                            _LOG.warning(
                                "[%s] EARLY_REVERSAL close side=%s amount=%.8g price=%.8g | %s",
                                symbol, side_txt, live_amount, exit_price, detail,
                            )
                            return await self._report_close(symbol, st, hint="EARLY_REVERSAL")
                elif pos.get("ema_mtf_reversal_warned"):
                    pos.pop("ema_mtf_reversal_warned", None)
                    self._save_state()
            except Exception as exc:
                _LOG.warning("[%s] standalone spike-reversal guard unavailable: %s", symbol, exc)
        return await super()._manage(symbol, st)

    async def start(self):
        problems = self.cfg.validate_live()
        if problems:
            raise RuntimeError("Cannot start: " + "; ".join(problems))
        if not self.cfg.paper and not await self.client.ensure_hedge_mode():
            raise RuntimeError("Could not confirm OKX hedge mode.")

        balance = await self.client.fetch_balance_usdt()
        _LOG.info(
            "=== EMA HYBRID MULTI-ENGINE [%s] mode=MULTI engines=BESIGHT,MTF_STACK,MA_CROSS shared_risk=BeSight symbols=%s margin=$%.2f "
            "leverage=x%d max_pos=%d balance=%.2f ===",
            "PAPER" if self.cfg.paper else "LIVE",
            self.cfg.symbols,
            self.cfg.margin_per_position_usd,
            self.cfg.leverage,
            self.cfg.max_positions,
            balance,
        )

        await self._reconcile_startup()
        self._running = True

        if self.tg.enabled:
            asyncio.create_task(self._command_loop())
            mode = "PAPER" if self.cfg.paper else "LIVE"
            await self.tg.send_text(
                f"📈 *EMA Hybrid Multi-Engine V1.1 | {mode}*\n"
                "Engines: BESIGHT, MTF_STACK, MA_CROSS | Shared Risk: BeSight\n"
                "Mode: MULTI\n"
                f"Symbols: {', '.join(self.cfg.symbols)}\n"
                f"Balance: {balance:.2f} USDT | Margin {self.cfg.margin_per_position_usd:.2f}/position "
                f"| Leverage x{self.cfg.leverage} | Max {self.cfg.max_positions} positions\n\n"
                "ENGINE 1 — BESIGHT (ACTIVE)\n"
                "1H EMA5/9 + RSI/SMARSI bias | 15M context quality >=60 | 5M dynamic entry score >=50\n"
                "PAPER CANDIDATE — BESIGHT_IMPROVED (NO ORDERS)\n"
                "1H HMA16/32 + slope + Market Structure + RSI14>50/<50 | 15M Structure + EMA20 + ADX14 + CHOP14 (quality >=60) | 5M existing BeSight entry trigger\n"
                "Parallel paper journal: besight_improved_paper.jsonl | TP1 1.22R (70%) | BE+0.15R | TP2 1.68R (30%)\n"
                "ENGINE 2 — MTF STACK\n"
                "4H close vs EMA200 | 1H ADX/DI + CHOP + RSI filter | 5M fresh EMA8/13 crossover\n"
                "ENGINE 3 — MA CROSSOVER\n"
                "Configurable SMA/EMA/WMA/RMA/VWMA | closed-candle cross | swing SL | Fixed/ATR TP1+TP2\n"
                "SHARED RISK MANAGER\n"
                "Common sizing, leverage, margin, position limits, execution and position protection\n"
                "Crypto entries 24/7 | XAU/XAG/CL entries 24/5 | Open positions managed 24/7\n"
                "Telegram: Engine ID + Entry + SL/TP levels + TP1/TP2/SL/BE alerts"
            )

        _LOG.info(
            "EMA Hybrid Multi-Engine active: BESIGHT + MTF_STACK + MA_CROSS; shared risk=BeSight; "
            "active BESIGHT: 1H EMA5/9 + RSI/SMARSI; separate BESIGHT_IMPROVED PAPER candidate: 1H HMA16/32 + structure + RSI, "
            "15M structure/EMA20/ADX/CHOP quality, 5M existing entry trigger; MTF_STACK and MA_CROSS unchanged; "
            "shared Risk Manager and Execution unchanged"
        )


async def _main():
    bot = Bot()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.ensure_future(bot.stop()))
        except (NotImplementedError, AttributeError):
            pass
    await bot.start()
    try:
        await bot.run_forever()
    finally:
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(_main())
