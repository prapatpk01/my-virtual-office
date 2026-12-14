"""EMA Hybrid BeSight runtime — 15M confirmation / 5M execution.

A = EMA8/13 cross + 15M RSI/SMA confirmation
B = precision pullback reclaim / strict micro BOS + 5M RSI/SMA confirmation
C = Bollinger + MACD + KDJ trend-aligned reversal confirmation
D = MA5/MA20 trend pullback + candle/volume confirmation
E = MACD cross/divergence + Volume + Price Action confirmation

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
    """Normalize inherited alert text to the active V2.5 strategy and remove stale HMA context."""
    text = _BASE_RUNTIME_TEXT(text)
    if not isinstance(text, str):
        return text

    text = re.sub(
        r"EMA Hybrid A\+B QUALITY V2\.1",
        "EMA Hybrid A+B+C+D+E QUALITY V2.5",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\bA\+B QUALITY V2\.1\b",
        "A+B+C+D+E QUALITY V2.5",
        text,
        flags=re.IGNORECASE,
    )

    cleaned = []
    for line in text.splitlines():
        plain = line.replace("`", "").strip()
        # Legacy inherited HMA line. EMA Hybrid V2.6 uses 1H directional bias and 15M execution.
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

    async def _build_stats_report(self) -> str:
        """Add Setup C/D/E attribution to the existing A/B advanced stats."""
        report = await super()._build_stats_report()
        if not self.cfg.paper:
            return report

        now = datetime.now(timezone.utc)
        month_start = int(datetime(now.year, now.month, 1, tzinfo=timezone.utc).timestamp() * 1000)
        month_rows = [r for r in self.ema_journal if int(r.get("close_ms") or 0) >= month_start]

        def metrics(block: list[dict]):
            wins = sum(1 for r in block if float(r.get("pnl") or 0.0) > 0)
            net = sum(float(r.get("pnl") or 0.0) for r in block)
            gross_win = sum(float(r.get("pnl") or 0.0) for r in block if float(r.get("pnl") or 0.0) > 0)
            gross_loss = abs(sum(float(r.get("pnl") or 0.0) for r in block if float(r.get("pnl") or 0.0) < 0))
            pf = gross_win / gross_loss if gross_loss > 1e-12 else (float("inf") if gross_win > 0 else 0.0)
            wr = wins / len(block) * 100.0 if block else 0.0
            pf_text = "∞" if pf == float("inf") else f"{pf:.2f}"
            return wr, pf_text, net

        specs = (
            (
                "C BOLL/MACD/KDJ",
                lambda r: str(r.get("setup") or "") == "C_BOLL_MACD_KDJ"
                or "BOLL_MACD_KDJ_" in str(r.get("trigger") or "").upper(),
            ),
            (
                "D MA5/MA20",
                lambda r: str(r.get("setup") or "") == "D_MA5_MA20"
                or "MA5_MA20_" in str(r.get("trigger") or "").upper(),
            ),
            (
                "E MACD/VOLUME",
                lambda r: str(r.get("setup") or "") == "E_MACD_VOLUME"
                or "MACD_VOLUME_" in str(r.get("trigger") or "").upper(),
            ),
        )

        extra_lines = []
        for label, predicate in specs:
            block = [r for r in month_rows if predicate(r)]
            if not block:
                continue
            wr, pf_text, net = metrics(block)
            extra_lines.append(f"{label:16s} {len(block)} | {wr:.0f}% WR | PF {pf_text} | ${net:+.2f}")

        if not extra_lines:
            return report

        lines = report.splitlines()
        section = next((i for i, line in enumerate(lines) if line.startswith("BY SETUP —")), None)
        if section is None:
            return report

        insert_at = section + 2
        while insert_at < len(lines) and lines[insert_at] != "":
            if lines[insert_at].startswith("(no completed"):
                lines.pop(insert_at)
                continue
            insert_at += 1
        for line in extra_lines:
            lines.insert(insert_at, line)
            insert_at += 1
        return "\n".join(lines)

    async def start(self):
        problems = self.cfg.validate_live()
        if problems:
            raise RuntimeError("Cannot start: " + "; ".join(problems))
        if not self.cfg.paper and not await self.client.ensure_hedge_mode():
            raise RuntimeError("Could not confirm OKX hedge mode.")

        balance = await self.client.fetch_balance_usdt()
        _LOG.info(
            "=== EMA HYBRID BESIGHT 1H CONFIRM / 5M ENTRY [%s] symbols=%s margin=$%.2f "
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
                f"📈 *EMA Hybrid — BeSight 1H/5M | {mode}*\n"
                f"Symbols: `{', '.join(self.cfg.symbols)}`\n"
                f"Balance: `{balance:.2f}` USDT | Margin `${self.cfg.margin_per_position_usd:.2f}`/position "
                f"| Leverage `x{self.cfg.leverage}` | Max `{self.cfg.max_positions}` positions\n\n"
                "1H Confirmation: LONG Close>SMA14 + RSI14>SMARSI14 + SMA slope UP | "
                "SHORT Close<SMA14 + RSI14<SMARSI14 + SMA slope DOWN\n"
                "5M Entry: BeSight A EMA8/13 fresh cross | B EMA13 pullback/reclaim | "
                "C Micro BOS + retest (OR entry routes)\n"
                "5M Entry direction must align with 1H confirmation; 15M is context only\n"
                f"SL: Structure + `{self.strat.SL_BUFFER_ATR:.2f} ATR` buffer | "
                f"Gate `{self.strat.SL_MIN_PCT*100:.2f}%–{self.strat.SL_MAX_PCT*100:.2f}%`\n"
                f"TP1: `+{self.TP1_R:.1f}R` → trim `{self.TP1_TRIM_PCT*100:.0f}%` → "
                f"SL `BE+{self.TP1_LOCK_R:.2f}R`\n"
                f"TP2: 5M swing/liquidity target, minimum `{self.strat.TP2_MIN_RR:.1f}R` "
                f"(fallback `{self.strat.TP2_FALLBACK_R:.1f}R`)\n"
                "No 15M directional filter | Crypto entries 24/7 | XAU/XAG/CL entries 24/5 | "
                "Open positions managed 24/7\n"
                "Telegram: Entry + Setup A/B/C + TP1 + TP2/SL/TP1_LOCK alerts"
            )

        _LOG.info(
            "EMA Hybrid BeSight active: 1H confirmation / 5M entry, "
            "A/B/C BeSight triggers, structure SL, TP1 trim and TP2 liquidity target, "
            "1H RSI/SMARSI confirmation, 5M BeSight entry routes, guaranteed entry alerts, SL sanity, metal correlation guard and await-compat"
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
