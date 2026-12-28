"""EMA Hybrid Adaptive 2-Engine runtime — 15M entry / 1H context.

1H HMA16/32 + slope + market structure + RSI14 directional bias
15M triple-MA trigger with 1H quality context
1H structure and quality context for SMC_ICT + MA_CROSS

Keeps the proven EMA Hybrid runtime/journal/Telegram lifecycle code in main_core.py,
plus XAU/XAG correlation protection and sync/async client compatibility.
"""
from __future__ import annotations

import asyncio
import inspect
import os
import pandas as pd
import signal
import time

from command_center_telemetry import heartbeat_loop
from datetime import datetime, timezone

import main_core as core
import strategy as strategy_module
from entry_alert_guard import EntryAlertGuardMixin
from adaptive_v2 import paper_required, quote_ok, risk_ok, strategy_version
from adaptive_v22 import execution_quality
from monitoring_v221 import MONITOR_VERSION, DecisionHistory, compact_decision, trend_health, position_risk
from telegram_poll_monitor import TelegramPollMonitor
from accounting_v21 import account_snapshot, entry_size, fill_metadata, VERSION
from paper_epoch import reset_if_requested
from fx_session import fx_entry_session, format_next_open
import primary_runtime as pr
from tri_core_display import name as display_name, logic_report
import bitget_real_history as real_history
from trend_hunter_v22.engine import health_review

_LOG = core._LOG


class Bot(EntryAlertGuardMixin, core.Bot):
    # Apply the FX 24/5 calendar only to commodity symbols. Crypto remains 24/7.
    COMMODITY_SESSION_ROOTS = {"XAU", "XAG", "CL"}

    async def _command_loop(self):
        """Poll Telegram and dispatch the command token, including /command@BotName."""
        while self._running:
            try:
                updates = await self.tg.get_updates(self._tg_offset + 1)
                for update in updates:
                    self._tg_offset = max(self._tg_offset, int(update.get("update_id", 0)))
                    msg = update.get("message") or update.get("edited_message") or {}
                    # Reject updates from unrelated chats before any command runs.
                    configured_chat = str(self.cfg.telegram_chat_id or "").strip()
                    if not configured_chat or str((msg.get("chat") or {}).get("id", "")) != configured_chat:
                        continue
                    raw = str(msg.get("text") or "").strip()
                    if not raw.startswith("/"):
                        continue
                    command = raw.split(maxsplit=1)[0].split("@", 1)[0].lower()
                    await self._handle_cmd(command)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _LOG.exception("[TG COMMAND LOOP] %s", exc)
                try:
                    await self.tg.send_text("⚠️ Telegram command error: " + str(exc)[:180])
                except Exception:
                    pass
                await asyncio.sleep(5)

    async def _handle_cmd(self, cmd):
        """Handle read-only operator commands; these never alter trading state."""
        cmd = str(cmd or "").strip().lower().split("@", 1)[0]

        if cmd in ("/help", "/start"):
            await self.tg.send_text(
                f"🤖 {display_name(self)} — Telegram Commands\n"
                "/help — แสดงคำสั่งทั้งหมด\n"
                "/logic — กลยุทธ์ Entry / Filter / Exit / Risk ของทุก Engine\n"
                "/status — สถานะสัญลักษณ์และการสแกน\n"
                "/positions — Position + PnL + TP + Health score\n"
                "/balance — แยกยอด PAPER และบัญชี Bitget จริง (read-only)\n"
                "/stats — สรุปผลเทรดแบบกระชับ\n"
                "/statsdetail — รายงานผลเทรดละเอียด\n"
                "/statsshadow — ประวัติ Shadow เดิม (ไม่เปิดใหม่)\n"
                "/xausignal — สถานะ XAUUSD Signal Only (แยกจาก EMA)\n"
                "/diagnostics — สถิติเหตุผลบล็อกสัญญาณและ Telegram (24h)\n"
                "/livecheck — ตรวจบัญชีจริง / open positions / pending / SL-TP plan\n"
                "/livehistory (/bitgetledger) — ประวัติ Position ปิดจริง 7 วัน\n"
                "/livefills — Fill เข้า/ออกจริง 7 วัน + fee / order ID\n"
                "/liveorders — Order history จริง 7 วัน\n"
                "/restats — ล้างสถิติ PAPER เดิมและเริ่ม Stats V2 ใหม่ (ไม่แตะ Position/Pending)\n"
                "/symbols — รายชื่อตลาดที่ติดตาม\n"
                "/mode — โหมด PAPER/LIVE และค่าความเสี่ยง\n\n"
                "คำสั่งไม่ส่งออร์เดอร์จริง; /restats ล้างเฉพาะสถิติ PAPER"
            )
            return

        if cmd == "/logic":
            report=logic_report(self)
            chunk=""
            for line in report.splitlines():
                if chunk and len(chunk)+len(line)+1>3500:
                    await self.tg.send_text(chunk)
                    chunk=""
                chunk+=("\n" if chunk else "")+line
            if chunk:await self.tg.send_text(chunk)
            return

        if cmd == "/xausignal":
            scanner = getattr(self, "_xau_signal", None)
            await self.tg.send_text(scanner.status() if scanner else "XAU CHALLENGE V1.1 SIGNAL ONLY — scanner unavailable; no orders")
            return

        if cmd == "/diagnostics":
            await self.tg.send_text(self._decision_history.report() + "\nTelegram: " + self._tg_poll_monitor.status())
            return

        if cmd == "/status":
            lines = [f"🤖 {display_name(self)} — " + ("PAPER" if self.cfg.paper else "LIVE"),
                     "Running: " + ("YES" if self._running else "NO"),
                     f"Monitoring {MONITOR_VERSION} | Telegram: {self._tg_poll_monitor.status()}"]
            for symbol in self.cfg.symbols:
                lines.append(symbol.split("/")[0] + " — " + self._view_line(symbol))
            await self.tg.send_text("\n".join(lines))
            return

        if cmd == "/positions":
            lines = ["📌 Position Health Monitor"]
            found = False
            for symbol in self.cfg.symbols:
                state = self.state.get(symbol) or {}
                pos = state.get("pos") or {}
                pending = state.get("pending") or {}
                root = symbol.split("/")[0]
                if pos:
                    found = True
                    lines.append(self._view.get(symbol) or f"{root} OPEN {str(pos.get('side') or '?').upper()} — monitor data pending")
                elif pending:
                    found = True
                    lines.append(f"{root} LIMIT PENDING @ {float(pending.get('entry') or 0):.8g} | SL {float(pending.get('sl') or 0):.8g} | TP2 {float(pending.get('tp') or 0):.8g}")
            if not found:
                lines.append("ไม่มี Position หรือ Pending order ที่บอทกำลังติดตาม")
            await self.tg.send_text("\n\n".join(lines))
            return

        if cmd == "/balance":
            if self.cfg.exchange_id == "bitget":
                from bitget_preflight import run_probe
                paper_balance = await self.client.fetch_balance_usdt() if self.cfg.paper else None
                probe = await run_probe(account_only=True)
                await self.tg.send_text(probe.balance_message(paper_balance))
            else:
                balance = await self.client.fetch_balance_usdt()
                label = "PAPER simulator" if self.cfg.paper else "Exchange"
                await self.tg.send_text(f"💰 {label} Balance: {balance:.2f} USDT")
            return

        if cmd in ("/livecheck","/livehistory","/bitgetledger","/livefills","/liveorders"):
            if self.cfg.exchange_id!="bitget":
                await self.tg.send_text("Bitget report unavailable: configured exchange is not Bitget.")
                return
            kind={"/livecheck":"check","/livehistory":"history","/bitgetledger":"history","/livefills":"fills","/liveorders":"orders"}[cmd]
            report=await real_history.read(kind)
            _LOG.info("%s",real_history.audit_line(report))
            for chunk in real_history.chunks(real_history.render(report,display_name(self))):
                await self.tg.send_text(chunk)
            return

        if cmd in ("/stats", "/statsdetail"):
            report = await self._build_stats_report(detail=cmd == "/statsdetail")
            chunk = ""
            for line in report.splitlines():
                if chunk and len(chunk)+len(line)+1 > 3500:
                    await self.tg.send_text(chunk)
                    chunk = ""
                chunk += ("\n" if chunk else "") + line
            if chunk:
                await self.tg.send_text(chunk)
            return

        if cmd == "/restats":
            # Destructive PAPER reset: clear the local trade journal and restart its stats window.
            if self.cfg.paper:
                previous_count = len(self.ema_journal)
                try:
                    reset_ms = self._reset_ema_stats()
                    journal_path = self._ema_journal_path
                    os.makedirs(os.path.dirname(journal_path) or ".", exist_ok=True)
                    tmp_path = journal_path + ".reset.tmp"
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp_path, journal_path)
                    self.ema_journal = []
                    _LOG.warning("[RESTATS] DESTRUCTIVE RESET reset_ms=%d deleted_records=%d file=%s", reset_ms, previous_count, journal_path)
                    await self.tg.send_text(
                        "🧹 PAPER Trade Journal cleared — Stats V2 reset\n"
                        f"Deleted local journal records: {previous_count}\n"
                        "Stats V2: เริ่มนับใหม่จากศูนย์สำหรับรายการปิดหลังจากนี้\n"
                        "หมายเหตุ: ไม่แตะ Position/Pending และไม่ลบประวัติคำสั่งซื้อขายบน Exchange"
                    )
                except Exception as exc:
                    _LOG.exception("[RESTATS] clear failed: %s", exc)
                    await self.tg.send_text(f"❌ Clear trade history failed: {str(exc)[:180]}")
                    return
            else:
                await self.tg.send_text(
                    "⚠️ /restats ล้างได้เฉพาะ PAPER Trade Journal เท่านั้น\n"
                    "LIVE stats อ่านจากประวัติบน OKX จึงไม่ได้ลบหรือแก้ไขข้อมูลบน Exchange"
                )
            await self.tg.send_text(await self._build_stats_report())
            return

        if cmd == "/symbols":
            await self.tg.send_text("📋 Watched Symbols\n" + "\n".join("- " + s for s in self.cfg.symbols))
            return

        if cmd == "/statsshadow":
            await self.tg.send_text(("SHADOW ARCHIVE — no new trades; existing hypothetical positions only run off.\n"+self._shadow.summary()) if self._shadow else "Shadow ledger unavailable; primary PAPER unaffected.")
            return
        if cmd == "/mode":
            await self.tg.send_text(
                f"⚙️ {display_name(self)} — Runtime Configuration\n"
                f"Mode: PAPER | Strategy: {self.active_policy}\n"
                f"Leverage: x{self.cfg.leverage}\n"
                f"Margin/position: {self.cfg.margin_per_position_usd:.2f} USDT\n"
                f"Max positions: {self.cfg.max_positions}\n" +
                ("Engines: TH V2.2 ≥85 (priority) | EMA V3.1B ≥80 + strong TH support | mutual veto | /statsshadow"
                 if pr.is_selective(self) else
                 "Engines: TH V2.2 ≥85 priority | EMA V3.1B ≥80 independent | FIRST_VALID no veto | /statsshadow")
                + "\nXAU: V1.1 "+self._xau_profile_label()+" PAPER only | TP 1.35R | risk 0.25% cap | MT5 signal-only separate"
            )
            return

        return await super()._handle_cmd(cmd)

    async def _look_for_entry(self, symbol: str, st: dict):
        root = str(symbol).split("/")[0].upper()
        if self.fx_24_5_enabled and root in self.COMMODITY_SESSION_ROOTS:
            session = fx_entry_session(preopen_hours=self.fx_preopen_hours)
            if self._fx_session_status != session.status:
                self._fx_session_status = session.status
                if session.entries_allowed:
                    _LOG.info("[COMMODITY SESSION] entries enabled now_ny=%s", session.now_ny.isoformat())
                    await self.tg.send_text("🟢 *Commodity Entry Session — ACTIVE*\nXAU / XAG / CL entries enabled; Crypto and open positions managed 24/7.")
                else:
                    next_open = format_next_open(session)
                    _LOG.info("[COMMODITY SESSION] entries paused until %s", next_open)
                    await self.tg.send_text("😴 *Commodity Entry Session — PAUSED*\nNew XAU / XAG / CL entries paused; Crypto and open positions managed 24/7.\n" + f"Resume: `{next_open}`.")
            if not session.entries_allowed:
                self._view[symbol] = f"COMMODITY SESSION CLOSED | resume {format_next_open(session)}"
                self._scan_note(symbol, self._view[symbol])
                return
        return await self._scan_primary(symbol, st)

    METAL_CORR_GUARD = os.getenv("EMA_METAL_CORR_GUARD", "true").strip().lower() in {
        "1", "true", "yes", "on",
    }

    def __init__(self):
        paper_required()
        version = strategy_version()
        reset = reset_if_requested()
        if reset:
            _LOG.info("[PAPER EPOCH] id=%s applied_now=%s starting_balance=%.2f archived_positions=%s archived_pending=%s archived_journal_lines=%d archive_files=%d",
                      reset["id"], reset["applied_now"], reset["starting_balance"],
                      reset["archived_positions"], reset["archived_pending"],
                      reset["archived_journal_lines"], len(reset["archived_files"]))
        super().__init__()
        self.active_policy = pr.configured_version()
        self.xau_paper_enabled = self.cfg.paper and self.cfg.exchange_id=="bitget" and os.getenv("EMA_XAU_PAPER_ENABLED","true").lower() in {"1","true","yes","on"}
        try:
            self._shadow = pr.ShadowLedger(os.path.join(self.cfg.state_dir, "ema_dual_shadow_v1.json"))
        except (ValueError,OSError,TypeError) as exc:
            self._shadow=None
            _LOG.error("[DUAL SHADOW] disabled: ledger unreadable: %s",exc)
        self._decision_history = DecisionHistory()
        self._health_cache = {}
        self._tg_poll_monitor = TelegramPollMonitor(self.tg)
        self.tg.get_updates = self._tg_poll_monitor.get_updates
        _LOG.info("[PAPER GUARD] strategy=%s mode=PAPER exchange=%s leverage=x%s", version, self.cfg.exchange_id, self.cfg.leverage)
        _LOG.info("[EMA HYBRID ROUTER] ACTIVE | %s | TH V2.2 Score85 PRIORITY | EMA V3.1B Score80 | %s | SHADOW RUNOFF ONLY",self.active_policy,
                  "strong TH support / MUTUAL VETO" if pr.is_selective(self) else "INDEPENDENT FIRST VALID / NO VETO")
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

    async def _frame(self, symbol, tf, minutes, limit=300):
        """Hard block all OHLCV timeframes except 15M entry and 1H context."""
        timeframe = str(tf).strip().lower()
        if timeframe not in {"15m", "1h"} and not (pr.root(symbol) == "CL" and timeframe in {"30m", "2h"}):
            raise ValueError(
                f"EMA Hybrid timeframe disabled: {timeframe}; allowed feeds are 15m/1h and CL 30m/2h"
            )
        return await super()._frame(symbol, timeframe, minutes, limit)

    async def _entry_frames(self, symbol: str):
        """Only fetch completed 15M and 1H candles; no 5M/1M/4H/D dependencies."""
        df15, df1h = await asyncio.gather(
            self._frame(symbol, "15m", 15, 300),
            self._frame(symbol, "1h", 60, 300),
        )
        for frame in (df15, df1h):
            try:
                frame.attrs["symbol"] = symbol
            except Exception:
                pass
        # Preserve the inherited four-frame call contract without making any
        # lower/higher timeframe exchange requests: (15M, 15M, 1H, 1H).
        return df15, df15, df1h, df1h

    def _active_slot_count(self) -> int:
        # Inherited open_position_count already includes pending orders.
        return self.open_position_count()

    def _set_view_v3(self, symbol: str, df15, _df15_alias, df1h, _df1h_alias):
        """Viewlog uses the same 15M entry and 1H context frames as the engines."""
        try:
            px = float(df15["close"].iloc[-1]) if len(df15) else 0.0
            status = self.strat.entry_status(df1h, df1h, df15, df15)
            mode = "PAPER" if self.cfg.paper else "LIVE"
            status = status.replace("Schedule=24/7 PAPER", f"Schedule={mode} | 15M Entry / 1H Context")
            status = status.replace("Schedule=24/5 LIVE", f"Schedule={mode} | 15M Entry / 1H Context")
            self._view[symbol] = f"15M px={px:.6g} | 1H Context | {status}"
            if self.strat.strategy_version in {"V2.2", "V3.0", "V3.1B"}:
                self._view[symbol] = "PREVIEW (not counted) | " + self._view[symbol]
        except Exception as exc:
            self._view[symbol] = f"EMA Hybrid engine diagnostics error: {str(exc)[:140]}"

    def _pretrade_watch_levels(self, df15, direction: str, price: float):
        """Indicative chart levels only; these are not executable orders."""
        try:
            high = df15["high"].astype(float)
            low = df15["low"].astype(float)
            close = df15["close"].astype(float)
            prev = close.shift(1)
            tr = (high - low).combine((high - prev).abs(), max).combine((low - prev).abs(), max)
            atr = float(tr.tail(14).mean())
            if not (atr > 0 and price > 0):
                return price, price, price, price
            risk = atr * 1.5
            sl = price - risk if direction == "long" else price + risk
            tp1 = price + 1.22 * risk if direction == "long" else price - 1.22 * risk
            tp2 = price + 1.68 * risk if direction == "long" else price - 1.68 * risk
            return price, sl, tp1, tp2
        except Exception:
            return price, price, price, price

    async def _send_pretrade_watch_alert(self, symbol: str, st: dict, df15, engine_status: dict):
        """Send one chart-backed Telegram alert per closed 15M bar while consensus is pending."""
        arbitration = str(engine_status.get("arbitration") or "")
        if arbitration not in {"NEUTRAL_WAIT_CONFIRMATION", "CONFLICT_BLOCK", "WAIT_SCORE"}:
            return
        direction = str(engine_status.get("pending_direction") or engine_status.get("direction") or "").upper()
        if direction not in {"LONG", "SHORT"}:
            if arbitration == "CONFLICT_BLOCK":
                smc_side = str(engine_status.get("smc") or "").upper()
                ma_side = str(engine_status.get("ma_cross") or "").upper()
                direction = smc_side if smc_side in {"LONG", "SHORT"} else ma_side
                if direction not in {"LONG", "SHORT"}:
                    direction = "WATCH"
            else:
                return
        bar_key = str(engine_status.get("bar") or (df15.index[-1] if len(df15) else ""))
        alert_key = f"{arbitration}|{direction}|{bar_key}"
        if st.get("last_pretrade_alert_key") == alert_key:
            return
        st["last_pretrade_alert_key"] = alert_key
        self._save_state()
        ticker = await self.client.fetch_ticker(symbol)
        market_px = float((ticker or {}).get("last") or (df15["close"].iloc[-1] if len(df15) else 0.0))
        if market_px <= 0:
            return
        side = direction.lower() if direction in {"LONG", "SHORT"} else "long"
        entry, sl, tp1, tp2 = self._pretrade_watch_levels(df15, side, market_px)
        smc = str(engine_status.get("smc") or "NEUTRAL")
        ma = str(engine_status.get("ma_cross") or "NEUTRAL")
        elapsed = int(engine_status.get("confirmation_bars") or 0)
        window = int(engine_status.get("confirmation_window") or 4)
        remaining = max(0, window - elapsed)
        if arbitration == "NEUTRAL_WAIT_CONFIRMATION":
            state = "WAIT CONFIRMATION"
            status_line = f"รอยืนยัน: {elapsed}/{window} แท่ง 15M | เหลือ {remaining} แท่ง"
        elif arbitration == "WAIT_SCORE":
            state = "WATCH"
            status_line = f"{engine_status.get('strategy_version', 'V2')} score {engine_status.get('score')}/{engine_status.get('threshold')} — WAIT"
        else:
            state = "WATCH"
            status_line = "สัญญาณขัดแย้งกัน — เฝ้าดูเท่านั้น ยังไม่อนุญาตให้เข้าเทรด"
        caption = (
            f"👀 *{display_name(self)} — {state}*\n"
            f"*{symbol.split('/')[0]} {direction}* | Price `{market_px:.8g}`\n"
            f"Status: {status_line}\n" +
            (f"Regime: {engine_status.get('regime')} | Setup: {engine_status.get('trigger')} | ROC: {engine_status.get('roc')} | RVOL: {engine_status.get('rvol')}\n" if engine_status.get("strategy_version") in {"V3.0", "V3.1B"} else f"SMC_ICT: `{smc}` | MA_CROSS: `{ma}`\n") +
            f"Timeframe: `15M Entry + 1H Context`\n"
            f"Indicative levels (NOT an order): Entry `{entry:.8g}` | SL `{sl:.8g}`\n"
            f"TP1 `{tp1:.8g}` (+1.22R) | TP2 `{tp2:.8g}` (+1.68R)\n"
            f"Arbitration: `{arbitration}`\n"
            f"เงื่อนไขยังไม่ครบ — ไม่มีการส่งคำสั่งซื้อขาย"
        )
        chart = None
        try:
            if core.ema_build_entry_chart is not None:
                chart = core.ema_build_entry_chart(
                    symbol, df15, side.upper(), entry, sl, tp1, tp2,
                    ema_fast_len=8 if self.strat.strategy_version in {"V2.2", "V3.0", "V3.1B"} else 5, ema_slow_len=13 if self.strat.strategy_version in {"V2.2", "V3.0", "V3.1B"} else 9, tf_label="15M WATCH",
                )
        except Exception as exc:
            _LOG.warning("[%s] pre-trade watch chart failed: %s", symbol, exc)
        try:
            if chart:
                await self.tg._send_photo(chart, caption)
            else:
                await self.tg.send_text(caption + "\nChart unavailable")
        except Exception as exc:
            _LOG.warning("[%s] pre-trade Telegram alert failed: %s", symbol, exc)
    async def _primary_data(self, symbol):
        return await pr.frames(self, symbol)

    def _scan_note(self, symbol, note):
        """At most one matching pre-scan gate message per closed M15 interval."""
        seen = getattr(self, "_scan_note_seen", {})
        marker = (int(time.time()) // 900, note)
        if seen.get(symbol) != marker:
            _LOG.info("[%s] [DUAL PAPER | GATE] %s", symbol, note)
            seen[symbol] = marker
            self._scan_note_seen = seen

    async def _scan_primary(self, symbol, st):
        if not self.cfg.paper or not self.client.paper:
            raise RuntimeError("Dual selective requires PAPER")
        if pr.root(symbol)=="XAU" and os.getenv("EMA_XAU_PAPER_ENABLED","true").lower() in {"1","true","yes","on"}:
            return await self._scan_xau_paper(symbol,st)
        if pr.root(symbol) not in {"BTC", "SOL", "CL"}:
            self._view[symbol] = "TH V2.2: SYMBOL_DISABLED (XAU no validated setup)"
            self._scan_note(symbol,self._view[symbol])
            return
        if st.get("pos") or st.get("pending") or self._active_slot_count() >= self.cfg.max_positions:
            self._scan_note(symbol,"POSITION_OPEN" if st.get("pos") else "PENDING" if st.get("pending") else f"MAX_POSITIONS={self.cfg.max_positions}")
            return
        if any(self.client._paper_positions.get(f"{symbol}||{leg}") for leg in ("long","short")):
            _LOG.warning("[%s] untracked PAPER exposure; entry blocked",symbol)
            return
        remaining=self._symbol_cooldown_remaining(symbol)
        if remaining>0:
            self._view[symbol]="COOLDOWN"
            self._scan_note(symbol,"COOLDOWN | re-entry blocked")
            return
        as_of=int(time.time())//900*900
        if st.get("primary_scan_ts",0)>=as_of:return
        data=await self._primary_data(symbol)
        ticker=await self.client.fetch_ticker(symbol)
        q=pr.quote(ticker)
        if not q:
            self._scan_note(symbol,"INVALID_QUOTE | waiting for valid bid/ask/last")
            return
        result=pr.evaluate(self,symbol,data,ticker,as_of,st,True)
        if any(v.enabled and not v.ready for v in result.votes) and (pr.is_selective(self) or result.decision.action!="ENTER"):
            self._view[symbol]="DUAL PAPER | STALE_OR_WARMUP"
            self._scan_note(symbol,f"STALE_OR_WARMUP | native_ready={result.votes[0].ready} hunter_ready={result.votes[1].ready} | frames={ [len(f) for f in data[:4]] }")
            return
        st["primary_scan_ts"]=as_of
        self._save_state()
        d=result.decision; hs=result.hunter_signal
        nv=result.votes[0]
        reason=(result.hunter_status or {}).get("reason","WAIT")
        self._view[symbol]=f"DUAL PAPER | {d.action}:{d.reason} | TH={reason} | EMA bias={nv.bias} strong={nv.strong}"
        # One physical log record per symbol/closed scan, so Railway keeps
        # the two engine diagnostics and arbitration together in one row.
        try:
            details=f"Policy={getattr(self,'active_policy',pr.VERSION)} | "+" || ".join(pr.scan_details(result,data,q,as_of,selective=pr.is_selective(self)))
        except Exception:
            details="INDICATOR_DIAGNOSTICS_UNAVAILABLE"
            _LOG.exception("[%s] scan diagnostics unavailable; decision unchanged",symbol)
        _LOG.info("[%s] [DUAL PAPER | SCAN] %s || [DUAL PAPER | DECISION] %s:%s | Selected=%s | Side=%s | Slots=%s/%s",
                  symbol,details,d.action,d.reason,d.selected or "NONE",{1:"LONG",-1:"SHORT",0:"NEUTRAL"}.get(d.side,"N/A"),
                  self._active_slot_count(),self.cfg.max_positions)
        ns=getattr(result,"native_signal",None)
        nst=getattr(result,"native_status",None) or {}
        hv=result.votes[1]
        is_th=d.selected=="TH_V22"
        diag=(hs.diagnostics or {}) if is_th and hs is not None else nst
        score=diag.get("quality_score" if is_th else "score")
        trigger="PULLBACK" if is_th else nst.get("trigger")
        self._decision_history.record(symbol,str(as_of),dict(arbitration=d.reason,selected=d.selected,
            trigger=trigger,direction={1:"LONG",-1:"SHORT",0:"FLAT"}.get(d.side),score=score))
        if d.action!="ENTER" or d.side not in (1,-1):return
        side="long" if d.side==1 else "short"
        entry=q[0]
        if is_th:
            if not hv.ready or hs is None or hs.action!="ENTER" or hs.levels is None or hs.side.lower()!=side or (score or 0)<85:
                _LOG.info("[%s] [DUAL PAPER | EXEC] BLOCK invalid TH candidate",symbol)
                return
            risk=abs(hs.levels.entry_reference-hs.levels.stop)
            sl,tp1,tp=pr.plan(entry,risk,side)
            atr=diag["atr"]
            risk_source="TH_ATR_1_8";tag="TH_V22|PULLBACK|ENGINE_TP2"
            engine="TH_V22";label="TREND HUNTER V2.2";setup="TH_PULLBACK"
            chart_frame,step,context,ema_fast,ema_slow=data[2],data[4],data[5],9,30
        elif d.selected=="EMA_V31B":
            if (not nv.ready or ns is None or (score or 0)<80
                    or (pr.is_selective(self) and (hv.bias!=d.side or not hv.strong))
                    or ns.side.value.lower()!=side or not nst.get("event")):
                _LOG.info("[%s] [DUAL PAPER | EXEC] BLOCK EMA candidate requirements | policy=%s",symbol,getattr(self,"active_policy",pr.VERSION))
                return
            sl=float(ns.stop_loss);atr=float(ns.atr15)
            if not risk_ok(entry,sl,atr,side):
                _LOG.info("[%s] [DUAL PAPER | EXEC] BLOCK EMA structural risk",symbol)
                return
            risk=abs(entry-sl)
            _,tp1,tp=pr.plan(entry,risk,side)
            risk_source="MA_CROSS_15M_SWING";tag="MA_CROSS|V3.1B|EMA_V31B|ENGINE_TP2"
            engine="EMA_V31B";label="EMA V3.1B";setup="EMA_"+str(trigger)
            chart_frame,step,context,ema_fast,ema_slow=data[0],15,60,8,13
        else:return
        margin=float(self.cfg.margin_per_position_usd)
        notional=margin*float(self.cfg.leverage)
        amount=await entry_size(self,symbol,notional/entry,entry)
        if amount<=0:
            _LOG.info("[%s] [DUAL PAPER | EXEC] BLOCK invalid size",symbol)
            return
        account=await account_snapshot(self)
        required=amount*entry/self.cfg.leverage+amount*entry*self.cfg.fee_rate
        if account["available"] is None or account["available"]<required:
            _LOG.info("[%s] [DUAL PAPER | EXEC] BLOCK insufficient/unknown PAPER margin",symbol)
            return
        _,trim=await self.client.quantize_amount(symbol,amount*self.TP1_TRIM_PCT)
        rem,_=await self.client.quantize_amount(symbol,max(amount-trim,0))
        if not 0<trim<amount or rem<=0:
            _LOG.info("[%s] [DUAL PAPER | EXEC] BLOCK invalid TP1/runner lot sizes",symbol)
            return
        # Common executable spread/net RR; TH alone has its additional cost cap.
        rr,quality=execution_quality(ticker,entry,sl,side,self.cfg.fee_rate,trim/amount)
        spread=q[2]-q[1]
        # Common 0.20R cost gate: measured spread or minimum 2bp round-trip execution reserve.
        common_cost=(2*self.cfg.fee_rate*entry+max(spread,.0002*entry))/risk
        if quality=="PASS" and common_cost>.20:
            quality="COMMON_COST_BLOCK"
        if quality!="PASS":
            _LOG.info("[%s] [DUAL PAPER | EXEC] BLOCK %s | NetRR=%s | CostR=%.3f",symbol,quality,pr._number(rr),(2*self.cfg.fee_rate*entry+spread)/risk)
            return
        if st.get("pos") or st.get("pending") or self._active_slot_count()>=self.cfg.max_positions:return
        _LOG.info("[%s] [DUAL PAPER | EXEC] PASS PAPER | %s Entry=%s SL=%s TP1=%s TP2=%s NetRR=%s CostR=%.3f",symbol,side.upper(),pr._number(entry,4),pr._number(sl,4),pr._number(tp1,4),pr._number(tp,4),pr._number(rr),(2*self.cfg.fee_rate*entry+spread)/risk)
        order=await self.client.create_order(symbol,"buy" if side=="long" else "sell",amount,pos_side=side,tp_price=tp,sl_price=sl)
        fill=float(getattr(order,"avg_price",0) or getattr(order,"price",0) or entry)
        qty=float(getattr(order,"amount",0) or amount)
        # TH preserves risk distance; EMA preserves its original structural stop.
        actual_risk=risk if is_th else abs(fill-sl)
        invalid_fill=not is_th and not risk_ok(fill,sl,atr,side)
        if not invalid_fill:
            computed_sl,tp1,tp=pr.plan(fill,actual_risk,side)
            if is_th:sl=computed_sl
        st["pos"]=dict(side=side,entry=fill,sl=sl,initial_sl=sl,tp=tp,risk=actual_risk,
            risk_atr=atr,risk_source=risk_source,tp1_price=tp1,tp2_rr=1.68,
            amount=qty,initial_amount=qty,margin_usd=margin,leverage=self.cfg.leverage,notional_usd=notional,
            opened_ms=int(time.time()*1000),exit_bar=None,best_price=fill,lock_stage=0,
            setup=setup,trigger=tag,strategy_id=engine,
            engine=engine,strategy_version=getattr(self,"active_policy",pr.VERSION),entry_score=score,
            entry_trigger=trigger,arbitration=d.reason,entry_tf=f"{step}m",
            context_tf=f"{context//60}h",entry_diagnostics=dict(diag,projected_net_rr=rr,
                ema_context_bias=nv.bias,ema_context_strong=nv.strong,th_context_bias=hv.bias,
                th_context_strong=hv.strong),tp1_net_pnl=0.,tp1_gross_pnl=0.,
            tp1_fees=0.,mfe_r=0.,mae_r=0.,invalid_fill=invalid_fill)
        st["pos"].update(fill_metadata(order,fill,qty,self.cfg.leverage,self.cfg.exchange_id,self.cfg.fee_rate))
        if is_th:st.setdefault("hunter",{})["last_entry_ts"]=hs.ts
        else:st.setdefault("v31b",{})["consumed_event"]=nst["event"]
        self._save_state()
        paper_leg=self.client._paper_positions.get(f"{symbol}||{side}")
        if paper_leg is not None:
            paper_leg.update(sl=sl,tp=tp)
            self._save_paper_account()
        _LOG.info("[%s] [DUAL PAPER] PAPER_FILLED %s %s score=%s",symbol,engine,side,score)
        self._decision_history.outcome(symbol,str(as_of),"PAPER_FILLED")
        if invalid_fill:
            _LOG.warning("[%s] EMA fill outside structural risk bounds; closing simulated position",symbol)
            return await self._close_market(symbol,st,"INVALID_FILL_RISK")
        cap=f"🟢 {pr.root(symbol)} {label} {side.upper()} — PAPER\nScore {score} | {d.reason} | Dual Engine PASS\nEntry {fill:,.4f} | SL {sl:,.4f} | TP1 {tp1:,.4f} | TP2 {tp:,.4f}\nTF {step}M / {context//60}H"
        try:
            chart=core.ema_build_entry_chart(symbol,chart_frame,side.upper(),fill,sl,tp1,tp,ema_fast_len=ema_fast,ema_slow_len=ema_slow,tf_label=f"{step}M")
        except Exception:chart=None
        delivered=await self.tg._send_photo(chart,cap) if chart else await self.tg.send_text(cap)
        if delivered:
            st["pos"]["ema_entry_alerted"]=True
            self._save_state()

    def _xau_profile_label(self):
        import xau_paper_engine as xp
        return xp.profile_name(xp.m15_profile())

    async def _scan_xau_paper(self,symbol,st,now=None):
        """Third engine: XAU-USDT only; never touches the standalone MT5 signal worker."""
        if not (self.cfg.paper and self.client.paper and self.cfg.exchange_id=="bitget" and symbol=="XAU/USDT:USDT"):
            return
        import xau_paper_engine as xp
        m15=xp.m15_profile();profile=xp.profile_name(m15)
        now=pd.Timestamp.now(tz="UTC") if now is None else now;asof=now.floor("15min" if m15 else "1h")
        def wait(reason):
            self._view[symbol]=f"XAU V1.1 PAPER {profile} | {reason} | Slots={self._active_slot_count()}/{self.cfg.max_positions}"
            self._scan_note(symbol,self._view[symbol])
        if not xp.entry_session(asof) or (now-asof).total_seconds()>300:return wait("SESSION_OR_LATE")
        if st.get("pos") or st.get("pending") or self._active_slot_count()>=self.cfg.max_positions:return wait("POSITION_OR_SLOT_BLOCK")
        if any(self.client._paper_positions.get(f"{symbol}||{leg}") for leg in ("long","short")):return wait("UNTRACKED_EXPOSURE")
        if self._symbol_cooldown_remaining(symbol)>0:return wait("COOLDOWN")
        if st.get("xau_paper_scan_ts")==int(asof.timestamp()):return
        cal=getattr(self,"_xau_paper_calendar",None)
        if cal is None:
            cal=self._xau_paper_calendar=xp.Calendar()
        cal.refresh(now)
        if not cal.known(now):return wait("NEWS_CALENDAR_UNAVAILABLE")
        if cal.blackout(now):return wait("USD_NEWS_BLACKOUT")
        day=now.normalize().timestamp()*1000
        own=[r for r in self.ema_journal if r.get("engine")==xp.ENGINE]
        if sum(float(r.get("open_ms") or 0)>=day for r in own)>=2 or sum(float(r.get("close_ms") or 0)>=day and float(r.get("net_pnl",r.get("pnl",0)) or 0)<0 for r in own)>=2:
            return wait("DAILY_LIMIT")
        try:
            if m15:
                frame,h1=await asyncio.gather(self._frame(symbol,"15m",15,limit=1000),self._frame(symbol,"1h",60,limit=1000))
                reason,p,d=xp.evaluate_m15(frame,h1,asof,cal.events)
            else:
                frame=await self._frame(symbol,"1h",60,limit=1000)
                reason,p,d=xp.evaluate(frame,asof,cal.events)
        except Exception as exc:
            _LOG.warning("[XAU V1.1 PAPER | DATA] %s",type(exc).__name__)
            return wait("DATA_OR_INDICATOR_UNAVAILABLE")
        if reason in ("WARMUP_OR_STALE_H1","WARMUP_OR_STALE_M15","H2_WARMUP","STALE_H2","H4_WARMUP","STALE_H4","STALE_H1"):return wait(reason)
        st["xau_paper_scan_ts"]=int(asof.timestamp());self._save_state()
        if p is None:return wait(reason)
        p["profile"]=xp.M15_VERSION if m15 else xp.ENGINE
        _LOG.info("[XAU V1.1 | CANDIDATE] %s %s | ADX=%.2f CHOP=%.2f ATR=%.4f | reason=%s",profile,p["trigger"],p.get("adx",0),p.get("chop",0),p["atr"],reason)
        ticker=await self.client.fetch_ticker(symbol);quote=pr.quote(ticker)
        if not quote:return wait("INVALID_QUOTE")
        price,bid,ask=quote
        reason,plan=xp.executable(p,price,bid,ask,self.cfg.fee_rate)
        if plan is None:return wait(reason)
        account=await account_snapshot(self)
        equity=account.get("equity")
        if equity is None or equity<=0:return wait("EQUITY_UNAVAILABLE")
        risk=plan["risk"];sl=plan["sl"];tp=plan["tp"];side="long" if plan["side"]==1 else "short"
        planned_unit_risk=risk*(1+plan["cost_r"])
        cap=float(equity)*xp.RISK_PCT
        desired=min(float(self.cfg.margin_per_position_usd)*float(self.cfg.leverage)/price,cap/planned_unit_risk)
        amount=await entry_size(self,symbol,desired,price)
        if amount<=0 or amount*planned_unit_risk>cap+1e-8:return wait("RISK_OR_MIN_LOT_BLOCK")
        required=amount*price/self.cfg.leverage+amount*price*self.cfg.fee_rate
        if account["available"] is None or account["available"]<required:return wait("MARGIN_BLOCK")
        if not (self.cfg.paper and self.client.paper) or st.get("pos") or st.get("pending") or self._active_slot_count()>=self.cfg.max_positions:return
        order=await self.client.create_order(symbol,"buy" if side=="long" else "sell",amount,pos_side=side,tp_price=tp,sl_price=sl)
        fill=float(getattr(order,"avg_price",0) or getattr(order,"price",0) or price)
        qty=float(getattr(order,"amount",0) or amount)
        actual_risk=plan["side"]*(fill-sl)
        reason,actual=xp.executable(p,fill,bid,ask,self.cfg.fee_rate)
        invalid=actual is None or qty*actual_risk*(1+actual["cost_r"])>cap+1e-8
        if actual is not None:tp=actual["tp"]
        st["pos"]=dict(side=side,entry=fill,sl=sl,initial_sl=sl,tp=tp,risk=actual_risk,
            risk_atr=p["atr"],risk_source="XAU_H1_STRUCTURE_ATR",single_tp=True,tp1_price=0.,tp2_rr=1.35,
            amount=qty,initial_amount=qty,margin_usd=qty*fill/self.cfg.leverage,leverage=self.cfg.leverage,notional_usd=qty*fill,
            opened_ms=int(time.time()*1000),exit_bar=None,best_price=fill,lock_stage=0,setup=p["trigger"],
            trigger="XAU_V11_PAPER|"+p["trigger"]+"|SINGLE_TP",strategy_id=xp.ENGINE,
            engine=xp.ENGINE,strategy_version=p["profile"],entry_trigger=p["trigger"],arbitration="XAU_ONLY",
            entry_tf="15m" if m15 else "1h",context_tf="4h/1h" if m15 else "2h",entry_diagnostics={**plan,"risk_cap_usd":cap},tp1_net_pnl=0.,tp1_gross_pnl=0.,
            tp1_fees=0.,mfe_r=0.,mae_r=0.,invalid_fill=invalid)
        st["pos"].update(fill_metadata(order,fill,qty,self.cfg.leverage,self.cfg.exchange_id,self.cfg.fee_rate))
        self._save_state()
        leg=self.client._paper_positions.get(f"{symbol}||{side}")
        if leg is not None:leg.update(sl=sl,tp=tp);self._save_paper_account()
        if invalid:return await self._close_market(symbol,st,"INVALID_XAU_FILL")
        _LOG.info("[XAU V1.1 PAPER | FILLED] %s %s %s Entry=%s SL=%s TP=%s CostR=%.3f RiskCapUSD=%.3f",
                 side,profile,p["trigger"],fill,sl,tp,plan["cost_r"],cap)
        captext=f"🟢 XAU V1.1 — PAPER TRADE (Bitget)\n{side.upper()} | {profile} {p['trigger']}\nEntry {fill:,.2f} | SL {sl:,.2f} | TP {tp:,.2f} (1.35R single)\nCost {plan['cost_r']:.3f}R | risk cap ${cap:.2f} | margin ${qty*fill/self.cfg.leverage:.2f}\nSeparate from MT5 signal-only."
        try:
            from xau_challenge_signal import chart as render_chart
            chart=render_chart(d,dict(p,entry=fill,sl=sl,tp=tp,venue="Bitget",chart_mode=f"XAUUSDT | Bitget | {'M15' if m15 else 'H1'} CLOSED | PAPER"))
        except Exception:chart=None
        try:
            delivered=await self.tg._send_photo(chart,captext) if chart else await self.tg.send_text(captext)
        finally:
            if chart:
                try:os.unlink(chart)
                except OSError:pass
        if delivered:st["pos"]["ema_entry_alerted"]=True;self._save_state()

    async def _manage_xau_paper(self,symbol,st):
        import xau_paper_engine as xp
        from accounting_v21 import settle_funding
        if not(self.cfg.paper and self.client.paper):raise RuntimeError("XAU profile is PAPER-only")
        pos=st.get("pos") or {};side=str(pos.get("side") or "")
        if side not in ("long","short"):return
        if pos.get("invalid_fill"):return await self._close_market(symbol,st,"INVALID_XAU_FILL")
        size=await self.client.fetch_position_amount(symbol,side)
        if size<=0:return await self._report_close(symbol,st)
        ticker=await self.client.fetch_ticker(symbol);quote=pr.quote(ticker)
        if not quote:return
        price=quote[0];entry=float(pos["entry"]);sg=1 if side=="long" else -1
        sl=float(pos["sl"]);tp=float(pos["tp"]);risk=float(pos["risk"])
        if risk<=0 or sg*(entry-sl)<=0 or abs(tp-(entry+sg*1.35*risk))>1e-6*max(entry,1):
            return await self._close_market(symbol,st,"INVALID_XAU_RISK_GEOMETRY")
        pos["amount"]=size
        move=sg*(price-entry)/risk;pos["mfe_r"]=max(float(pos.get("mfe_r",0)),move);pos["mae_r"]=max(float(pos.get("mae_r",0)),-move)
        await settle_funding(self,symbol,pos)
        if sg*(price-sl)<=0:return await self._close_market(symbol,st,"SL")
        if sg*(price-tp)>=0:return await self._close_market(symbol,st,"TP_SINGLE")
        now=pd.Timestamp.now(tz="UTC")
        cal=getattr(self,"_xau_paper_calendar",None)
        if cal is None:cal=self._xau_paper_calendar=xp.Calendar()
        cal.refresh(now)
        if not cal.known(now) or cal.blackout(now):return await self._close_market(symbol,st,"XAU_NEWS_GUARD")
        if (time.time()*1000-float(pos["opened_ms"]))>=xp.HOLD_HOURS*3600*1000 or (now.weekday()==4 and now.hour>=20) or now.weekday()==5:
            return await self._close_market(symbol,st,"XAU_TIME_EXIT")
        self._view[symbol]=f"OPEN {side.upper()} | XAU V1.1 PAPER {xp.profile_name(pos.get('strategy_version')==xp.M15_VERSION)} | Price={price:.2f} SL={sl:.2f} TP={tp:.2f} (1.35R)"
        self._save_state()

    async def _process(self,symbol):
        # Always run host protection first; old shadow positions run off separately.
        await super()._process(symbol)
        try:await self._shadow_tick(symbol)
        except Exception as exc:_LOG.warning("[%s] [DUAL SHADOW] unavailable: %s",symbol,exc)

    async def _shadow_tick(self,symbol):
        if self._shadow is None or pr.root(symbol) not in {"BTC","SOL","CL"}:return
        now=int(time.time())
        opened=symbol in self._shadow.data["positions"]
        if opened:
            ticker=await self.client.fetch_ticker(symbol);q=pr.quote(ticker)
            if q:self._shadow.mark(symbol,q[0],now)
            return
        # Promotion: do not open new hypothetical trades. Existing shadow
        # positions may run off independently; never migrate money or trades.

    async def _scan_active_engines(self, symbol: str, st: dict):
        if not self.cfg.paper or not self.client.paper:
            raise RuntimeError("EMA Hybrid order scan requires PAPER")
        if st.get("pending") or self._active_slot_count() >= self.cfg.max_positions:
            self._view[symbol] = "SMC_ICT LIMIT PENDING" if st.get("pending") else f"POSITION LIMIT {self.cfg.max_positions}"
            return
        df15, _df15_alias, df1h, _df1h_alias = await self._entry_frames(symbol)
        if min(len(df15), len(df1h)) < 60:
            self._view[symbol] = f"WARMUP | 15M={len(df15)} 1H={len(df1h)}"
            return
        # Fresh fully closed bars only. An exchange can return a valid but stale
        # window after a feed outage; never turn such a window into a new order.
        now = pd.Timestamp.now(tz="UTC")
        expected15 = now.floor("15min") - pd.Timedelta(minutes=15)
        expected1h = now.floor("h") - pd.Timedelta(hours=1)
        if df15.index[-1] != expected15 or df1h.index[-1] != expected1h:
            self._view[symbol] = (
                f"STALE_CLOSED_DATA | 15M={df15.index[-1]} expected={expected15} "
                f"| 1H={df1h.index[-1]} expected={expected1h}"
            )
            _LOG.warning("[%s] %s", symbol, self._view[symbol])
            return
        bar_key = df15.index[-1].isoformat()
        last_bar = st.get("last_bar")
        # Never replay an older bar after restart or timestamp-resolution fix.
        try:
            already_processed = bool(last_bar and pd.Timestamp(last_bar) >= df15.index[-1])
        except (ValueError, TypeError):
            already_processed = last_bar == bar_key
        if already_processed:
            # V2 diagnostic is already persisted in the current view; avoid rerunning SMC on every poll.
            if self.strat.strategy_version == "V1" or self._view.get(symbol) == "starting…":
                self._set_view_v3(symbol, df15, df15, df1h, df1h)
            return
        st["last_bar"] = bar_key
        self._save_state()
        if self.strat.strategy_version in {"V2.2", "V3.0", "V3.1B"}:
            df15.attrs["symbol"] = symbol
            self.strat.bind_v22_state(symbol, st.setdefault({"V3.0":"v30","V3.1B":"v31b"}.get(self.strat.strategy_version,"v22"), {}))
        sig = self.strat.generate_entry(df1h, df1h, df15, df15, has_open_position=False)
        if self.strat.strategy_version in {"V2.2", "V3.0", "V3.1B"}:
            self._save_state()
        engine_status = dict(getattr(self.strat, "last_engine_status", {}) or {})
        version = engine_status.get("strategy_version", self.strat.strategy_version)
        if version in {"V2.2", "V3.0", "V3.1B"}:
            self._decision_history.record(symbol, bar_key, engine_status)
            summary = compact_decision(engine_status)
            _LOG.info("[%s] EMA %s decision | %s", symbol, version if version in {"V3.0", "V3.1B"} else MONITOR_VERSION, summary)
            self._view[symbol] = summary
        elif version == "V2":
            _LOG.info("[%s] EMA %s decision %s", symbol, version, engine_status)
            self._view[symbol] = f"15M | {version} | {engine_status}"
        else:
            self._set_view_v3(symbol, df15, df15, df1h, df1h)
        def outcome(reason):
            if version in {"V2.2", "V3.0", "V3.1B"}:
                self._decision_history.outcome(symbol, bar_key, reason)
                _LOG.info("[%s] %s candidate outcome=%s", symbol, version if version in {"V3.0", "V3.1B"} else MONITOR_VERSION, reason)

        if sig is None:
            await self._send_pretrade_watch_alert(symbol, st, df15, engine_status)
            return
        guard = getattr(self.strat, "correlation_guard", None)
        if callable(guard) and guard(symbol, sig.side):
            outcome("CORRELATION_BLOCK")
            return
        engine_status = dict(getattr(self.strat, "last_engine_status", {}) or {})
        engine = str(engine_status.get("selected") or "UNKNOWN").upper()
        arbitration = str(engine_status.get("arbitration") or "UNKNOWN")
        direction = "long" if sig.side == strategy_module.Side.LONG else "short"
        ticker = await self.client.fetch_ticker(symbol)
        market_px = float((ticker or {}).get("last") or 0.0)
        signal_entry, signal_sl, signal_tp = float(sig.entry_price), float(sig.stop_loss), float(sig.take_profit)
        atr = float(getattr(sig, "atr15", getattr(sig, "atr", 0.0)) or 0.0)
        entry, sl, tp = signal_entry, signal_sl, signal_tp
        if engine == "SMC_ICT":
            if market_px <= 0 or not ((direction == "long" and entry < market_px) or (direction == "short" and entry > market_px)):
                self._view[symbol] = "SMC_ICT 15M LIMIT BLOCKED — OTE is no longer passive"
                outcome("OTE_NOT_PASSIVE")
                return
        elif engine == "MA_CROSS":
            if market_px <= 0:
                outcome("QUOTE_UNAVAILABLE")
                return
            if version in {"V2", "V2.2", "V3.0", "V3.1B"}:
                from adaptive_v31b import quote_distance_limit
                if not quote_ok(market_px, signal_entry, float(engine_status["ema13" if version in {"V2.2", "V3.0", "V3.1B"} else "ema9"]), atr, signal_sl, direction, ema_distance=quote_distance_limit(engine_status.get("trigger")) if version == "V3.1B" else .8):
                    self._view[symbol] = f"{version} BLOCK — live quote chase / structural risk"
                    _LOG.info("[%s] %s QUOTE_BLOCK px=%s SL=%s ATR=%s", symbol, version, market_px, signal_sl, atr)
                    outcome("QUOTE_BLOCK")
                    return
                entry, sl = market_px, signal_sl
                tp = entry + (1 if direction == "long" else -1)*1.68*abs(entry-sl)
            else:
                sl_dist, tp_dist = abs(signal_entry-signal_sl), abs(signal_tp-signal_entry)
                entry = market_px
                sl = entry-sl_dist if direction == "long" else entry+sl_dist
                tp = entry+tp_dist if direction == "long" else entry-tp_dist
        else:
            _LOG.error("[%s] unsupported engine selected: %s", symbol, engine)
            outcome("UNSUPPORTED_ENGINE")
            return
        risk = abs(entry-sl)
        if not (entry > 0 and risk > 0 and ((direction == "long" and sl < entry < tp) or (direction == "short" and tp < entry < sl))):
            self._view[symbol] = "ENTRY BLOCKED — invalid Entry/SL/TP geometry"
            outcome("INVALID_GEOMETRY")
            return
        account = await account_snapshot(self)
        margin = float(self.cfg.margin_per_position_usd)
        notional = margin*float(self.cfg.leverage)
        try:
            amount = await entry_size(self, symbol, notional/entry, entry)
        except Exception:
            self._view[symbol] = "PAPER BLOCK — contract metadata unavailable"
            outcome("CONTRACT_METADATA_UNAVAILABLE")
            return
        if amount <= 0:
            self._view[symbol] = "PAPER BLOCK — below exchange minimum"
            outcome("BELOW_MINIMUM")
            return
        required = amount*entry/self.cfg.leverage + amount*entry*self.cfg.fee_rate
        if account["available"] is None or account["available"] < required:
            self._view[symbol] = "PAPER BLOCK — insufficient or unavailable estimated margin"
            outcome("MARGIN_BLOCK")
            return
        if version in {"V2.2", "V3.0", "V3.1B"}:
            # Estimate achievable trim using the same contract quantization as TP1.
            try:
                _, trim_base = await self.client.quantize_amount(symbol, amount*self.TP1_TRIM_PCT)
                rem_contracts, _ = await self.client.quantize_amount(symbol, max(amount-trim_base, 0.0))
            except Exception:
                self._view[symbol] = f"{version} BLOCK — partial TP metadata unavailable"
                outcome("TRIM_METADATA_UNAVAILABLE")
                return
            if trim_base <= 0 or rem_contracts <= 0 or trim_base >= amount:
                self._view[symbol] = f"{version} BLOCK — partial TP sizing unavailable"
                outcome("TRIM_SIZE_BLOCK")
                return
            net_rr, reason = execution_quality(ticker, entry, sl, direction, self.cfg.fee_rate, trim_base/amount)
            if reason != "PASS":
                self._view[symbol] = f"{version} {reason} | projected net RR={net_rr}"
                _LOG.info("[%s] %s execution block %s net_rr=%s", symbol, version, reason, net_rr)
                outcome(reason)
                return
            engine_status["projected_net_rr"] = net_rr
            engine_status["spread_pct"] = 100*(float(ticker["ask"])-float(ticker["bid"]))/entry
        side = "buy" if direction == "long" else "sell"
        if engine == "SMC_ICT":
            expiry = max(1, int(os.getenv("SMC_LIMIT_EXPIRY_MINUTES", "90")))
            try:
                order = await self.client.create_limit_order(symbol, side, amount, pos_side=direction, price=entry, tp_price=tp, sl_price=sl)
            except Exception as exc:
                _LOG.exception("[%s] SMC_ICT limit placement failed", symbol)
                outcome("LIMIT_ORDER_ERROR")
                await self.tg.send_text(f"❌ *{symbol.split('/')[0]} SMC_ICT LIMIT FAILED*\n{str(exc)[:160]}")
                return
            order_id = str(getattr(order, "order_id", None) or getattr(order, "id", None) or "")
            if not order_id:
                _LOG.error("[%s] SMC_ICT response missing order id", symbol)
                outcome("ORDER_ID_MISSING")
                return
            st["pending"] = {"order_id": order_id, "side": direction, "entry": entry, "sl": sl, "tp": tp,
                "amount": amount, "atr": atr, "margin_usd": margin, "trigger": str(sig.trigger),
                "created_ms": int(time.time()*1000), "expires_ms": int(time.time()*1000)+expiry*60_000,
                "arbitration": arbitration, "entry_tf": "15m", "context_tf": "1h"}
            self._save_state()
            outcome("PAPER_LIMIT_PENDING")
            tp1 = entry+self.TP1_R*risk if direction == "long" else entry-self.TP1_R*risk
            caption = (f"🟡 *{symbol.split('/')[0]} SMC_ICT 15M LIMIT PENDING*\nEntry `{entry:.8g}` | SL `{sl:.8g}` | TP1 `{tp1:.8g}` | TP2 `{tp:.8g}`\n"
                f"Engine: `SMC_ICT` | TF: `15M + 1H`\n{str(sig.reason)[:220]}")
            chart = None
            try:
                if core.ema_build_entry_chart is not None:
                    chart = core.ema_build_entry_chart(symbol, df15, direction.upper(), entry, sl, tp1, tp, ema_fast_len=8 if version in {"V2.2", "V3.0", "V3.1B"} else 5, ema_slow_len=13 if version in {"V2.2", "V3.0", "V3.1B"} else 9, tf_label="15M")
            except Exception as exc:
                _LOG.warning("[%s] SMC chart failed: %s", symbol, exc)
            if chart: await self.tg._send_photo(chart, caption)
            else: await self.tg.send_text(caption)
            return

        try:
            order = await self.client.create_order(symbol, side, amount, pos_side=direction, tp_price=tp, sl_price=sl)
        except Exception as exc:
            _LOG.exception("[%s] MA_CROSS market entry failed", symbol)
            outcome("MARKET_ORDER_ERROR")
            await self.tg.send_text(f"❌ *{symbol.split('/')[0]} MA_CROSS ENTRY FAILED*\n{str(exc)[:160]}")
            return
        fill = float(getattr(order, "avg_price", 0.0) or getattr(order, "price", 0.0) or market_px)
        risk = abs(fill-sl)
        tp1 = fill+self.TP1_R*risk if direction == "long" else fill-self.TP1_R*risk
        st["pos"] = {"side": direction, "entry": fill, "sl": sl, "initial_sl": sl, "tp": tp, "risk": risk,
            "risk_atr": atr, "risk_source": "MA_CROSS_15M_SWING", "tp1_price": tp1,
            "tp2_rr": abs(tp-fill)/risk if risk else 0.0, "amount": float(getattr(order, "amount", 0.0) or amount),
            "margin_usd": margin, "leverage": self.cfg.leverage, "notional_usd": notional,
            "opened_ms": int(time.time()*1000), "exit_bar": None, "best_price": fill, "lock_stage": 0,
            "setup": str(getattr(sig.setup, "value", sig.setup)), "q_1h": 0.0, "room_pct": 0.0,
            "trigger": str(sig.trigger), "strategy_id": "MA_CROSS", "engine": "MA_CROSS",
            "strategy_version": version, "entry_score": engine_status.get("score"),
            "entry_trigger": engine_status.get("trigger"),
            "arbitration": arbitration, "entry_tf": "15m", "context_tf": "1h",
            "initial_amount": float(getattr(order, "amount", 0.0) or amount),
            "tp1_net_pnl": 0.0, "tp1_gross_pnl": 0.0, "tp1_fees": 0.0}
        st["pos"].update(fill_metadata(order, fill, st["pos"]["initial_amount"], self.cfg.leverage,
                                       self.cfg.exchange_id, self.cfg.fee_rate))
        if version in {"V2.2", "V3.0", "V3.1B"}:
            if version in {"V3.0", "V3.1B"}:
                st["v31b" if version == "V3.1B" else "v30"]["consumed_event"] = engine_status.get("event")
            else:
                st["v22"]["consumed_wave"] = engine_status.get("wave")
            st["pos"]["entry_diagnostics"] = {k: engine_status.get(k) for k in
                ("adx", "chop", "rsi", "rsi_sma", "pdi", "mdi", "smc", "wave",
                 "distance_atr", "candle_atr", "projected_net_rr", "spread_pct",
                 "regime","roc","rvol","components","profile","structure","ob_near","event")}
            st["pos"].update(mfe_r=0.0, mae_r=0.0)
        self._save_state()
        outcome("PAPER_FILLED")
        if version in {"V2.2", "V3.0", "V3.1B"}:
            self._view[symbol] = f"{symbol.split('/')[0]} OPEN {direction.upper()} | PAPER | health warming up"
        caption = (f"🟢 *{symbol.split('/')[0]} MA_CROSS {direction.upper()}*\nEntry `{fill:.8g}` | SL `{sl:.8g}` | TP1 `{tp1:.8g}` | TP2 `{tp:.8g}`\n"
            f"Engine: `MA_CROSS` | Strategy: `{version}` | TF: `15M + 1H`\n{str(sig.reason)[:220]}")
        chart = None
        try:
            if core.ema_build_entry_chart is not None:
                chart = core.ema_build_entry_chart(symbol, df15, direction.upper(), fill, sl, tp1, tp, ema_fast_len=8 if version in {"V2.2", "V3.0", "V3.1B"} else 5, ema_slow_len=13 if version in {"V2.2", "V3.0", "V3.1B"} else 9, tf_label="15M")
        except Exception as exc:
            _LOG.warning("[%s] MA_CROSS chart failed: %s", symbol, exc)
        if chart: await self.tg._send_photo(chart, caption)
        else: await self.tg.send_text(caption)

    async def _manage_pending(self, symbol: str, st: dict):
        pending=st.get("pending") or {}
        order_id=str(pending.get("order_id") or "")
        if not order_id: st["pending"]=None; self._save_state(); return
        if int(time.time()*1000)>=int(pending.get("expires_ms") or 0):
            try: await self.client.cancel_order(order_id,symbol)
            finally: st["pending"]=None; self._save_state()
            await self.tg.send_text(f"⌛ *{symbol.split('/')[0]} SMC_ICT LIMIT EXPIRED*"); return
        try: order=await self.client.fetch_order(order_id,symbol)
        except Exception as exc:
            if self.cfg.paper and "Unknown PAPER order" in str(exc):
                st["pending"]=None; self._save_state()
                self._view[symbol]="PAPER LIMIT LOST ON RESTART — waiting for fresh setup"
            else: _LOG.warning("[%s] pending SMC order status unavailable: %s",symbol,exc)
            return
        status=str(order.get("status") or "").lower()
        filled=float(order.get("filled") or 0.0)
        if status=="open" and filled>0:
            try:
                await self.client.cancel_order(order_id,symbol)
                order=await self.client.fetch_order(order_id,symbol)
                status=str(order.get("status") or "").lower(); filled=float(order.get("filled") or filled)
            except Exception as exc: _LOG.warning("[%s] partial fill cancel failed: %s",symbol,exc); return
        if status in ("canceled","cancelled","rejected","expired") and filled<=0:
            st["pending"]=None; self._save_state()
            await self.tg.send_text(f"ℹ️ *{symbol.split('/')[0]} SMC_ICT LIMIT {status.upper()}*"); return
        if status not in ("closed","filled","canceled","cancelled") and filled<=0:
            self._view[symbol]=f"SMC_ICT LIMIT WAIT @ {float(pending.get('entry') or 0):.8g}"; return
        fill=float(order.get("average") or order.get("price") or pending["entry"])
        amount=filled or float(pending["amount"])
        side=str(pending["side"]); risk=abs(fill-float(pending["sl"]))
        if risk<=0: st["pending"]=None; self._save_state(); return
        tp1=fill+self.TP1_R*risk if side=="long" else fill-self.TP1_R*risk
        st["pos"]={"side":side,"entry":fill,"sl":float(pending["sl"]),"initial_sl":float(pending["sl"]),
            "tp":float(pending["tp"]),"risk":risk,"risk_atr":float(pending.get("atr") or 0),"risk_source":"SMC_ICT_LIMIT",
            "tp1_price":tp1,"tp2_rr":1.68,"amount":amount,"margin_usd":float(pending.get("margin_usd") or self.cfg.margin_per_position_usd),
            "leverage":self.cfg.leverage,"notional_usd":amount*fill,"opened_ms":int(time.time()*1000),"exit_bar":None,
            "best_price":fill,"lock_stage":0,"setup":"PULLBACK","q_1h":0.0,"room_pct":0.0,
            "trigger":str(pending.get("trigger") or "SMC_ICT|LIMIT|ENGINE_TP2"),"strategy_id":"SMC_ICT",
            "engine":"SMC_ICT", "arbitration":str(pending.get("arbitration") or "SMC_ONLY"),
            "entry_tf":"15m", "context_tf":"1h", "initial_amount":amount,
            "tp1_net_pnl":0.0, "tp1_gross_pnl":0.0, "tp1_fees":0.0}
        from types import SimpleNamespace
        st["pos"].update(fill_metadata(SimpleNamespace(fee_cost=order.get("fee")), fill, amount,
                                       self.cfg.leverage, self.cfg.exchange_id, self.cfg.fee_rate))
        st["pending"]=None; self._save_state()
        await self.tg.send_text(f"🟢 *{symbol.split('/')[0]} SMC_ICT LIMIT FILLED* `{fill:.8g}`\nSL `{pending['sl']:.8g}` | TP1 `{tp1:.8g}` | TP2 `{pending['tp']:.8g}`")

    # Strategy-library shadow engine removed; only SMC_ICT and MA_CROSS are active.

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

    # _entry_frames is defined above and fetches only 15M + 1H.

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
        if self.strat.strategy_version == "V2.2":
            pos = st.get("pos") or {}
            if pos.get("side") in {"long", "short"}:
                v22 = st.setdefault("v22", {})
                v22["last_close"] = {"side": pos["side"], "time_ms": int(time.time()*1000)}
                v22.pop("pending", None)
                self._save_state()
        if (st.get("pos") or {}).get("engine")=="TH_V22":
            st.setdefault("hunter",{})["last_exit_ts"]=int(time.time())
            self._save_state()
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

    @staticmethod
    def _health_ema(df, span: int):
        if df is None or len(df) < span + 2 or "close" not in df:
            return None
        try:
            return float(df["close"].ewm(span=span, adjust=False).mean().iloc[-1])
        except Exception:
            return None

    def _position_health_report(self, symbol: str, pos: dict, price: float,
                                amount: float, frames: tuple) -> str:
        """Read-only position/PnL/strategy-context monitor; never changes trade decisions."""
        side = str(pos.get("side") or "").lower()
        entry = float(pos.get("entry") or 0.0)
        active_sl = float(pos.get("sl") or 0.0)
        initial_sl = float(pos.get("initial_sl") or pos.get("initial_stop") or 0.0)
        risk = float(pos.get("risk") or 0.0)
        if risk <= 0 and entry > 0 and initial_sl > 0:
            risk = abs(entry - initial_sl)
        tp1 = float(pos.get("tp1_price") or 0.0)
        if tp1 <= 0 and risk > 0:
            tp1 = entry + self.TP1_R * risk if side == "long" else entry - self.TP1_R * risk
        tp2 = float(pos.get("tp") or 0.0)
        sign = 1.0 if side == "long" else -1.0
        unrealized = (price - entry) * amount * sign if entry > 0 and price > 0 else 0.0
        pnl_pct = ((price - entry) / entry * sign * 100.0) if entry > 0 and price > 0 else 0.0
        margin = float(pos.get("margin_usd") or 0.0)
        margin_roi = unrealized / margin * 100.0 if margin > 0 else 0.0
        progress_r = sign * (price - entry) / risk if risk > 0 else 0.0
        tp1_done = bool(pos.get("tp1_done"))
        next_target = tp2 if tp1_done else tp1
        next_name = "TP2" if tp1_done else "TP1"
        target_gap = abs(next_target - price) / price * 100.0 if next_target > 0 and price > 0 else None

        # Closed-candle V2.2 context; risk updates with every live mark.
        df15, _df15_alias, df1h, _df1h_alias = frames
        health, checks, structure = None, {}, "NOT_AVAILABLE"
        if df15 is not None and len(df15) and df1h is not None and len(df1h):
            key = (side, df15.index[-1], df1h.index[-1], pos.get("strategy_version"))
            cached = self._health_cache.get(symbol)
            if cached is None or cached[0] != key:
                try:
                    health_version="V3.1B" if pos.get("engine")=="EMA_V31B" else pos.get("strategy_version")
                    cached = (key, trend_health(df1h, df15, side, health_version))
                except Exception:
                    cached = (key, (None, {}, "DATA_ERROR"))
                self._health_cache[symbol] = cached
            health, checks, structure = cached[1]
        health_label = ("N/A" if health is None else "STRONG" if health >= 80 else
                        "HEALTHY" if health >= 60 else "CAUTION" if health >= 40 else "WEAK")
        risk_score, risk_label, buffer_r = position_risk(side, entry, price, risk, active_sl, structure)
        if risk_label in {"CRITICAL", "HIGH"} or health_label == "WEAK":
            health_icon = "🔴"
        elif risk_label in {"CAUTION", "UNKNOWN"} or health_label in {"CAUTION", "N/A"} or structure in {"DATA_ERROR", "NOT_AVAILABLE", "INSUFFICIENT_STRUCTURE"}:
            health_icon = "🟠"
        else:
            health_icon = "🟢"
        alignment = ",".join(f"{name}:{'+' if ok else '-'}" for name, ok in checks.items()) or "data unavailable"
        buffer_text = f"{buffer_r:+.2f}R" if buffer_r is not None else "N/A"

        tp1_touched = tp1 > 0 and (price >= tp1 if side == "long" else price <= tp1)
        tp2_touched = tp2 > 0 and (price >= tp2 if side == "long" else price <= tp2)
        tp1_state = "HIT" if tp1_done else ("TOUCHED / MANAGING" if tp1_touched else "WAIT")
        tp2_state = "TOUCHED" if tp2_touched else ("WAIT" if tp2 > 0 else "NOT SET")
        stop_label = "LOCK SL" if tp1_done else "INITIAL SL"
        target_text = f"{next_name} in {target_gap:.2f}%" if target_gap is not None else f"{next_name} N/A"
        engine = str(pos.get("strategy_id") or self._engine_from_record(pos))
        return (
            f"{health_icon} {symbol.split('/')[0]} OPEN {side.upper()} | Engine={engine} | "
            f"Entry={entry:.8g} Mark={price:.8g} | "
            f"uPnL={unrealized:+.4f} USDT ({pnl_pct:+.2f}% price, {margin_roi:+.2f}% margin ROI) "
            f"[gross, excl. fees/funding] | R={progress_r:+.2f} | "
            f"{stop_label}={active_sl:.8g} | TP1={tp1:.8g} {tp1_state} | "
            f"TP2={tp2:.8g} {tp2_state} | Next={target_text} | "
            f"Size={amount:.8g} | TREND HEALTH={health_label} {health if health is not None else '—'}/100 "
            f"[{alignment}] | POSITION RISK={risk_label} {risk_score if risk_score is not None else '—'}/100 "
            f"| SL buffer={buffer_text} | Structure15M={structure}"
        )

    def _maybe_status_log(self):
        if self.strat.strategy_version not in {"V2.2", "V3.0", "V3.1B"}:
            return super()._maybe_status_log()
        now = time.time()
        if now - self._last_status_ts < self.cfg.status_log_interval_sec:
            return
        self._last_status_ts = now
        flat = []
        for symbol in self.cfg.symbols:
            state = self.state.get(symbol) or {}
            if state.get("pos") or state.get("pending"):
                _LOG.info("%s", self._view_line(symbol))
            else:
                latest = self._decision_history.latest(symbol)
                view = self._view.get(symbol, "waiting")
                # Keep operational gates visible even when a previous decision exists.
                reason = latest if latest and view.startswith("15M ") else "preview / waiting next closed bar" if view.startswith("PREVIEW") else view[:100]
                flat.append(f"{symbol.split('/')[0]}={reason}")
        _LOG.info("[EMA %s heartbeat] PAPER | %s | flat=%s | TG=%s", self.active_policy,display_name(self),
                  "; ".join(flat) or "none", self._tg_poll_monitor.status())

    def _view_line(self, symbol: str):
        state = self.state.get(symbol) or {}
        if state.get("pos"):
            return self._view.get(symbol) or f"{symbol.split('/')[0]} OPEN — position monitor warming up"
        return super()._view_line(symbol)

    async def _manage(self, symbol: str, st: dict):
        if st.get("pending"):
            await self._manage_pending(symbol, st)
            return
        pos = st.get("pos") or {}
        if pos.get("engine")=="XAU_V11_PAPER":
            return await self._manage_xau_paper(symbol,st)
        side_txt = str(pos.get("side") or "").lower()
        health_frames = (None, None, None, None)
        if side_txt in {"long", "short"}:
            try:
                df15, _df15_alias, df1h, _df1h_alias = await self._entry_frames(symbol)
                health_frames = (df15, df15, df1h, df1h)
            except Exception as exc:
                _LOG.warning("[%s] 15M/1H position context unavailable: %s", symbol, exc)
        # Let the existing position manager process TP/SL first, then report
        # the refreshed state. The health score is diagnostic only.
        result = await super()._manage(symbol, st)
        refreshed_pos = st.get("pos") or {}
        if refreshed_pos and side_txt in {"long", "short"}:
            try:
                ticker = await self.client.fetch_ticker(symbol)
                price = float((ticker or {}).get("last") or 0.0)
                amount = float(await self.client.fetch_position_amount(symbol, side_txt))
                if price > 0 and amount > 0:
                    if refreshed_pos.get("engine")=="TH_V22":
                        data=await self._primary_data(symbol)
                        as_of=int(time.time())//900*900
                        report=health_review(pr.closed_candles(data[2],data[4],as_of),as_of=as_of,position=side_txt.upper(),entry_ts=int(refreshed_pos["opened_ms"])//1000)
                        self._view[symbol]=f"{pr.root(symbol)} TH {side_txt.upper()} | HEALTH={report['state']} | Mark={price:.8g} | SL={refreshed_pos['sl']:.8g}"
                        return result
                    monitor = self._position_health_report(
                        symbol, refreshed_pos, price, amount, health_frames
                    )
                    self._view[symbol] = monitor
            except Exception as exc:
                _LOG.warning("[%s] position health monitor unavailable: %s", symbol, exc)
        return result

    async def start(self):
        _LOG.info("[EMA HYBRID ROUTER] startup | %s | %s | TH_V22 PRIORITY | EMA_V31B %s | mode=PAPER",
                  display_name(self),self.active_policy,"SELECTIVE" if pr.is_selective(self) else "INDEPENDENT")
        _LOG.info("[EMA 3 ENGINE | XAU] enabled=%s | %s | %s | single TP=1.35R risk=0.25%% cost<=0.20R | PAPER only",self.xau_paper_enabled,self._xau_profile_label(),"ADX>=20 CHOP<=58 SL=4.5ATR M15 max5" if self._xau_profile_label()=="H4/H1/M15" else "ADX>=22 CHOP<=55 SL=2.5ATR H1 max3")
        _LOG.info("[EMA STATS] layout=compact | /statsdetail=full journal analytics")
        return await super().start()


async def _main():
    from bitget_live import live_requested
    if live_requested():
        from live_runtime import run
        return await run(core)
    bot = Bot()
    telemetry_task = asyncio.create_task(heartbeat_loop(
        lambda: {"openPositions": bot.open_position_count()}
    ))
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.ensure_future(bot.stop()))
        except (NotImplementedError, AttributeError):
            pass
    # Independent signal-only worker. Only outbound Telegram callbacks and its
    # own alert dedup file are provided; no trading client or state is shared.
    async def history_startup_audit():
        for kind in ("check","history","fills","orders"):
            try:
                report=await real_history.read(kind)
                _LOG.info("%s",real_history.audit_line(report))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _LOG.warning("[BITGET REAL REPORT] startup %s failed: %s",kind,type(exc).__name__)
    history_task=asyncio.create_task(history_startup_audit()) if bot.cfg.exchange_id=="bitget" else None
    xau_task = None
    try:
        try:
            from xau_challenge_signal import Scanner
            bot._xau_signal = Scanner(bot.cfg.state_dir, bot.tg.send_text, bot.tg._send_photo)
        except Exception:
            _LOG.warning("[XAU CHALLENGE SIGNAL ONLY] scanner unavailable; EMA unaffected")
            bot._xau_signal = None
        await bot.start()
        if bot._xau_signal is not None:
            xau_task = asyncio.create_task(bot._xau_signal.run_forever(), name="xau-signal-only")
        await bot.run_forever()
    finally:
        if history_task:
            history_task.cancel()
            await asyncio.gather(history_task,return_exceptions=True)
        if xau_task is not None:
            xau_task.cancel()
            try:
                await xau_task
            except asyncio.CancelledError:
                pass
            except Exception:
                _LOG.warning("[XAU CHALLENGE SIGNAL ONLY] worker stopped")
        telemetry_task.cancel()
        try:
            await telemetry_task
        except asyncio.CancelledError:
            pass
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(_main())

