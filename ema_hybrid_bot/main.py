"""EMA Hybrid BeSight Improved runtime — HMA 1H bias / 5M entry / 15M quality.

1H HMA16/32 + slope + market structure + RSI14 directional bias
5M EMA8/13 fresh crossover aligned with 1H bias
15M Structure + EMA20 + ADX14 + CHOP14 context score (60/100 minimum)

Keeps the proven EMA Hybrid runtime/journal/Telegram lifecycle code in main_core.py,
plus XAU/XAG correlation protection and sync/async client compatibility.
"""
from __future__ import annotations

import asyncio
import inspect
import os
import re
import signal
import time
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

    async def _command_loop(self):
        """Poll Telegram and dispatch the command token, including /command@BotName."""
        while self._running:
            try:
                updates = await self.tg.get_updates(self._tg_offset + 1)
                for update in updates:
                    self._tg_offset = max(self._tg_offset, int(update.get("update_id", 0)))
                    msg = update.get("message") or update.get("edited_message") or {}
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
                "🤖 EMA Hybrid — Telegram Commands\n"
                "/help — แสดงคำสั่งทั้งหมด\n"
                "/status — สถานะสัญลักษณ์และการสแกน\n"
                "/positions — Position + PnL + TP + Health score\n"
                "/balance — ยอด Balance USDT จาก OKX\n"
                "/stats — สรุปผลเทรด\n"
                "/restats — ล้างประวัติ Trade Journal และรีเซ็ตสถิติทั้งหมด\n"
                "/symbols — รายชื่อตลาดที่ติดตาม\n"
                "/mode — โหมด PAPER/LIVE และค่าความเสี่ยง\n\n"
                "ทุกคำสั่งเป็นแบบอ่านข้อมูล ไม่ส่งคำสั่งเปิด/ปิด Position"
            )
            return

        if cmd == "/status":
            lines = ["🤖 EMA Hybrid — " + ("PAPER" if self.cfg.paper else "LIVE"),
                     "Running: " + ("YES" if self._running else "NO")]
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
            balance = await self.client.fetch_balance_usdt()
            await self.tg.send_text(f"💰 OKX Balance: {balance:.2f} USDT")
            return

        if cmd == "/stats":
            await self.tg.send_text(await self._build_stats_report())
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
                        "🧹 PAPER trade history and statistics cleared\\n"
                        f"Deleted local journal records: {previous_count}\\n"
                        "Stats: เริ่มนับใหม่จากศูนย์\\n"
                        "หมายเหตุ: ลบเฉพาะไฟล์ Trade Journal ในบอท ไม่ได้ลบประวัติคำสั่งซื้อขายบน OKX"
                    )
                except Exception as exc:
                    _LOG.exception("[RESTATS] clear failed: %s", exc)
                    await self.tg.send_text(f"❌ Clear trade history failed: {str(exc)[:180]}")
                    return
            else:
                await self.tg.send_text(
                    "⚠️ /restats ล้างได้เฉพาะ PAPER Trade Journal เท่านั้น\\n"
                    "LIVE stats อ่านจากประวัติบน OKX จึงไม่ได้ลบหรือแก้ไขข้อมูลบน Exchange"
                )
            await self.tg.send_text(await self._build_stats_report())
            return

        if cmd == "/symbols":
            await self.tg.send_text("📋 Watched Symbols\n" + "\n".join("- " + s for s in self.cfg.symbols))
            return

        if cmd == "/mode":
            await self.tg.send_text(
                "⚙️ Runtime Configuration\n"
                f"Mode: {'PAPER' if self.cfg.paper else 'LIVE'}\n"
                f"Leverage: x{self.cfg.leverage}\n"
                f"Margin/position: {self.cfg.margin_per_position_usd:.2f} USDT\n"
                f"Max positions: {self.cfg.max_positions}\n"
                "Engines: SMC_ICT + MA_CROSS"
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
                return
        return await self._scan_active_engines(symbol, st)

    METAL_CORR_GUARD = os.getenv("EMA_METAL_CORR_GUARD", "true").strip().lower() in {
        "1", "true", "yes", "on",
    }

    def __init__(self):
        super().__init__()
        # Keep the SMC_ICT + MA_CROSS router created by main_core.Bot.
        _LOG.info("[EMA HYBRID ROUTER] ACTIVE | SMC_ICT + MA_CROSS | BESIGHT/MTF_STACK DISABLED")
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

    async def _smc_frames(self, symbol: str):
        return await asyncio.gather(self._frame(symbol, "1d", 1440, 260), self._frame(symbol, "1m", 1, 240))

    def _active_slot_count(self) -> int:
        open_positions = self.open_position_count()
        pending_orders = sum(1 for state in self.state.values() if (state or {}).get("pending"))
        return open_positions + pending_orders

    def _set_view_v3(self, symbol: str, df5, df15, df1h, df4h, daily=None, df1m=None):
        """Render per-engine diagnostics for the currently enabled router."""
        try:
            px = float(df5["close"].iloc[-1]) if len(df5) else 0.0
            status = self.strat.entry_status(
                df4h, df1h, df15, df5, daily=daily, df1m=df1m
            )
            mode = "PAPER" if self.cfg.paper else "LIVE"
            status = status.replace("Schedule=24/7 PAPER", f"Schedule={mode} | Crypto 24/7, commodities 24/5")
            status = status.replace("Schedule=24/5 LIVE", f"Schedule={mode} | Crypto 24/7, commodities 24/5")
            self._view[symbol] = f"5M px={px:.6g} | {status}"
        except Exception as exc:
            self._view[symbol] = f"EMA Hybrid engine diagnostics error: {str(exc)[:140]}"

    async def _scan_active_engines(self, symbol: str, st: dict):
        if st.get("pending") or self._active_slot_count() >= self.cfg.max_positions:
            self._view[symbol] = "SMC_ICT LIMIT PENDING" if st.get("pending") else f"POSITION LIMIT {self.cfg.max_positions}"
            return
        df5, df15, df1h, df4h = await self._entry_frames(symbol)
        daily, df1m = await self._smc_frames(symbol)
        if min(len(df5),len(df15),len(df1h),len(df4h)) < 60 or min(len(daily),len(df1m)) < 35:
            self._view[symbol] = f"WARMUP | 5M={len(df5)} 15M={len(df15)} 1H={len(df1h)} 4H={len(df4h)} D={len(daily)} 1M={len(df1m)}"
            return
        self._set_view_v3(symbol,df5,df15,df1h,df4h,daily=daily,df1m=df1m)
        bar_key=df5.index[-1].isoformat()
        if st.get("last_bar")==bar_key: return
        st["last_bar"]=bar_key
        self._save_state()
        sig=self.strat.generate_entry(df4h,df1h,df15,df5,has_open_position=False,daily=daily,df1m=df1m)
        if sig is None: return
        engine=str(getattr(self.strat,"last_engine_status",{}).get("selected") or "UNKNOWN").upper()
        direction="long" if sig.side==besight_strategy.Side.LONG else "short"
        ticker=await self.client.fetch_ticker(symbol)
        market_px=float((ticker or {}).get("last") or 0.0)
        signal_entry,signal_sl,signal_tp=float(sig.entry_price),float(sig.stop_loss),float(sig.take_profit)
        atr=float(getattr(sig,"atr",0.0) or 0.0)
        entry,sl,tp=signal_entry,signal_sl,signal_tp
        if engine=="SMC_ICT":
            if market_px<=0 or not ((direction=="long" and entry<market_px) or (direction=="short" and entry>market_px)):
                self._view[symbol]="SMC_ICT LIMIT BLOCKED — OTE is no longer passive"; return
        elif engine=="MA_CROSS":
            if market_px<=0: return
            sl_dist,tp_dist=abs(signal_entry-signal_sl),abs(signal_tp-signal_entry)
            entry=market_px
            sl=entry-sl_dist if direction=="long" else entry+sl_dist
            tp=entry+tp_dist if direction=="long" else entry-tp_dist
        else:
            _LOG.error("[%s] unsupported engine selected: %s",symbol,engine); return
        risk=abs(entry-sl)
        if not (entry>0 and risk>0 and ((direction=="long" and sl<entry<tp) or (direction=="short" and tp<entry<sl))):
            self._view[symbol]="ENTRY BLOCKED — invalid Entry/SL/TP geometry"; return
        balance=await self.client.fetch_balance_usdt()
        margin=float(self.cfg.margin_per_position_usd)
        if balance<margin: self._view[symbol]=f"INSUFFICIENT BALANCE ${balance:.2f}"; return
        notional=margin*float(self.cfg.leverage)
        amount=notional/entry
        if amount<=0 or amount*entry<5: return
        side="buy" if direction=="long" else "sell"
        if engine=="SMC_ICT":
            expiry=max(1,int(os.getenv("SMC_LIMIT_EXPIRY_MINUTES","90")))
            try:
                order=await self.client.create_limit_order(symbol,side,amount,pos_side=direction,price=entry,tp_price=tp,sl_price=sl)
            except Exception as exc:
                _LOG.exception("[%s] SMC_ICT limit placement failed",symbol)
                await self.tg.send_text(f"❌ *{symbol.split('/')[0]} SMC_ICT LIMIT FAILED*\n{str(exc)[:160]}"); return
            order_id=str(getattr(order,"order_id",None) or getattr(order,"id",None) or "")
            if not order_id: _LOG.error("[%s] SMC_ICT response missing order id",symbol); return
            st["pending"]={"order_id":order_id,"side":direction,"entry":entry,"sl":sl,"tp":tp,"amount":amount,"atr":atr,
                "margin_usd":margin,"trigger":str(sig.trigger),"created_ms":int(time.time()*1000),
                "expires_ms":int(time.time()*1000)+expiry*60_000}
            self._save_state()
            tp1=entry+self.TP1_R*risk if direction=="long" else entry-self.TP1_R*risk
            caption=(f"🟡 *{symbol.split('/')[0]} SMC_ICT LIMIT PENDING*\nEntry `{entry:.8g}` | SL `{sl:.8g}` | TP1 `{tp1:.8g}` | TP2 `{tp:.8g}`\nEngine: `SMC_ICT`\n{str(sig.reason)[:220]}")
            chart=None
            try:
                if core.ema_build_entry_chart is not None:
                    chart=core.ema_build_entry_chart(symbol,df5,direction.upper(),entry,sl,tp1,tp,ema_fast_len=8,ema_slow_len=13,tf_label="5M")
            except Exception as exc: _LOG.warning("[%s] SMC chart failed: %s",symbol,exc)
            if chart: await self.tg._send_photo(chart,caption)
            else: await self.tg.send_text(caption)
            return
        try:
            order=await self.client.create_order(symbol,side,amount,pos_side=direction,tp_price=tp,sl_price=sl)
        except Exception as exc:
            _LOG.exception("[%s] MA_CROSS market entry failed",symbol)
            await self.tg.send_text(f"❌ *{symbol.split('/')[0]} MA_CROSS ENTRY FAILED*\n{str(exc)[:160]}"); return
        fill=float(getattr(order,"avg_price",0.0) or getattr(order,"price",0.0) or market_px)
        risk=abs(fill-sl)
        tp1=fill+self.TP1_R*risk if direction=="long" else fill-self.TP1_R*risk
        st["pos"]={"side":direction,"entry":fill,"sl":sl,"initial_sl":sl,"tp":tp,"risk":risk,"risk_atr":atr,
            "risk_source":"MA_CROSS_SWING","tp1_price":tp1,"tp2_rr":abs(tp-fill)/risk if risk else 0.0,
            "amount":float(getattr(order,"amount",0.0) or amount),"margin_usd":margin,"leverage":self.cfg.leverage,
            "notional_usd":notional,"opened_ms":int(time.time()*1000),"exit_bar":None,"best_price":fill,"lock_stage":0,
            "setup":str(getattr(sig.setup,"value",sig.setup)),"q_1h":0.0,"room_pct":0.0,"trigger":str(sig.trigger),"strategy_id":"MA_CROSS"}
        self._save_state()
        caption=(f"🟢 *{symbol.split('/')[0]} MA_CROSS {direction.upper()}*\nEntry `{fill:.8g}` | SL `{sl:.8g}` | TP1 `{tp1:.8g}` | TP2 `{tp:.8g}`\nEngine: `MA_CROSS`\n{str(sig.reason)[:220]}")
        chart=None
        try:
            if core.ema_build_entry_chart is not None:
                chart=core.ema_build_entry_chart(symbol,df5,direction.upper(),fill,sl,tp1,tp,ema_fast_len=8,ema_slow_len=13,tf_label="5M")
        except Exception as exc: _LOG.warning("[%s] MA_CROSS chart failed: %s",symbol,exc)
        if chart: await self.tg._send_photo(chart,caption)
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
            "trigger":str(pending.get("trigger") or "SMC_ICT|LIMIT|ENGINE_TP2"),"strategy_id":"SMC_ICT"}
        st["pending"]=None; self._save_state()
        await self.tg.send_text(f"🟢 *{symbol.split('/')[0]} SMC_ICT LIMIT FILLED* `{fill:.8g}`\nSL `{pending['sl']:.8g}` | TP1 `{tp1:.8g}` | TP2 `{pending['tp']:.8g}`")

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

        # BeSight Improved is now the active BeSight engine; no shadow PAPER observer.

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

        # Context score: closed-candle alignment only. This is a diagnostic,
        # not an entry filter, stop adjustment, or automatic exit condition.
        df5, df15, df1h, df4h = frames
        checks = []
        def add_check(df, fast, slow, weight, label):
            a, b = self._health_ema(df, fast), self._health_ema(df, slow)
            if a is None or b is None:
                return
            aligned = (a > b) if side == "long" else (a < b)
            checks.append((weight, weight if aligned else 0, label, aligned))
        add_check(df4h, 20, 50, 25, "4H")
        add_check(df1h, 20, 50, 25, "1H")
        ema15 = self._health_ema(df15, 20)
        if ema15 is not None and len(df15):
            aligned = float(df15["close"].iloc[-1]) > ema15 if side == "long" else float(df15["close"].iloc[-1]) < ema15
            checks.append((20, 20 if aligned else 0, "15M", aligned))
        add_check(df5, 8, 13, 20, "5M")
        if df15 is not None and len(df15) >= 20:
            delta = df15["close"].diff()
            gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
            loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
            denom = float(loss.iloc[-1])
            rsi = 100.0 if denom <= 1e-12 else 100.0 - (100.0 / (1.0 + float(gain.iloc[-1]) / denom))
            aligned = rsi >= 50.0 if side == "long" else rsi <= 50.0
            checks.append((10, 10 if aligned else 0, "RSI", aligned))
        available = sum(item[0] for item in checks)
        health = round(sum(item[1] for item in checks) / available * 100.0) if available else None
        if health is None:
            health_label = "N/A"
        elif health >= 80:
            health_label = "STRONG"
        elif health >= 60:
            health_label = "HEALTHY"
        elif health >= 40:
            health_label = "CAUTION"
        else:
            health_label = "WEAK"
        alignment = ",".join(f"{name}:{'+' if ok else '-'}" for _, _, name, ok in checks) or "data unavailable"

        tp1_touched = tp1 > 0 and (price >= tp1 if side == "long" else price <= tp1)
        tp2_touched = tp2 > 0 and (price >= tp2 if side == "long" else price <= tp2)
        tp1_state = "HIT" if tp1_done else ("TOUCHED / MANAGING" if tp1_touched else "WAIT")
        tp2_state = "TOUCHED" if tp2_touched else ("WAIT" if tp2 > 0 else "NOT SET")
        stop_label = "LOCK SL" if tp1_done else "INITIAL SL"
        target_text = f"{next_name} in {target_gap:.2f}%" if target_gap is not None else f"{next_name} N/A"
        engine = str(pos.get("strategy_id") or self._engine_from_record(pos))
        return (
            f"{symbol.split('/')[0]} OPEN {side.upper()} | Engine={engine} | "
            f"Entry={entry:.8g} Mark={price:.8g} | "
            f"uPnL={unrealized:+.4f} USDT ({pnl_pct:+.2f}% price, {margin_roi:+.2f}% margin ROI) "
            f"[gross, excl. fees/funding] | R={progress_r:+.2f} | "
            f"{stop_label}={active_sl:.8g} | TP1={tp1:.8g} {tp1_state} | "
            f"TP2={tp2:.8g} {tp2_state} | Next={target_text} | "
            f"Size={amount:.8g} | HEALTH={health_label} {health if health is not None else '—'}/100 "
            f"[{alignment}]"
        )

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
        side_txt = str(pos.get("side") or "").lower()
        health_frames = (None, None, None, None)
        if side_txt in {"long", "short"}:
            try:
                df5, df15, df1h, df4h = await self._entry_frames(symbol)
                health_frames = (df5, df15, df1h, df4h)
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
                    monitor = self._position_health_report(
                        symbol, refreshed_pos, price, amount, health_frames
                    )
                    self._view[symbol] = monitor
            except Exception as exc:
                _LOG.warning("[%s] position health monitor unavailable: %s", symbol, exc)
        return result

    async def start(self):
        _LOG.info("[EMA HYBRID ROUTER] startup | active=SMC_ICT,MA_CROSS | disabled=BESIGHT,MTF_STACK")
        return await super().start()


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
