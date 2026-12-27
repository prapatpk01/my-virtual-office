"""EMA Hybrid Pro Advanced runtime using the existing OKX execution infrastructure."""
from __future__ import annotations

import asyncio
import importlib.util
import inspect
import math
import json
import os
import signal
import sys
import time
from datetime import datetime, timezone

import pandas as pd
from adaptive_v2 import record_version
from tri_core_display import name as display_name
from accounting_v21 import VERSION, LEGACY_RATE, fee_schedule, account_snapshot, mark_from_ticker, settle_funding, record_size_change

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HMA = os.path.join(ROOT, "hma_bot")
if HMA not in sys.path:
    sys.path.insert(0, HMA)

import main_v15 as base
from chart_engine import build_entry_chart as ema_build_entry_chart

# main_v3 resolves its chart renderer from the original HMA base module.
# Bind the shared chart renderer for the EMA Hybrid 15M entry runtime.
base.v14.v13.v12.v11.v10.v9.v8.v7.v5.v4.v3.base.build_entry_chart = ema_build_entry_chart

_strategy_path = os.path.join(HERE, "strategy.py")
_strategy_spec = importlib.util.spec_from_file_location("ema_hybrid_bot_strategy", _strategy_path)
if _strategy_spec is None or _strategy_spec.loader is None:
    raise ImportError(f"Cannot load EMA Hybrid strategy: {_strategy_path}")
_strategy_module = importlib.util.module_from_spec(_strategy_spec)
sys.modules[_strategy_spec.name] = _strategy_module
_strategy_spec.loader.exec_module(_strategy_module)
EMAHybridProStrategy = _strategy_module.EMAHybridProStrategy

_LOG = base._LOG


def _ohlcv_to_df(raw):
    if not raw:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    rows = [list(r[:6]) for r in raw if len(r) >= 6]
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
    df.index = pd.to_datetime(df.pop("timestamp"), unit="ms", utc=True)
    return df


def _setup_key_from_trigger(trigger: str) -> str:
    t = str(trigger or "").upper()
    if "XAU_V11_PAPER" in t:
        return "XAU_V11_PAPER"
    if "EMA_V31B" in t:
        return "EMA_V31B"
    if "TH_V22" in t:
        return "TH_V22"
    if "SMC_ICT" in t:
        return "SMC_ICT"
    if "MA_CROSS" in t:
        return "MA_CROSS"
    if "BESIGHT_DYN_EARLY_" in t:
        return "D_DYNAMIC_EARLY"
    if "BESIGHT_A_CROSS_" in t:
        return "A_EMA_CROSS"
    if "BESIGHT_B_RECLAIM_" in t:
        return "B_EMA13_RECLAIM"
    if "BESIGHT_C_BOS_RETEST_" in t:
        return "C_MICRO_BOS_RETEST"
    return "LEGACY"

def _setup_label_from_trigger(trigger: str) -> str:
    if "XAU_V11_PAPER" in str(trigger).upper():
        return "XAU V1.1 H4/H1 PAPER"
    key = _setup_key_from_trigger(trigger)
    return {
        "TH_V22": "TREND HUNTER V2.2",
        "EMA_V31B": "EMA V3.1B",
        "SMC_ICT": "SMC/ICT LIMIT ENTRY",
        "MA_CROSS": "MA CROSSOVER",
        "D_DYNAMIC_EARLY": "D · DYNAMIC EARLY",
        "A_EMA_CROSS": "A · EMA8/13 CROSS",
        "B_EMA13_RECLAIM": "B · EMA13 RECLAIM",
        "C_MICRO_BOS_RETEST": "C · MICRO BOS + RETEST",
        "LEGACY": "LEGACY / PRE-BESIGHT",
    }.get(key, "LEGACY / PRE-BESIGHT")


def _setup_label_from_text(text: str) -> str | None:
    upper = str(text or "").upper()
    if "V3.1B" in upper and ("EMA HYBRID" in upper or "MA_CROSS" in upper):
        return "EMA HYBRID V3.1B — ADAPTIVE FLOW"
    if "V3.0" in upper and ("EMA HYBRID" in upper or "MA_CROSS" in upper):
        return "EMA HYBRID V3.0 — MA MOMENTUM"
    if "SMC_ICT" in upper:
        return "SMC/ICT LIMIT ENTRY"
    if "MA_CROSS" in upper:
        return "MA CROSSOVER"
    if "BESIGHT_DYN_EARLY_" in upper:
        return "D · DYNAMIC EARLY"
    if "BESIGHT_A_CROSS_" in upper or "EMA5M_CROSS_" in upper:
        return "A · EMA8/13 CROSS"
    if "BESIGHT_B_RECLAIM_" in upper:
        return "B · EMA13 RECLAIM"
    if "BESIGHT_C_BOS_RETEST_" in upper:
        return "C · MICRO BOS + RETEST"
    return None


def _ema_runtime_text(text: str) -> str:
    """Rewrite inherited HMA labels and expose the active EMA setup engine."""
    if not isinstance(text, str):
        return text
    replacements = (
        (" | Final TP `", " | TP2 Liquidity/Swing `"),
        ("T1 `+0.6%` → lock `+0.3%` | T2 `+1.0%` → lock `+0.7%`", "TP1 `+1.22R` → trim `70%` + SL `BE+0.15R` | TP2 `+1.68R` close remaining `30%`"),
        ("Stage 1 `+0.7%` → lock `+0.4%` | Stage 2 `+1.1%` → lock `+0.75%`", "TP1 `+1.22R` → trim `70%` + SL `BE+0.15R` | TP2 `+1.68R` close remaining `30%`"),
        ("15M `PULLBACK` → 15M `", "15M Trigger `"),
    )
    for old, new in replacements:
        text = text.replace(old, new)

    # Do not infer an open-position engine from unrelated text elsewhere in
    # reports (e.g. the BY ENGINE table contains the literal "SMC_ICT").
    # Stats/recovery summaries already label each position from its own trigger.
    upper = text.upper()
    is_report = any(marker in upper for marker in (
        "EMA HYBRID ADVANCED STATS",
        "EMA HYBRID — STATS",
        "TRI-CORE — STATS",
        "STRATEGY LOGIC",
        "PAPER TRADE STATS REFRESHED",
        "OVERALL —",
        "BY ENGINE —",
        "BY SYMBOL —",
    ))
    if is_report:
        return text

    setup_label = _setup_label_from_text(text)
    if setup_label and "Setup Engine:" not in text:
        lines = text.splitlines()
        if lines:
            lines.insert(1, f"Setup Engine: `{setup_label}`")
            text = "\n".join(lines)
    return text


async def _await_if_needed(value):
    """Compatibility guard for legacy notifier wrappers that may return None/bool."""
    if inspect.isawaitable(value):
        return await value
    return value


class Bot(base.Bot):
    TP1_R = 1.22
    TP1_TRIM_PCT = 0.70
    TP1_LOCK_R = float(os.getenv("EMA_ADV_TP1_LOCK_R", "0.15"))

    def __init__(self):
        super().__init__()
        self.accounting_legacy_fee = float(self.cfg.fee_rate)
        self.cfg.fee_rate, self.paper_maker_fee = fee_schedule(self.cfg.exchange_id)
        self.client._fee_rate = self.cfg.fee_rate
        _LOG.info("[EMA ACCOUNTING] version=%s exchange=%s PAPER taker=%.6f maker-reference=%.6f", VERSION, self.cfg.exchange_id, self.cfg.fee_rate, self.paper_maker_fee)
        self.strat = EMAHybridProStrategy(self.cfg.strategy_config())
        self._okx_reconnect_lock = asyncio.Lock()
        # Short-lived closed-candle cache avoids repeated identical OKX OHLCV
        # downloads from the scan loop and the open-position health monitor.
        self._ohlcv_cache = {}
        self._ohlcv_cache_ttl = {
            "15m": max(1.0, float(os.getenv("EMA_OHLCV_CACHE_15M_SEC", "10"))),
            "1h": max(1.0, float(os.getenv("EMA_OHLCV_CACHE_1H_SEC", "30"))),
        }
        self._ema_journal_path = os.path.join(self.cfg.state_dir, "ema_hybrid_trades.jsonl")
        self._ema_stats_reset_path = os.path.join(self.cfg.state_dir, "ema_hybrid_stats_reset.json")
        self.ema_journal = self._load_ema_journal()
        self._ema_stats_reset_ms = self._load_ema_stats_reset_ms()
        try:
            with open(self._ema_stats_reset_path, encoding="utf-8") as f:
                self._paper_start_balance = float(json.load(f)["account_start_balance"])
        except (OSError, ValueError, TypeError, KeyError):
            self._paper_start_balance = None
        self._initialize_stats_v2()

        previous_send_text = self.tg.send_text
        previous_send_photo = self.tg._send_photo

        async def ema_text(text: str) -> bool:
            result = await _await_if_needed(previous_send_text(_ema_runtime_text(text)))
            return bool(result)

        async def ema_photo(path: str, caption: str) -> bool:
            result = await _await_if_needed(previous_send_photo(path, _ema_runtime_text(caption)))
            return bool(result)

        self.tg.send_text = ema_text
        self.tg._send_photo = ema_photo

    @staticmethod
    def _engine_from_record(record: dict) -> str:
        """Resolve engine attribution from immutable entry trigger before optional metadata."""
        trigger = str(record.get("trigger") or "").upper()
        if "XAU_V11_PAPER" in trigger or record.get("engine")=="XAU_V11_PAPER":
            return "XAU_V11_PAPER"
        if "EMA_V31B" in trigger or record.get("engine")=="EMA_V31B":
            return "EMA_V31B"
        if "TH_V22" in trigger or record.get("engine")=="TH_V22":
            return "TH_V22"
        if "SMC_ICT" in trigger:
            return "SMC_ICT"
        if "MA_CROSS" in trigger:
            return "MA_CROSS"
        for field in ("engine", "strategy_id"):
            value = str(record.get(field) or "").strip().upper()
            if value in {"SMC_ICT", "MA_CROSS", "BESIGHT", "MTF_STACK"}:
                return value
        if "BESIGHT" in trigger:
            return "BESIGHT"
        if "MTF_STACK" in trigger:
            return "MTF_STACK"
        return "LEGACY" if not trigger else "UNKNOWN"

    def _load_ema_stats_reset_ms(self) -> int:
        """Load the persistent stats baseline without modifying the append-only trade journal."""
        try:
            with open(self._ema_stats_reset_path, encoding="utf-8") as f:
                data = json.load(f)
            return max(0, int(data.get("reset_ms") or 0))
        except (FileNotFoundError, OSError, ValueError, TypeError, json.JSONDecodeError):
            return 0

    def _reset_ema_stats(self) -> int:
        """Start a fresh v2 stats window; /restats separately clears the PAPER journal."""
        reset_ms = int(time.time() * 1000)
        os.makedirs(self.cfg.state_dir, exist_ok=True)
        tmp_path = self._ema_stats_reset_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            payload = {"schema_version": 2, "reset_ms": reset_ms, "reset_reason": "telegram_restats"}
            if getattr(self, "_paper_start_balance", None) is not None:
                payload["account_start_balance"] = self._paper_start_balance
            json.dump(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, self._ema_stats_reset_path)
        self._ema_stats_reset_ms = reset_ms
        return reset_ms

    def _initialize_stats_v2(self) -> None:
        """Preserve V1/V2 history; a deploy must never implicitly reset the journal."""
        _LOG.info("[EMA STATS] preserved %d journal records; baseline=%d",
                  len(self.ema_journal), self._ema_stats_reset_ms)

    def _load_ema_journal(self) -> list[dict]:
        rows: list[dict] = []
        try:
            with open(self._ema_journal_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # Recover adjacent JSON objects if an earlier writer left
                    # multiple records on one physical line (JSONL corruption).
                    decoder = json.JSONDecoder()
                    cursor = 0
                    recovered = 0
                    while cursor < len(line):
                        while cursor < len(line) and line[cursor].isspace():
                            cursor += 1
                        if cursor >= len(line):
                            break
                        try:
                            row, end = decoder.raw_decode(line, cursor)
                        except json.JSONDecodeError as exc:
                            _LOG.warning(
                                "[EMA STATS] journal parse stopped at offset %d: %s",
                                cursor, exc,
                            )
                            break
                        if isinstance(row, dict):
                            rows.append(row)
                            recovered += 1
                        cursor = end
                    if recovered == 0:
                        _LOG.warning("[EMA STATS] journal line contained no recoverable records")
        except (FileNotFoundError, OSError):
            return []

        # Preserve every historical trade. Filtering non-BeSight rows here
        # silently deletes MTF_STACK/MA_CROSS attribution across restarts.
        return rows

    def _append_ema_trade(self, row: dict) -> None:
        try:
            os.makedirs(self.cfg.state_dir, exist_ok=True)
            with open(self._ema_journal_path, "a") as f:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
            self.ema_journal.append(row)
        except OSError as exc:
            _LOG.error("[EMA STATS] journal write failed: %s", exc)

    def _paper_trade_finalize(self, symbol: str, pos: dict, final_order, exit_reason: str) -> dict | None:
        if not self.cfg.paper or pos.get("ema_trade_journaled"):
            return None
        entry = float(pos.get("entry") or 0.0)
        initial_amount = float(pos.get("initial_amount") or 0.0)
        if initial_amount <= 0:
            initial_amount = float(pos.get("amount") or 0.0) + float(pos.get("tp1_trimmed") or 0.0)
        tp1_net = float(pos.get("tp1_net_pnl") or 0.0)
        final_gross = float(getattr(final_order, "realized_pnl", 0.0) or 0.0)
        final_fee = float(getattr(final_order, "fee_cost", 0.0) or 0.0)
        tp1_gross = float(pos.get("tp1_gross_pnl", tp1_net) or 0.0)
        tp1_fees = float(pos.get("tp1_fees") or 0.0)
        # Entry fee is captured from the actual OKX fill (or PAPER simulator)
        # and persisted with the position. Only legacy positions fall back to
        # the configured rate; keep that estimate explicitly labelled.
        stored_open_fee = pos.get("open_fee")
        open_fee = (
            float(stored_open_fee)
            if stored_open_fee is not None
            else initial_amount * entry * float(pos.get("fee_rate", LEGACY_RATE))
        )
        open_fee_source = str(pos.get("open_fee_source") or (
            "CONFIG_ESTIMATE_LEGACY" if stored_open_fee is None else "RECORDED_FILL"
        ))
        gross = tp1_gross + final_gross
        # fee_cost is signed: positive = charged, negative = rebate.
        fees = tp1_fees + final_fee + open_fee
        funding = float(pos.get("funding_fee") or 0.0)
        net = gross - fees - funding
        initial_stop = float(pos.get("initial_sl") or 0.0)
        risk = abs(entry-initial_stop) if initial_stop > 0 else float(pos.get("risk") or 0.0)
        risk_usd = risk * initial_amount
        open_ms = int(pos.get("opened_ms") or 0)
        close_ms = int(time.time() * 1000)
        trigger = str(pos.get("trigger") or "")
        setup_key = _setup_key_from_trigger(trigger)
        row = {
            "schema_version": 3,
            "exchange_id": pos.get("exchange_id", "LEGACY/UNKNOWN"),
            "accounting_version": pos.get("accounting_version", "LEGACY"),
            "fee_model_version": pos.get("fee_model_version", "LEGACY"),
            "fee_rate": pos.get("fee_rate"),
            "trade_id": f"{symbol}:{open_ms}:{close_ms}",
            "open_ms": open_ms,
            "close_ms": close_ms,
            "duration_min": round(max(0, close_ms-open_ms) / 60000, 2) if open_ms else 0.0,
            "symbol": symbol,
            "side": str(pos.get("side") or "").lower(),
            "engine": self._engine_from_record(pos),
            "strategy_id": str(pos.get("strategy_id") or self._engine_from_record(pos)),
            "strategy_version": record_version(pos),
            "entry_score": pos.get("entry_score"),
            "entry_diagnostics": pos.get("entry_diagnostics"),
            "mfe_r": pos.get("mfe_r"), "mae_r": pos.get("mae_r"),
            "entry_trigger": pos.get("entry_trigger"),
            "setup": setup_key,
            "trigger": trigger,
            "arbitration": str(pos.get("arbitration") or "UNKNOWN"),
            "entry_tf": str(pos.get("entry_tf") or "15m"),
            "context_tf": str(pos.get("context_tf") or "1h"),
            "entry": entry,
            "exit_price": float(getattr(final_order, "avg_price", 0.0) or getattr(final_order, "price", 0.0) or entry),
            "initial_sl": float(pos.get("initial_sl") or pos.get("initial_stop") or 0.0),
            "active_sl": float(pos.get("sl") or 0.0),
            "tp1_price": float(pos.get("tp1_price") or 0.0),
            "tp2_price": float(pos.get("tp") or 0.0),
            "initial_risk": risk,
            "risk_usd": round(risk_usd, 8),
            "initial_amount": initial_amount,
            "margin_usd": float(pos.get("margin_usd") or 0.0),
            "leverage": float(pos.get("leverage") or self.cfg.leverage),
            "notional_usd": float(pos.get("notional_usd") or initial_amount * entry),
            "tp1_done": bool(pos.get("tp1_done")),
            "tp1_trimmed": float(pos.get("tp1_trimmed") or 0.0),
            "tp1_net_pnl": round(tp1_net, 8),
            "tp1_gross_pnl": round(tp1_gross, 8),
            "tp1_fees": round(tp1_fees, 8),
            "final_gross_pnl": round(final_gross, 8),
            "final_fee": round(final_fee, 8),
            "open_fee": round(open_fee, 8),
            "open_fee_source": open_fee_source,
            "funding_fee": round(funding, 8),
            "funding_source": pos.get("funding_source", "NOT_MODELED"),
            "funding_event_count": pos.get("funding_event_count", 0),
            "tp1_actual_pct": round(100*float(pos.get("tp1_trimmed") or 0.0)/initial_amount, 4) if initial_amount else None,
            "margin_roi_pct": round(100*net/float(pos["margin_usd"]), 4) if float(pos.get("margin_usd") or 0.0)>0 else None,
            "gross_pnl": round(gross, 8),
            "total_fees": round(fees, 8),
            "net_pnl": round(net, 8),
            "pnl": round(net, 8),
            "gross_r": round(gross / risk_usd, 6) if risk_usd > 0 else None,
            "net_r": round(net / risk_usd, 6) if risk_usd > 0 else None,
            "realized_r": round(net / risk_usd, 6) if risk_usd > 0 else None,
            "exit_type": str(exit_reason).upper(),
            "risk_source": str(pos.get("risk_source") or "UNKNOWN"),
            "risk_atr": float(pos.get("risk_atr") or 0.0),
        }
        self._append_ema_trade(row)
        pos["ema_trade_journaled"] = True
        _LOG.info(
            "[EMA STATS] completed %s %s setup=%s exit=%s net=%.6f",
            symbol, row["side"], setup_key, exit_reason, net,
        )
        return row

    async def _send_exit_alert(self, symbol: str, pos: dict, exit_reason: str, price: float, row: dict | None = None) -> None:
        if pos.get("ema_exit_alerted"):
            return
        setup = _setup_label_from_trigger(str(pos.get("trigger") or ""))
        side = str(pos.get("side") or "?").upper()
        pnl = float((row or {}).get("pnl") or 0.0)
        if exit_reason == "TP_SINGLE":
            head = "🏁 XAU V1.1 PAPER — SINGLE TP 1.35R HIT"
        elif exit_reason == "TP2":
            head = "🏁 *TP2 HIT — POSITION CLOSED*"
        elif exit_reason == "TP1_LOCK":
            head = "🔒 *TP1 LOCK HIT — POSITION CLOSED*"
        elif exit_reason == "SL":
            head = "🛑 *STOP LOSS HIT — POSITION CLOSED*"
        else:
            head = "📤 *POSITION CLOSED*"
        pnl_line = f"Net PnL: `{pnl:+.4f}` USDT\n" if row is not None else ""
        await self.tg.send_text(
            f"{head}\n"
            f"Symbol: `{symbol.split('/')[0]}` | Side: `{side}`\n"
            f"Setup Engine: `{setup}`\n"
            f"Trigger: `{str(pos.get('trigger') or '—')}`\n"
            f"Exit: `{exit_reason}` @ `{price:.8g}`\n"
            f"{pnl_line}" +
            ("Single TP 1.35R" if pos.get("single_tp") else f"TP1 status: `{'DONE' if pos.get('tp1_done') else 'NOT HIT'}`")
        )
        pos["ema_exit_alerted"] = True

    async def _recover_okx_session(self, reason: str = "") -> None:
        async with self._okx_reconnect_lock:
            exchange = getattr(self.client, "_exchange", None)
            if exchange is None:
                return
            session = getattr(exchange, "session", None)
            if session is not None and not getattr(session, "closed", False):
                return
            _LOG.warning("[OKX] async session closed; reopening%s", f" ({reason})" if reason else "")
            await self.client.reconnect()
            _LOG.info("[OKX] closed CCXT client replaced; async session recovered")

    @staticmethod
    def _is_closed_session_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return (
            "instance was closed by the user" in text
            or "session is closed" in text
            or "client session is closed" in text
        )

    async def _frame(self, symbol, tf, minutes, limit=300):
        now_mono = time.monotonic()
        cache_key = (str(symbol), str(tf), int(limit))
        cached = self._ohlcv_cache.get(cache_key)
        ttl = float(self._ohlcv_cache_ttl.get(str(tf), 2.0))
        if cached is not None and now_mono - cached[0] < ttl:
            return cached[1].copy(deep=True)

        now_ms = int(time.time() * 1000)
        try:
            raw = await self.client.fetch_ohlcv(symbol, tf, limit=limit)
        except Exception as exc:
            if not self._is_closed_session_error(exc):
                raise
            await self._recover_okx_session(f"{symbol} {tf}")
            raw = await self.client.fetch_ohlcv(symbol, tf, limit=limit)

        df = _ohlcv_to_df(raw)
        if not df.empty:
            # Compare timezone-aware datetimes directly: pandas 3 can use
            # microsecond resolution, so integer division by 1e6 is unsafe.
            closes = df.index + pd.Timedelta(minutes=minutes)
            df = df[closes <= pd.Timestamp(now_ms, unit="ms", tz="UTC")]

        # Keep cache bounded and store only fully closed candles. Return copies
        # so downstream indicators cannot mutate the shared cached DataFrame.
        if len(self._ohlcv_cache) >= 256:
            expired = [
                key for key, value in self._ohlcv_cache.items()
                if now_mono - value[0] >= float(self._ohlcv_cache_ttl.get(str(key[1]), 2.0))
            ]
            for key in expired:
                self._ohlcv_cache.pop(key, None)
            while len(self._ohlcv_cache) >= 256:
                self._ohlcv_cache.pop(next(iter(self._ohlcv_cache)))
        self._ohlcv_cache[cache_key] = (now_mono, df.copy(deep=True))
        return df

    async def _reconcile_startup(self):
        # The inherited HMA reconciliation calls fetch_attached_stops(), which
        # returns (None, None) in PAPER and replaces the entire strategy record.
        # Reconcile against the persistent PAPER account instead. Never discard
        # a matching local record (version, opening risk, fees, funding, TP1).
        if self.cfg.paper and self.client.paper:
            paper = getattr(self.client, "_paper_positions", {})
            for symbol in self.cfg.symbols:
                st = self._sym_state(symbol)
                legs = [(side, paper.get(f"{symbol}||{side}")) for side in ("long", "short")]
                legs = [(side,p) for side,p in legs if p and float(p.get("amount") or 0)>0]
                if not legs:
                    st["pos"] = None
                    continue
                if len(legs) != 1:
                    raise RuntimeError(f"PAPER recovery for {symbol}: multiple legs; manual review required")
                side, account = legs[0]
                entry, amount = float(account["entry"]), float(account["amount"])
                local = st.get("pos") or {}
                same = local.get("side")==side and math.isclose(float(local.get("entry") or 0),entry,rel_tol=1e-8)
                if same and math.isclose(float(local.get("amount") or 0),amount,rel_tol=1e-8):
                    pos = local
                    _LOG.info("[%s] PAPER recovery preserved strategy=%s and original position metadata", symbol, record_version(pos))
                else:
                    # Unknown position: do not fabricate engine attribution or fees.
                    pos = {"side":side, "entry":entry, "amount":amount,
                           "opened_ms":int(time.time()*1000), "trigger":"RESTART_RECOVERY",
                           "engine":"UNKNOWN", "recovered":True, "best_price":entry,
                           "margin_usd":amount*entry/self.cfg.leverage,
                           "leverage":self.cfg.leverage, "notional_usd":amount*entry}
                if pos.get("invalid_fill"):
                    st["pos"]=pos
                    continue
                if pos.get("engine")=="XAU_V11_PAPER":
                    st["pos"]=pos
                    continue
                native_sl, native_tp = float(account.get("sl") or 0), float(account.get("tp") or 0)
                sign = 1 if side=="long" else -1
                # Recover the original persisted paper levels if an earlier
                # restart replaced them with a fresh ATR estimate, or state is missing.
                original_valid = native_sl>0 and native_tp>0 and sign*(native_tp-entry)>0 and native_sl!=entry
                local_stop = float(pos.get("initial_sl") or 0)
                local_valid = local_stop>0 and sign*(entry-local_stop)>0 and float(pos.get("sl") or 0)>0
                if original_valid and (not local_valid or pos.get("risk_source")=="LEGACY_ATR_1_5X_15M"):
                    locked = sign*(native_sl-entry)>0
                    risk = abs(native_tp-entry)/1.68 if locked else abs(entry-native_sl)
                    if risk>0:
                        pos.update(sl=native_sl, tp=native_tp, initial_sl=entry-sign*risk,
                                   risk=risk,tp1_price=entry+sign*self.TP1_R*risk,
                                   tp1_done=locked,lock_stage=int(locked),
                                   risk_source="PAPER_PERSISTED_TARGETS",recovery_quarantine=False)
                        _LOG.info("[%s] PAPER recovery restored persisted SL=%.8g TP1=%.8g TP2=%.8g",symbol,native_sl,pos["tp1_price"],native_tp)
                if local_valid or original_valid:
                    pos["recovery_quarantine"]=False
                st["pos"]=pos
            self._save_state()
        else:
            await super()._reconcile_startup()
        changed = False
        for symbol in self.cfg.symbols:
            pos = (self.state.get(symbol) or {}).get("pos") or {}
            side = str(pos.get("side") or "")
            entry = float(pos.get("entry") or 0.0)
            sl = float(pos.get("sl") or 0.0)
            if entry <= 0 or side not in ("long", "short"):
                continue
            if pos.get("invalid_fill") or pos.get("engine")=="XAU_V11_PAPER":
                continue
            # Recover incomplete legacy PAPER risk plans immediately at startup,
            # not only when a user happens to request /stats.
            if self.cfg.paper:
                await self._recover_legacy_atr_levels(symbol, pos)
                sl = float(pos.get("sl") or 0.0)
            profit_side = (side == "long" and sl > entry) or (side == "short" and 0 < sl < entry)
            if profit_side and not pos.get("tp1_done"):
                pos["tp1_done"] = True
                pos["tp1_recovered"] = True
                changed = True
        if changed:
            self._save_state()

    async def _close_market(self, symbol: str, st: dict, why: str):
        """Close a position and persist its PAPER result before clearing state."""
        pos = st.get("pos") or {}
        side = str(pos.get("side") or "").lower()
        if side not in ("long", "short"):
            return await super()._close_market(symbol, st, why)

        close_side = "sell" if side == "long" else "buy"
        amount = float(pos.get("amount") or 0.0)
        if amount <= 0:
            return await super()._close_market(symbol, st, why)

        await settle_funding(self, symbol, pos, force=True)
        order = await self.client.create_order(
            symbol, close_side, amount, pos_side=side, reduce_only=True
        )
        row = self._paper_trade_finalize(symbol, pos, order, str(why)) if self.cfg.paper else None
        if self.cfg.paper:
            await self._send_exit_alert(
                symbol, pos, str(why), float(getattr(order, "avg_price", 0.0) or getattr(order, "price", 0.0) or pos.get("entry") or 0.0), row
            )
        self._save_state()
        return await self._report_close(symbol, st, hint=why)

    async def _manage(self, symbol: str, st: dict):
        pos = st.get("pos") or {}
        if pos.get("invalid_fill") and self.cfg.paper:
            return await self._close_market(symbol,st,"INVALID_FILL_RISK")
        side = str(pos.get("side") or "").lower()
        entry = float(pos.get("entry") or 0.0)
        risk = float(pos.get("risk") or 0.0)
        tp2 = float(pos.get("tp") or 0.0)
        initial_sl = float(pos.get("initial_sl") or pos.get("initial_stop") or 0.0)
        active_sl_for_risk = float(pos.get("sl") or 0.0)
        if risk <= 0 and entry > 0 and initial_sl > 0:
            risk = abs(entry - initial_sl)
        if risk <= 0 and entry > 0 and not pos.get("tp1_done") and active_sl_for_risk > 0:
            if (side == "long" and active_sl_for_risk < entry) or (side == "short" and active_sl_for_risk > entry):
                risk = abs(entry - active_sl_for_risk)
        if risk <= 0 and entry > 0 and pos.get("tp1_done") and active_sl_for_risk > 0:
            lock_distance = active_sl_for_risk - entry if side == "long" else entry - active_sl_for_risk
            if lock_distance > 0:
                risk = lock_distance / self.TP1_LOCK_R
                pos["risk"] = risk

        if side not in ("long", "short") or entry <= 0:
            return await super()._manage(symbol, st)

        live_amount = await self.client.fetch_position_amount(symbol, side)
        if live_amount <= 0:
            if not pos.get("ema_exit_alerted"):
                await self._send_exit_alert(symbol, pos, "EXCHANGE_CLOSED", float(pos.get("best_price") or entry), None)
            return await self._report_close(symbol, st)

        ticker = await self.client.fetch_ticker(symbol)
        price = float((ticker or {}).get("last") or 0.0)
        if price <= 0:
            if pos.get("engine")=="TH_V22" or record_version(pos) in {"DUAL_SELECTIVE_PAPER","DUAL_FIRST_VALID_PAPER"}:return None
            return await super()._manage(symbol, st)

        # Sample excursion for new V2.2 positions only; no change to exit decisions.
        if record_version(pos) in {"V2.2","V3.0","V3.1B","TH_V22_PRIMARY","DUAL_SELECTIVE_PAPER","DUAL_FIRST_VALID_PAPER"} and risk > 0 and pos.get("mfe_r") is not None:
            move = (price-entry)/risk * (1 if side == "long" else -1)
            mfe, mae = max(pos["mfe_r"], move), max(pos["mae_r"], -move)
            if mfe != pos["mfe_r"] or mae != pos["mae_r"]:
                pos.update(mfe_r=mfe, mae_r=mae)
                self._save_state()
        await settle_funding(self, symbol, pos)
        active_sl = float(pos.get("sl") or 0.0)
        trigger_tag = str(pos.get("trigger") or "").upper()
        # Only a target explicitly tagged from a confirmed 15M swing may close a position.
        # Legacy/fallback numeric TP values are not trusted as Liquidity/Swing targets.
        is_th = pos.get("engine") == "TH_V22"
        fixed_dual = is_th or record_version(pos) in {"DUAL_SELECTIVE_PAPER","DUAL_FIRST_VALID_PAPER"}
        is_ma_cross = trigger_tag.startswith("MA_CROSS|") or is_th
        # MA_CROSS risk is defined by the original structural stop, not a
        # mutable/stale cached risk value or the post-TP1 active stop.
        # Rebuild TP2 from that same source so the validator and target use
        # exactly the same R denominator.
        if is_ma_cross and not bool(pos.get("tp1_done")):
            original_stop = float(pos.get("initial_sl") or pos.get("initial_stop") or 0.0)
            original_stop_valid = (
                original_stop > 0
                and ((side == "long" and original_stop < entry)
                     or (side == "short" and original_stop > entry))
            )
            if original_stop_valid:
                structural_risk = abs(entry - original_stop)
                expected_tp2 = entry + 1.68 * structural_risk if side == "long" else entry - 1.68 * structural_risk
                old_tp2, old_risk = tp2, risk
                if abs(tp2 - expected_tp2) > max(abs(expected_tp2), 1.0) * 1e-10 or abs(risk - structural_risk) > max(structural_risk, 1.0) * 1e-10:
                    pos["risk"] = structural_risk
                    pos["tp"] = expected_tp2
                    risk, tp2 = structural_risk, expected_tp2
                    self._save_state()
                    _LOG.warning(
                        "[%s] repaired MA_CROSS R geometry from original SL: old_risk=%.8g old_tp2=%.8g new_risk=%.8g new_tp2=%.8g",
                        symbol, old_risk, old_tp2, structural_risk, expected_tp2,
                    )
        tp2_rr_live = abs(tp2-entry)/risk if risk > 0 and tp2 > 0 else 0.0
        # Reject malformed MA_CROSS targets that are not the shared 1.68R runner.
        # This prevents a close tagged TP2 when the target is before TP1.
        tp2_geometry_ok = (not is_ma_cross) or tp2_rr_live >= 1.68 - 1e-6
        tp2_is_fixed_r = (
            bool(pos.get("tp"))
            and ("TP2_1_68R" in trigger_tag or "ENGINE_TP2" in trigger_tag)
            and tp2_geometry_ok
        )
        if is_ma_cross and not tp2_geometry_ok:
            _LOG.error(
                "[%s] BLOCK malformed MA_CROSS TP2: entry=%.8g tp2=%.8g risk=%.8g rr=%.4f; expected >=1.68R",
                symbol, entry, tp2, risk, tp2_rr_live,
            )
        sl_hit = (side == "long" and active_sl > 0 and price <= active_sl) or (side == "short" and active_sl > 0 and price >= active_sl)
        tp2_hit = tp2_is_fixed_r and risk > 0 and tp2 > 0 and (
            (side == "long" and price >= tp2) or (side == "short" and price <= tp2)
        )
        # Process TP1 before TP2/SL exits. A fast price move can cross both
        # targets between polling cycles; TP1 must still trim 70% before the
        # remaining runner is closed at TP2.
        if risk > 0 and not bool(pos.get("tp1_done")):
            tp1 = entry + self.TP1_R*risk if side == "long" else entry - self.TP1_R*risk
            hit = price >= tp1 if side == "long" else price <= tp1
            if hit:
                requested_trim = live_amount * self.TP1_TRIM_PCT
                trim_contracts, trim_base = await self.client.quantize_amount(symbol, requested_trim)
                rem_contracts, _ = await self.client.quantize_amount(symbol, max(live_amount-trim_base, 0.0))
                trimmed = 0.0
                tp1_net = 0.0

                if trim_contracts > 0 and rem_contracts > 0 and trim_base < live_amount:
                    close_side = "sell" if side == "long" else "buy"
                    await settle_funding(self, symbol, pos, force=True)
                    order = await self.client.create_order(symbol, close_side, trim_base, pos_side=side, reduce_only=True)
                    trimmed = float(order.amount or trim_base)
                    tp1_gross = float(order.realized_pnl or 0.0)
                    tp1_fee = float(order.fee_cost or 0.0)
                    tp1_net = tp1_gross - tp1_fee
                    await asyncio.sleep(0.15)
                    live_amount = await self.client.fetch_position_amount(symbol, side)
                    record_size_change(self, symbol, pos, live_amount)
                else:
                    # Position cannot be split into two valid OKX contract orders.
                    # Keep the full position, but still apply the TP1 profit-lock SL;
                    # TP2 will then close the remaining 100% if reached.
                    _LOG.warning(
                        "[%s] TP1 LOT_FALLBACK: requested 70%% trim %.8g base is not tradable "
                        "with a valid remainder (live=%.8g); retaining full size and applying "
                        "BE+%.2fR lock; TP2 will close 100%% of remainder",
                        symbol, requested_trim, live_amount, self.TP1_LOCK_R,
                    )

                if live_amount > 0:
                    lock_sl = entry + self.TP1_LOCK_R*risk if side == "long" else entry - self.TP1_LOCK_R*risk
                    synced = await self.client.move_sl_to_breakeven(symbol, side, lock_sl, live_amount, tp_price=(tp2 or None))
                    pos["initial_amount"] = float(pos.get("initial_amount") or (live_amount + trimmed))
                    pos["tp1_done"] = True
                    pos["tp1_price"] = tp1
                    pos["tp1_trimmed"] = trimmed
                    pos["tp1_net_pnl"] = float(pos.get("tp1_net_pnl") or 0.0) + tp1_net
                    pos["tp1_gross_pnl"] = float(pos.get("tp1_gross_pnl") or 0.0) + (tp1_gross if trimmed > 0 else 0.0)
                    pos["tp1_fees"] = float(pos.get("tp1_fees") or 0.0) + (tp1_fee if trimmed > 0 else 0.0)
                    pos["amount"] = live_amount
                    pos["sl"] = lock_sl
                    pos["lock_stage"] = 1
                    pos["native_sl_synced_stage"] = 1 if synced else 0
                    if fixed_dual and self.cfg.paper:
                        leg=self.client._paper_positions.get(f"{symbol}||{side}")
                        if leg is not None:
                            leg.update(sl=lock_sl,tp=tp2)
                            self._save_paper_account()
                    self._save_state()
                    trim_msg = (f"trimmed `{trimmed:.8g}`" if trimmed > 0 else
                                "70% trim skipped (minimum lot); full size retained; TP1 lock applied; TP2 closes 100%")
                    setup = _setup_label_from_trigger(str(pos.get("trigger") or ""))
                    await self.tg.send_text(
                        f"✅ *{symbol.split('/')[0]} TP1 reached* `{self.TP1_R:.2f}R`\n"
                        f"Setup Engine: `{setup}`\n"
                        f"Trigger: `{str(pos.get('trigger') or '—')}`\n"
                        f"{trim_msg} | remaining `{live_amount:.8g}`\n"
                        f"SL → `BE+{self.TP1_LOCK_R:.2f}R` = `{lock_sl:.6g}`\n"
                        f"TP2 `1.68R` = `{tp2:.6g}`"
                    )
                    _LOG.info("[%s] TP1 %.2fR hit px=%.8g trim=%.8g remain=%.8g tp1_net=%.6f lock=%.8g tp2=%.8g synced=%s", symbol, self.TP1_R, price, trimmed, live_amount, tp1_net, lock_sl, tp2, synced)

        # Re-evaluate exits after TP1 management, using the refreshed remaining
        # position size. This also handles a single tick that jumped past TP2.
        active_sl = float(pos.get("sl") or 0.0)
        sl_hit = (side == "long" and active_sl > 0 and price <= active_sl) or (side == "short" and active_sl > 0 and price >= active_sl)
        tp2_hit = tp2_is_fixed_r and risk > 0 and tp2 > 0 and (
            (side == "long" and price >= tp2) or (side == "short" and price <= tp2)
        )
        if sl_hit or tp2_hit:
            # Refresh after the partial close; never submit the original size twice.
            live_amount = await self.client.fetch_position_amount(symbol, side)
            if live_amount <= 0:
                return await self._report_close(symbol, st)
            close_side = "sell" if side == "long" else "buy"
            await settle_funding(self, symbol, pos, force=True)
            final_order = await self.client.create_order(symbol, close_side, live_amount, pos_side=side, reduce_only=True)
            exit_reason = "TP2" if tp2_hit else ("TP1_LOCK" if pos.get("tp1_done") else "SL")
            row = self._paper_trade_finalize(symbol, pos, final_order, exit_reason) if self.cfg.paper else None
            if self.cfg.paper:
                await self._send_exit_alert(symbol, pos, exit_reason, price, row)
            self._save_state()
            return await self._report_close(symbol, st, hint=exit_reason)

        self._view[symbol] = (
            f"OPEN {side.upper()} | engine={_setup_label_from_trigger(str(pos.get('trigger') or ''))} | "
            f"trigger={str(pos.get('trigger') or '—')} | px={price:.8g} | "
            f"SL={float(pos.get('sl') or 0):.8g} | TP1={'DONE' if pos.get('tp1_done') else f'{self.TP1_R:.1f}R'} | "
            f"TP2={tp2:.8g} (1.68R)"
        )
        if fixed_dual:
            return None
        return await super()._manage(symbol, st)

    async def _recover_legacy_atr_levels(self, symbol: str, pos: dict) -> bool:
        """Assign a deterministic BeSight structural ATR stop/R plan to a legacy PAPER position."""
        if not self.cfg.paper or pos.get("engine")=="XAU_V11_PAPER":
            return False
        entry = float(pos.get("entry") or 0.0)
        side_txt = str(pos.get("side") or "").lower()
        if entry <= 0 or side_txt not in ("long", "short"):
            return False
        # A recovered stop is only an estimate: the original entry-time ATR is
        # unavailable for legacy positions. Never rewrite a position after TP1,
        # because its active SL may already be protecting locked-in profit.
        if pos.get("tp1_done"):
            return False
        existing_risk = float(pos.get("risk") or 0.0)
        existing_initial_sl = float(pos.get("initial_sl") or pos.get("initial_stop") or 0.0)
        existing_active_sl = float(pos.get("sl") or 0.0)

        # Preserve valid active stops during timeframe migration; never replace
        # a BE+R profit lock or an existing initial stop with a fresh ATR estimate.
        active_stop_valid = existing_active_sl > 0 and (
            (side_txt == "long" and existing_active_sl < entry)
            or (side_txt == "short" and existing_active_sl > entry)
            or (side_txt == "long" and existing_active_sl > entry)
            or (side_txt == "short" and 0 < existing_active_sl < entry)
        )
        if active_stop_valid:
            profit_locked = (
                (side_txt == "long" and existing_active_sl > entry)
                or (side_txt == "short" and 0 < existing_active_sl < entry)
            )
            if profit_locked:
                risk = abs(existing_active_sl - entry) / max(self.TP1_LOCK_R, 1e-9)
                pos["tp1_done"] = True
                pos["initial_sl"] = entry - risk if side_txt == "long" else entry + risk
                pos["risk"] = risk
                pos["tp1_price"] = entry + self.TP1_R * risk if side_txt == "long" else entry - self.TP1_R * risk
                expected_tp2 = entry + 1.68 * risk if side_txt == "long" else entry - 1.68 * risk
                current_tp = float(pos.get("tp") or 0.0)
                if not ((side_txt == "long" and current_tp > entry) or (side_txt == "short" and 0 < current_tp < entry)):
                    pos["tp"] = expected_tp2
            else:
                risk = abs(entry - existing_active_sl)
                pos["risk"] = float(pos.get("risk") or risk)
                pos["initial_sl"] = float(pos.get("initial_sl") or existing_active_sl)
                if not float(pos.get("tp") or 0.0):
                    pos["tp"] = entry + 1.68 * risk if side_txt == "long" else entry - 1.68 * risk
                if not float(pos.get("tp1_price") or 0.0):
                    pos["tp1_price"] = entry + self.TP1_R * risk if side_txt == "long" else entry - self.TP1_R * risk
            self._save_state()
            _LOG.info("[%s] preserved existing valid stop/targets; no fresh ATR overwrite", symbol)
            return True

        geometry_ok = (
            existing_risk > 0 and existing_initial_sl > 0
            and ((side_txt == "long" and existing_initial_sl < entry)
                 or (side_txt == "short" and existing_initial_sl > entry))
        )
        # Keep a sound existing plan; rebuild only missing or malformed legacy risk.
        if geometry_ok and existing_active_sl > 0:
            return False
        try:
            df15, _df15_alias, _df1h, _df1h_alias = await self._entry_frames(symbol)
            prepared = self.strat._prep15(df15)
            atr = float(prepared["atr"].iloc[-1])
            if not (atr > 0):
                return False
            min_risk = entry * float(self.strat.SL_MIN_PCT)
            max_risk = entry * float(self.strat.SL_MAX_PCT)
            risk = min(max(1.5 * atr, min_risk), max_risk)
            stop = entry - risk if side_txt == "long" else entry + risk
            tp1 = entry + self.TP1_R * risk if side_txt == "long" else entry - self.TP1_R * risk
            tp2 = entry + 1.68 * risk if side_txt == "long" else entry - 1.68 * risk
            pos["risk"] = float(risk)
            pos["initial_sl"] = float(stop)
            pos["sl"] = float(stop)
            pos["tp"] = float(tp2)
            pos["tp1_price"] = float(tp1)
            pos["risk_source"] = "LEGACY_ATR_1_5X_15M"
            pos["risk_atr"] = float(atr)
            pos["trigger"] = str(pos.get("trigger") or "LEGACY").split("|TP2_1_68R")[0] + "|TP2_1_68R"
            self._save_state()
            _LOG.warning(
                "[%s] legacy PAPER risk recovered from current 15M ATR (not original entry ATR): entry=%.8g SL=%.8g risk=%.8g TP1=%.8g TP2=%.8g",
                symbol, entry, stop, risk, tp1, tp2,
            )
            return True
        except Exception as exc:
            _LOG.exception("[%s] legacy ATR risk recovery failed: %s", symbol, exc)
            return False

    async def _build_stats_report(self, *, detail: bool = False) -> str:
        """Compact read-only summary; detail=True keeps the full legacy analytics."""
        if not self.cfg.paper:
            inherited = await super()._build_stats_report()
            lines = inherited.splitlines()
            if lines and lines[0].startswith("📊"):
                lines = lines[1:]
            return "📊 EMA Hybrid Advanced Stats — LIVE (Exchange data)\n" + "\n".join(lines)

        account = await account_snapshot(self)
        balance = account["wallet"]
        now = datetime.now(timezone.utc)
        month_start = int(datetime(now.year, now.month, 1, tzinfo=timezone.utc).timestamp() * 1000)
        configured_since = int(self.cfg.stats_since_ms() or 0)
        reset_since = int(getattr(self, "_ema_stats_reset_ms", 0) or 0)
        since_ms = max(configured_since, reset_since)
        rows = sorted([r for r in self.ema_journal if int(r.get("close_ms") or 0) >= since_ms],
                      key=lambda r: int(r.get("close_ms") or 0))
        # Calendar MTD is independent of the /restats baseline; reset only affects SINCE RESET.
        month_rows = [r for r in self.ema_journal if int(r.get("close_ms") or 0) >= month_start]

        def val(row, key, default=0.0):
            try:
                x = row.get(key, default)
                return default if x is None else float(x)
            except (TypeError, ValueError):
                return default

        def metrics(block):
            pnls = [val(r, "net_pnl", val(r, "pnl")) for r in block]
            wins = [x for x in pnls if x > 1e-10]
            losses = [x for x in pnls if x < -1e-10]
            net_win, net_loss = sum(wins), abs(sum(losses))
            gross_values = [val(r, "gross_pnl", val(r, "net_pnl", val(r, "pnl"))) for r in block]
            gross_realized = sum(gross_values)
            gross_winners = sum(x for x in gross_values if x > 0)
            net = sum(pnls)
            pf = net_win / net_loss if net_loss > 1e-12 else (float("inf") if net_win > 0 else 0.0)
            rs = [val(r, "realized_r", float("nan")) for r in block]
            rs = [x for x in rs if x == x]
            fees = sum(val(r, "total_fees") for r in block)
            funding = sum(val(r, "funding_fee") for r in block)
            peak = equity = max_dd = 0.0
            for pnl in pnls:
                equity += pnl
                peak = max(peak, equity)
                max_dd = max(max_dd, peak - equity)
            streak = best_streak = worst_streak = 0
            for pnl in pnls:
                if pnl > 1e-10:
                    streak = streak + 1 if streak > 0 else 1
                    best_streak = max(best_streak, streak)
                elif pnl < -1e-10:
                    streak = streak - 1 if streak < 0 else -1
                    worst_streak = min(worst_streak, streak)
                else:
                    streak = 0
            return {
                "n": len(block), "w": len(wins), "l": len(losses),
                "wr": len(wins) / len(block) * 100 if block else 0.0,
                "net_win": net_win, "net_loss": net_loss, "gross_realized": gross_realized, "gross_winners": gross_winners, "net": net,
                "pf": pf, "avg": net / len(block) if block else 0.0,
                "avg_win": sum(wins) / len(wins) if wins else 0.0,
                "avg_loss": sum(losses) / len(losses) if losses else 0.0,
                "avg_r": sum(rs) / len(rs) if rs else 0.0, "r_count": len(rs),
                "fees": fees, "funding": funding, "max_dd": max_dd,
                "avg_duration": sum(val(r, "duration_min") for r in block) / len(block) if block else 0.0,
                "tp1": sum(1 for r in block if bool(r.get("tp1_done"))),
                "tp1_trim": sum(1 for r in block if val(r, "tp1_trimmed") > 0),
                "best_streak": best_streak, "worst_streak": abs(worst_streak),
            }

        def pf_text(value):
            return "∞" if value == float("inf") else f"{value:.2f}"

        def summary_line(label, m):
            return (f"{label}: {m['n']} trades | {m['w']}W/{m['l']}L | WR {m['wr']:.1f}% | "
                    f"PF {pf_text(m['pf'])} | Net ${m['net']:+.2f} | AvgR {m['avg_r']:+.2f}R")

        def grouped(key, block):
            result = {}
            for row in block:
                name = str(row.get(key) or "UNKNOWN").upper()
                result.setdefault(name, []).append(row)
            return result

        def group_lines(key, block, limit=12):
            items = sorted(grouped(key, block).items(), key=lambda item: metrics(item[1])["net"], reverse=True)
            if not items:
                return ["(no completed trades)"]
            output = []
            for name, subset in items[:limit]:
                m = metrics(subset)
                output.append(f"{name:14s} {m['n']:3d} trades | WR {m['wr']:5.1f}% | "
                              f"PF {pf_text(m['pf']):>5s} | Net ${m['net']:+.2f} | AvgR {m['avg_r']:+.2f}")
            return output

        all_m, month_m = metrics(rows), metrics(month_rows)
        version_rows = [dict(r, strategy_version=record_version(r)) for r in rows]
        since_label = datetime.fromtimestamp(since_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if since_ms else "ALL"
        open_positions, pending_orders = [], []
        for symbol in self.cfg.symbols:
            state = self.state.get(symbol) or {}
            pos, pending = state.get("pos") or {}, state.get("pending") or {}
            if pos:
                side = str(pos.get("side") or "?").lower()
                is_long = side in ("long", "buy")
                direction_icon = "🟢" if is_long else "🔴" if side in ("short", "sell") else "⚪"
                side_label = "LONG" if is_long else "SHORT" if side in ("short", "sell") else side.upper()
                engine = self._engine_from_record(pos)
                trigger = str(pos.get("trigger") or "—")
                if engine in ("UNKNOWN", "LEGACY") and trigger != "—":
                    if "MA_CROSS" in trigger.upper():
                        engine = "MA_CROSS"
                    elif "SMC_ICT" in trigger.upper():
                        engine = "SMC_ICT"
                entry = val(pos, "entry")
                active_sl = val(pos, "sl")
                initial_sl = val(pos, "initial_sl", val(pos, "initial_stop", active_sl))
                tp1 = val(pos, "tp1_price")
                tp2 = val(pos, "tp")
                amount = val(pos, "amount")
                # Read-only quote for the stats display; never feeds execution or risk logic.
                mark = 0.0
                unrealized = None
                try:
                    exchange = getattr(self.client, "_exchange", None)
                    if exchange is not None:
                        ticker = await asyncio.wait_for(self.client.fetch_ticker(symbol), timeout=4)
                        mark = mark_from_ticker(ticker) or 0.0
                        if mark > 0 and entry > 0:
                            unrealized = (mark - entry) * amount if is_long else (entry - mark) * amount
                except Exception as exc:
                    _LOG.warning("[EMA STATS] mark-price lookup failed for %s: %s", symbol, str(exc)[:160])
                initial_amount = val(pos, "initial_amount", amount)
                margin = val(pos, "margin_usd")
                leverage = val(pos, "leverage", self.cfg.leverage)
                notional = val(pos, "notional_usd", initial_amount * entry)
                risk = val(pos, "risk", abs(entry - initial_sl))
                opened_ms = int(val(pos, "opened_ms"))
                duration = max(0, int((time.time() * 1000 - opened_ms) / 60000)) if opened_ms else 0
                tp1_done = bool(pos.get("tp1_done"))
                tp1_status = "DONE — SL LOCKED" if tp1_done else "WAITING"
                if not detail:
                    held = f"{duration // 60}h {duration % 60}m" if opened_ms else "N/A"
                    open_positions.extend([
                        f"{direction_icon} {symbol.split('/')[0]} {side_label} | {engine} · {record_version(pos)}",
                        f"Entry: {entry:.8g} | Now: {mark:.8g}" if mark > 0 else f"Entry: {entry:.8g} | Now: N/A",
                        f"PnL: ${unrealized:+.2f} (gross est.) | Held: {held}" if unrealized is not None else f"PnL: N/A | Held: {held}",
                        f"SL: {active_sl:.8g}{' (LOCK)' if tp1_done else ''}",
                        (f"TP: {tp2:.8g} (1.35R single)" if pos.get("single_tp") else f"TP1: {tp1:.8g} {'✅' if tp1_done else 'WAIT'} | TP2: {tp2:.8g}"),
                        f"Size: {amount:.8g}",
                        "",
                    ])
                else:
                    open_positions.extend([
                        f"{direction_icon} {symbol.split('/')[0]} {side_label} | Engine: {engine} | {record_version(pos)}",
                        f"   Entry: {entry:.8g} | Mark: {mark:.8g}" if mark > 0 else f"   Entry: {entry:.8g} | Mark: N/A",
                        f"   Unrealized PnL: {unrealized:+.4f} USDT (gross, estimate)" if unrealized is not None else "   Unrealized PnL: N/A (quote unavailable)",
                        f"   Active SL: {active_sl:.8g} | Initial SL: {initial_sl:.8g}",
                        (f"   TP: {tp2:.8g} (1.35R single)" if pos.get("single_tp") else f"   TP1: {tp1:.8g} ({'DONE' if tp1_done else 'WAIT'}) | TP2: {tp2:.8g}"),
                        f"   Qty remaining: {amount:.8g} | Initial qty: {initial_amount:.8g} | Notional: ${notional:.2f}",
                        f"   Trigger: {trigger} | Arbitration: {str(pos.get('arbitration') or '—')}",
                        ("   Single TP — no partial close" if pos.get("single_tp") else f"   TP1 management: {tp1_status} | Trimmed qty: {val(pos, 'tp1_trimmed'):.8g}"),
                    ])
            if pending:
                pending_orders.append(f"{symbol.split('/')[0]} {str(pending.get('side') or '?').upper()} "
                    f"SMC_ICT LIMIT @ {val(pending, 'entry'):.8g}")

        sep = "━━━━━━━━━━━━━━━━━━━━"
        current_trims = [val(r, "tp1_actual_pct") for r in rows if r.get("accounting_version")==VERSION and r.get("tp1_done") and r.get("tp1_actual_pct") is not None]
        current_roi = [val(r, "margin_roi_pct") for r in rows if r.get("accounting_version")==VERSION and r.get("margin_roi_pct") is not None]
        def mean_pct(values):
            return f"{sum(values)/len(values):+.2f}%" if values else "N/A"
        def money(v):
            return "N/A" if v is None else f"${v:+.2f}"
        if not detail:
            return self._compact_paper_stats(account, rows, version_rows, all_m, month_m,
                                             metrics, grouped, since_label, now, open_positions,
                                             pending_orders, val)

        out = [
            f"📊 {display_name(self)} — STATS V5 (DETAIL)",
            f"Active Strategy: {getattr(self,'active_policy',self.strat.strategy_version)}",
            f"Accounting {VERSION} | {self.cfg.exchange_id.upper()} | Taker {self.cfg.fee_rate*100:.3f}%",
            f"Wallet {money(balance)} | Equity {money(account['equity'])}",
            f"Used margin {money(account['used'])} | Reserved {money(account['reserved'])}",
            f"Available est. {money(account['available'])} | uPnL {money(account['unrealized'])}",
            "Cross margin estimate; liquidation/maintenance margin not modeled.",
            f"💰 Balance: ${balance:.2f} | Mode: PAPER",
            f"🧾 Journal schema: v3 (legacy retained) | Closed trades: {len(rows)}",
            f"📅 Stats since: {since_label}",
            "", "OPEN POSITIONS", *(open_positions or ["None"]),
            "PENDING ORDERS", *(pending_orders or ["None"]),
            "", sep, f"MONTH TO DATE — {now.strftime('%b %Y')}",
            summary_line("MTD", month_m),
            f"Gross ${month_m['gross_realized']:+.2f} | Fees ${month_m['fees']:.4f} | "
            f"Realized PnL DD ${month_m['max_dd']:.2f} | Avg hold {month_m['avg_duration']:.0f}m",
            f"TP1 hit {month_m['tp1']}/{month_m['n']} | actual trims {month_m['tp1_trim']} | "
            f"Best/Worst streak {month_m['best_streak']}/{month_m['worst_streak']}",
            "" , sep, "SINCE RESET", summary_line("ALL", all_m),
            f"Net winners ${all_m['net_win']:.2f} | Net losers ${all_m['net_loss']:.2f} | Fees ${all_m['fees']:.4f} | Expectancy ${all_m['avg']:+.3f}/trade",
            f"Avg win ${all_m['avg_win']:+.3f} | Avg loss ${all_m['avg_loss']:+.3f} | Realized PnL DD ${all_m['max_dd']:.2f} | Avg hold {all_m['avg_duration']:.0f}m",
            "", sep, "BY STRATEGY VERSION", *group_lines("strategy_version", version_rows),
            f"V2.1 mean actual TP1 trim: {mean_pct(current_trims)} | mean trade margin ROI: {mean_pct(current_roi)}",
            "", sep, "BY ACCOUNTING VERSION", *group_lines("accounting_version", rows),
            "", sep, "BY EXCHANGE", *group_lines("exchange_id", rows),
            f"Funding cost (signed): ${all_m['funding']:+.4f} | Fee drag: {all_m['fees']/all_m['gross_winners']*100:.1f}% of gross winners" if all_m["gross_winners"]>0 else f"Funding cost (signed): ${all_m['funding']:+.4f} | Fee drag: N/A",
            "", sep, "BY ENGINE", *group_lines("engine", rows),
            "", sep, "BY SYMBOL", *group_lines("symbol", rows),
        ]
        # Last five completed trades, newest first. These are real journal rows, not placeholders.
        recent_rows = sorted(rows, key=lambda r: int(r.get("close_ms") or 0), reverse=True)[:5]
        recent_lines = []
        for trade in recent_rows:
            closed = int(val(trade, "close_ms"))
            closed_at = datetime.fromtimestamp(closed / 1000, tz=timezone.utc).strftime("%m-%d %H:%M") if closed else "time N/A"
            symbol_name = str(trade.get("symbol") or "?").split("/")[0]
            side_name = str(trade.get("side") or "?").upper()
            engine_name = str(trade.get("engine") or "UNKNOWN").upper()
            exit_name = str(trade.get("exit_type") or "UNKNOWN").upper()
            pnl_value = val(trade, "net_pnl", val(trade, "pnl"))
            r_value = val(trade, "realized_r", float("nan"))
            r_text = f"{r_value:+.2f}R" if r_value == r_value else "R N/A"
            recent_lines.append(
                f"{closed_at}Z {symbol_name} {side_name} | {engine_name} | {exit_name} | "
                f"Net ${pnl_value:+.2f} | {r_text}"
            )
        if not recent_lines:
            recent_lines = ["(no completed trades in since-reset window)"]
        unknown_engine = sum(1 for trade in rows if str(trade.get("engine") or "UNKNOWN").upper() in {"UNKNOWN", "LEGACY"})
        legacy_fee_estimates = sum(1 for trade in rows if str(trade.get("open_fee_source") or "") == "CONFIG_ESTIMATE_LEGACY")

        out.extend(["", sep, "LAST 5 CLOSED TRADES (SINCE RESET)", *recent_lines,
                    "", sep, "DATA QUALITY",
                    f"Engine attribution UNKNOWN/LEGACY: {unknown_engine}/{len(rows)} trades | Legacy entry-fee estimates: {legacy_fee_estimates}",
                    f"Funding modeled (estimated): {sum(str(r.get('funding_source','')).startswith('ESTIMATED') for r in rows)}/{len(rows)}; incomplete: {sum('INCOMPLETE' in str(r.get('funding_source','')) for r in rows)}. Legacy not modeled.",
                    f"Calendar MTD includes all journal trades closed this month; SINCE RESET starts {since_label}."])
        out.extend(["", sep, "BY DIRECTION", *group_lines("side", rows),
                    "", sep, "BY EXIT REASON", *group_lines("exit_type", rows),
                    "", sep, "BY ARBITRATION", *group_lines("arbitration", rows),
                    "", sep, "BY SETUP", *group_lines("setup", rows),
                    "", "Net PnL = gross realized PnL minus trading fees and modeled signed funding; legacy estimates may apply."])
        v22_rows = [r for r in version_rows if r["strategy_version"] == "V2.2"]
        if v22_rows:
            diag = []
            for r in v22_rows:
                d = r.get("entry_diagnostics") or {}
                score, adx, chop = r.get("entry_score"), d.get("adx"), d.get("chop")
                diag.append(dict(r, score_band=("80–89" if score < 90 else "90–100") if score is not None else "UNKNOWN",
                                 adx_band=("20–25" if adx <= 25 else ">25") if adx is not None else "UNKNOWN",
                                 chop_band=("<45" if chop < 45 else "45–58") if chop is not None else "UNKNOWN"))
            excursions = [r for r in diag if r.get("mfe_r") is not None and r.get("mae_r") is not None]
            out.extend(["", sep, "V2.2 DIAGNOSTICS",
                        "BY ENTRY TRIGGER", *group_lines("entry_trigger", diag),
                        "BY SMC / ARBITRATION", *group_lines("arbitration", diag),
                        "BY SCORE", *group_lines("score_band", diag),
                        "BY ADX", *group_lines("adx_band", diag),
                        "BY CHOP", *group_lines("chop_band", diag),
                        f"Sampled average MFE / MAE: {sum(r['mfe_r'] for r in excursions)/len(excursions):.2f}R / {sum(r['mae_r'] for r in excursions)/len(excursions):.2f}R ({len(excursions)} trades)" if excursions else "MFE/MAE: N/A",
                        "Excursions sampled from runtime quotes, not tick-complete."])
        for v3 in ("V3.0","V3.1B"):
            v3_rows = [dict(r, regime=(r.get("entry_diagnostics") or {}).get("regime","UNKNOWN")) for r in version_rows if r["strategy_version"]==v3]
            if v3_rows:
                out.extend(["", sep, f"{v3} DIAGNOSTICS", "BY ENTRY TRIGGER", *group_lines("entry_trigger",v3_rows), "BY MARKET REGIME", *group_lines("regime",v3_rows)])
        return "\n".join(out)

    def _compact_paper_stats(self, account, rows, version_rows, all_m, month_m,
                             metrics, grouped, since_label, now, open_positions, pending_orders, val):
        """Presentation only: no recalculation of journal/accounting or order state."""
        sep = "――――――――――――――――"
        def money(value, signed=False):
            if value is None:
                return "N/A"
            return f"${value:+,.2f}" if signed else f"${value:,.2f}"

        def ratio(m):
            if not m["n"] or not (m["w"] or m["l"]):
                return "N/A"
            return "∞" if m["pf"] == float("inf") else f"{m['pf']:.2f}"

        def row(label, m):
            if not m["n"]:
                return f"{label}: 0 closes | WR N/A | Net $0.00"
            return (f"{label}: {m['n']} closes | {m['wr']:.0f}% WR | "
                    f"{money(m['net'], True)} | PF {ratio(m)}")

        def groups(key, records, symbol=False):
            # Omit obsolete engine rows with no actual trades, but retain evidence.
            items = sorted(grouped(key, records).items(), key=lambda pair: metrics(pair[1])["net"], reverse=True)
            return [row(name.split("/")[0] if symbol else name, metrics(subset)) for name, subset in items] or ["None"]

        active = str(getattr(self,"active_policy",self.strat.strategy_version))
        active_m = metrics([r for r in version_rows if str(r.get("strategy_version")) == active])
        xau_active=None
        if getattr(self,"xau_paper_enabled",False):
            from xau_paper_engine import m15_profile, M15_VERSION, ENGINE
            xau_active=M15_VERSION if m15_profile() else ENGINE
        xau_m=metrics([r for r in version_rows if str(r.get("strategy_version"))==xau_active]) if xau_active else None
        other_m=metrics([r for r in version_rows if str(r.get("strategy_version")) not in {active,xau_active}])
        open_count = sum(bool((self.state.get(symbol) or {}).get("pos")) for symbol in self.cfg.symbols)
        be = all_m["n"] - all_m["w"] - all_m["l"]
        exits = grouped("exit_type", rows)
        r_text = f"{all_m['avg_r']:+.2f}R" if all_m["r_count"] else "N/A"
        out = [
            f"📊 {display_name(self)} — STATS PAPER",
            f"Exchange: {self.cfg.exchange_id.upper()} | Stats since: {since_label}",
            "",
            f"📌 OPEN POSITIONS ({open_count})",
            sep,
            *(open_positions or ["None"]),
        ]
        if pending_orders:
            out.extend(["", f"⏳ PENDING ORDERS ({len(pending_orders)})", sep, *pending_orders])
        out.extend([
            "", "💰 ACCOUNT BALANCE — PAPER", sep,
            *([f"Starting Balance: {money(self._paper_start_balance)}"] if getattr(self, "_paper_start_balance", None) is not None else []),
            f"Wallet: {money(account['wallet'])}",
            f"Current Equity: {money(account['equity'])}",
            f"Available Balance: {money(account['available'])}",
            f"Used Margin: {money(account['used'])}",
            f"Realized PnL (since reset): {money(all_m['net'], True)}",
            f"Unrealized PnL (gross est.): {money(account['unrealized'], True)}",
        ])
        if account["reserved"]:
            out.append(f"Reserved Margin: {money(account['reserved'])}")
        out.extend([
            "", "📈 OVERALL — SINCE RESET", sep,
            f"Trades: {all_m['n']} ({all_m['w']}W / {all_m['l']}L / {be}BE)",
            f"Win rate: {all_m['wr']:.1f}%" if all_m["n"] else "Win rate: N/A",
            f"TP1: {all_m['tp1']} | TP2: {len(exits.get('TP2', []))} | Single TP: {len(exits.get('TP_SINGLE', []))} | SL: {len(exits.get('SL', []))} | Locked: {len(exits.get('TP1_LOCK', []))}",
            f"Gross PnL: {money(all_m['gross_realized'], True)} | Net: {money(all_m['net'], True)}",
            f"Fees: ${all_m['fees']:.4f} | Funding cost: ${all_m['funding']:+.4f}",
            f"Profit Factor: {ratio(all_m)} | Avg R: {r_text}",
            f"Max realized DD: {money(all_m['max_dd'])} | Avg hold: {all_m['avg_duration']:.0f}m",
            row(f"MTD {now.strftime('%b')}", month_m),
            "", "🧬 BY STRATEGY VERSION", sep,
            row(active + " (active)", active_m),
        ])
        if xau_m is not None:
            out.append(row("XAU V1.1 (active)", xau_m))
        if other_m["n"]:
            out.append(row("Earlier / other versions", other_m))
        out.extend(["", "🌐 BY SYMBOL", sep, *groups("symbol", rows, symbol=True),
                    "", "🧩 BY ENGINE", sep, *groups("engine", rows),
                    "", "📝 LAST 5 CLOSES", sep])
        for trade in reversed(rows[-5:]):
            name = str(trade.get("symbol") or "?").split("/")[0]
            side = str(trade.get("side") or "?").upper()
            net = val(trade, "net_pnl", val(trade, "pnl"))
            reason = str(trade.get("exit_type") or "UNKNOWN").upper()
            out.append(f"{'✅' if net > 1e-10 else '❌' if net < -1e-10 else '➖'} {name} {side} {money(net, True)} — {reason}")
        if not rows:
            out.append("None")
        incomplete = sum("INCOMPLETE" in str(r.get("funding_source", "")) for r in rows)
        legacy = sum(r.get("accounting_version") != VERSION for r in rows)
        out.extend(["", "PAPER estimates; cross margin, no modeled liquidation."])
        if legacy or incomplete:
            out.append(f"Data quality: legacy {legacy} | funding incomplete {incomplete}.")
        if account.get("missing"):
            out.append("Mark unavailable: " + ", ".join(str(s).split("/")[0] for s in account["missing"]))
        out.extend([f"🕒 Updated: {now.strftime('%Y-%m-%d %H:%M UTC')}", "Details: /statsdetail"])
        return "\n".join(out)

    def _set_view_v3(self, symbol: str, _df15_alias, df15, df1h, _df1h_alias):
        try:
            if self.open_position_count() >= self.cfg.max_positions:
                self._view[symbol] = f"EMA HYBRID POSITION LIMIT | MAX {self.cfg.max_positions}"
                return
            # Active engines execute on 15M with 1H context.
            px = float(df15["close"].iloc[-1]) if len(df15) else 0.0
            status = self.strat.entry_status(df1h, df1h, df15, df15)
            mode = "PAPER" if self.cfg.paper else "LIVE"
            status = status.replace("Schedule=24/5 LIVE", f"Schedule={mode} | Crypto 24/7, commodities 24/5")
            self._view[symbol] = f"15M px={px:.6g} | 1H Context | {status}"
        except Exception as exc:
            self._view[symbol] = f"EMA Hybrid view error: {str(exc)[:140]}"

    async def start(self):
        problems = self.cfg.validate_live()
        if problems:
            raise RuntimeError("Cannot start: " + "; ".join(problems))
        _LOG.info("[EMA MARKET DATA] configured exchange=%s", self.cfg.exchange_id)
        if self.cfg.paper and (self.cfg.exchange_id == "bitget" or all((
            self.cfg.bitget_api_key, self.cfg.bitget_secret, self.cfg.bitget_passphrase,
        ))):
            from bitget_preflight import run_probe
            probe = await run_probe()
            log = _LOG.info if probe.status == "ok" else _LOG.warning
            log(probe.log_line())
        if not self.cfg.paper and not await self.client.ensure_hedge_mode():
            raise RuntimeError("Could not confirm OKX hedge mode.")

        balance = await self.client.fetch_balance_usdt()
        _LOG.info(
            "=== %s | %s [%s] symbols=%s margin=$%.2f leverage=x%d max_pos=%d balance=%.2f ===",
            display_name(self),getattr(self,"active_policy",self.strat.strategy_version),
            "PAPER" if self.cfg.paper else "LIVE", self.cfg.symbols,
            self.cfg.margin_per_position_usd, self.cfg.leverage, self.cfg.max_positions, balance,
        )
        await self._reconcile_startup()
        self._running = True

        if self.tg.enabled:
            asyncio.create_task(self._command_loop())
            mode = "PAPER" if self.cfg.paper else "LIVE"
            if getattr(self,"active_policy",None) in {"DUAL_SELECTIVE_PAPER","DUAL_FIRST_VALID_PAPER"}:
                selective=self.active_policy=="DUAL_SELECTIVE_PAPER"
                await self.tg.send_text(
                    f"{display_name(self)} — {mode}\n"
                    f"Balance {balance:.2f} USDT | Margin {self.cfg.margin_per_position_usd:.2f} x{self.cfg.leverage} | Max {self.cfg.max_positions}\n"
                    + ("TH V2.2 Score≥85 priority; EMA V3.1B Score≥80 + strong TH support; opposing veto\n"
                       if selective else "Independent entries: TH V2.2 Score≥85 priority; EMA V3.1B Score≥80; no mutual veto\n")
                    + "BTC/SOL M15/H1; CL TH M30/H2, EMA M15/H1\n"
                    + (f"XAU V1.1 {self._xau_profile_label()} | TP 1.35R single | risk 0.25% cap | separate MT5 signal-only\n" if getattr(self,"xau_paper_enabled",False) else "XAU entry disabled\n")
                    + "Cost cap 0.20R | one position per symbol\n"
                    "SL: TH 1.8 ATR / EMA structural | TP1 1.22R 70% -> BE+0.15R | TP2 1.68R\n"
                    "Engines share PAPER account. /logic strategy details | /statsshadow historical runoff only."
                )
            elif getattr(self,"active_policy",None)=="TH_V22_PRIMARY":
                await self.tg.send_text(
                    f"EMA Hybrid TH V2.2 PRIMARY — {mode} | V3.1B VETO\n"
                    f"Balance {balance:.2f} USDT | Margin {self.cfg.margin_per_position_usd:.2f} x{self.cfg.leverage} | Max {self.cfg.max_positions}\n"
                    "BTC/SOL M15/H1 | CL M30/H2 | XAU monitored but entry disabled\n"
                    "Score85 | ATR 1.8 | TP1 1.22R 70% -> BE+0.15R | TP2 1.68R\n"
                    "Secondary dual engine separate hypothetical ledger: /statsshadow"
                )
            elif self.strat.strategy_version in {"V3.0","V3.1B"}:
                await self.tg.send_text(
                    f"EMA Hybrid {self.strat.strategy_version} — {mode} | MA_CROSS MARKET ONLY\n"
                    f"Symbols: {', '.join(self.cfg.symbols)} | Balance: {balance:.2f} USDT\n"
                    f"Margin {self.cfg.margin_per_position_usd:.2f} | x{self.cfg.leverage} | Max {self.cfg.max_positions}\n" +
                    ("1H WMA10/20 | 15M EMA8/13 Cross, Pullback, Breakout\n" if self.strat.strategy_version=="V3.1B" else "1H EMA21/55 market regime | 15M EMA8/13 Cross, Pullback, Breakout\n") +
                    ("ROC9 + RVOL20 | Swing/VP/OB soft points | Min score PB55/Cross60/BO65\n" if self.strat.strategy_version=="V3.1B" else "ROC9 + RVOL20 | 96-bar approximate VP, OB, structure | Score >=65\n") +
                    "PAPER risk/spread/net RR gates; SMC is location only.\n"
                    "TP1 1.22R trim 70% → BE+0.15R | TP2 1.68R | 15M/1H closed candles")
            else:
                await self.tg.send_text(
                f"📈 *EMA Hybrid Adaptive 2-Engine — {mode}*\n"
                f"Symbols: `{', '.join(self.cfg.symbols)}`\n"
                f"Balance: `{balance:.2f}` USDT | Margin `${self.cfg.margin_per_position_usd:.2f}`/position "
                f"| Leverage `x{self.cfg.leverage}` | Max `{self.cfg.max_positions}` positions\n\n"
                "*ENTRY ENGINE — MA_CROSS MARKET*\n"
                "MA_CROSS is the ONLY order-entry trigger; SMC_ICT is context/direction filter only.\n"
                "*1) MA_CROSS — PRIMARY ENTRY*\n"
                + (("V2.2: 1H HMA16/32 + mandatory RSI/ADX/CHOP/DI; 15M EMA8/13 cross or pullback.\n"
                    "SMC confirmed, score >=80; neutral waits up to 4 bars; one entry per wave.\n"
                    "Spread and projected weighted net RR >=1.0 checked before PAPER entry.\n")
                   if self.strat.strategy_version == "V2.2" else
                   ("V2: 1H HMA16/32 bias; 15M EMA5/9 cross <=3 bars or pullback rejection.\n"
                    "Score 0–100: trend/structure/momentum/entry. SMC confirmed >=60, neutral >=70; opposite/unavailable blocked.\n"
                    "Chase <=0.8 ATR, candle <=1.8 ATR, structural SL 0.35–1%, <=2 ATR.\n")
                   if self.strat.strategy_version == "V2" else
                   ("V1: 15M EMA5/9 + HMA16/32 + WMA10/20 directional alignment (3/3).\n"
                    "1H quality: RSI14 vs RSI-SMA14 + ADX14 >20 + CHOP14 <58 + directional DI confirmation.\n")) +

                "Valid MA_CROSS signal -> MARKET ENTRY; SL from confirmed 15M swing structure.\n"
                "*2) SMC_ICT — CONTEXT / DIRECTION FILTER*\n"
                "15M structure + liquidity sweep/MSS + fresh OB/FVG + OTE 62–79% analysis. SMC_ICT does NOT place orders independently.\n"
                "*ENTRY ARBITRATION*\n"
                "MA + SMC: apply active version entry gates; V2.2 requires confirmation.\n"
                "MA + SMC opposite: BLOCK | SMC-only: WAIT for MA_CROSS trigger.\n"
                "TIMEFRAMES: 15M Entry/SMC Analysis + 1H MA Quality Context. No 5M, 1M, 4H or Daily strategy feeds.\n"
                "SHARED POSITION MANAGEMENT\n"
                f"TP1: +{self.TP1_R:.2f}R -> trim {self.TP1_TRIM_PCT*100:.0f}% -> SL BE+{self.TP1_LOCK_R:.2f}R\n"
                "TP2: +1.68R close remaining 30%\n"
                "Shared sizing / leverage / margin / max positions / position protection\n"
                "Telegram: Engine ID + 15M chart + Entry/SL/TP + TP1/TP2/SL/BE alerts\n"
                "Crypto entries: 24/7 | XAU/XAG/CL entries: 24/5 | Open positions managed: 24/7"
            )
        _LOG.info(
            "[EMA CHART] renderer=%s | Telegram photo pipeline inherited and active",
            getattr(ema_build_entry_chart, "__module__", "unknown"),
        )
        _LOG.info("%s | %s startup complete: position/pending lifecycle + shared risk alerts active",
                  display_name(self),getattr(self,"active_policy",self.strat.strategy_version))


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

