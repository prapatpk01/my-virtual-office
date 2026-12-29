"""Production router: independent Trend/Range/Breakout/SMC modules + Arbiter.

Only the signal-generation layer is replaced. The established Sentinel V9
position lifecycle remains responsible for execution synchronization, partial
TP, runner stop, hard SL/TP, recovery, journal and Telegram notifications.
Legacy strategy files remain available for rollback/comparison.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import time

import run_bot
from trading.bot import TradingBot, TradeRecord
from trading.telegram_notifier import TelegramNotifier
from trading import signal_state as signal_state_module
from trading.strategies.sentinel_position_compat_manager import SentinelV9Strategy
from trading.strategies.independent_multi_strategy import IndependentMultiStrategy
from trading.strategies.sentinel_quant_strategy import SentinelQuantStrategy, QUANT_MODULES
from trading.strategies.sentinel_structure_strategy import SentinelStructureStrategy, V3_MODULES, ALL_PILOT_MODULES
from trading.strategies.sentinel_v51_runtime import SentinelV51PaperStrategy
from trading.strategies.sentinel_v52_runtime import SentinelV52PaperStrategy
from trading.strategies.sentinel_v53_runtime import SentinelV53PaperStrategy
from trading import sentinel_v51_config as v51cfg
ALL_PILOT_MODULES = (*ALL_PILOT_MODULES, *v51cfg.TRI_MODULES, v51cfg.LEGACY_FIXED_MODULE)

logger = logging.getLogger("run_strategy_router")


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_symbols(name: str, fallback: list[str]) -> list[str]:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return list(dict.fromkeys(fallback))
    return list(dict.fromkeys(item.strip() for item in raw.split(",") if item.strip()))


_BASE_BUILD_CONFIG = run_bot.build_config


def _build_config() -> dict:
    config = _BASE_BUILD_CONFIG()
    legacy_symbols = _env_symbols("SIMPLE_PRECISION_SYMBOLS", config.get("symbols") or [])
    config["symbols"] = _env_symbols("SENTINEL_SYMBOLS", legacy_symbols)
    config["strategy_mode"] = "simple_precision"
    config["sentinel_display_version"] = SentinelV53PaperStrategy.VERSION
    config["fx_sleep_commodities_only"] = True
    config["candle_tf"] = "15m"
    config["interval"] = _env_int("SENTINEL_SCAN_SECONDS", 60)
    os.environ["CANDLE_TF"] = "15m"
    if config.get("exchange") not in ("okx", "bitget") or not config.get("futures") or not config.get("hedge_mode"):
        raise RuntimeError("Sentinel requires an explicit OKX or Bitget USDT-M Futures exchange in hedge mode")
    if config["exchange"] == "okx":
        logger.info("Sentinel V5.3 OKX READ-ONLY PREFLIGHT | four strategy engines unchanged | order routing disabled")
        return config
    if not config.get("paper"):
        if os.getenv("PAPER_TRADING","").strip().lower() != "false":
            raise RuntimeError("Explicit PAPER_TRADING=false required")
        config["max_positions"] = min(2, int(config.get("max_positions", 2)))
        config["leverage"] = min(20, int(config.get("leverage", 20)))
        logger.info("Sentinel V5.3 LIVE requested | separate Bitget lifecycle")
        return config
    config["max_positions"] = min(2, int(config.get("max_positions", 2)))
    config["leverage"] = min(20, int(config.get("leverage", 20)))
    from trading.sentinel_log_format import label, symbol_short
    banner = label(SentinelV53PaperStrategy.VERSION)
    logger.info("[%s | CONFIG] PAPER | Symbols=%s | Entry=5M/15M/1H closed | Context=15M/1H/4H",
                banner, ", ".join(symbol_short(sym) for sym in config["symbols"]))
    logger.info("[%s | ENGINE] H1 Donchian 24 breakout + 4H EMA20 context | ADX14>=20 OR RVOL>=1.15 (H1) | 90s entry window", banner)
    logger.info("[%s | ENGINE] M15 EMA10/50/200 + Fibonacci 0.618–0.786 + H1 EMA20/50 | Cost<=0.20R | Opposing candidates VETO",banner)
    logger.info("[%s | ENGINE] SMC HUNTER V1.2 ALL SYMBOLS | M5 Sweep/MSS/Fib 0.382–0.786 + rejection | H1/M15 Dow | H4/H1 zones | SL 3–5ATR | cost<=0.25R | fixed TP1.35R | risk<=0.25%% | PAPER",banner)
    logger.info("[%s | ENGINE] HYBRID REGIME V1.1 | H1 ADX/EMA50/200, M15 Trend pullback or Range sweep | single TP 1.50R | BTC/SOL/XAU/CL cost .20/.25/.35/.35R | PAPER main portfolio",banner)
    logger.info("[%s | RISK] Native runner TP1=1.50R/50%% | Chandelier22/3 (no hard TP2) | BE+0.15R | NetRR>=1.15 | Risk<=0.5%% | Margin<=20 | Max positions=%d | Leverage<=%dx",
                banner, config["max_positions"], config["leverage"])
    logger.info("[%s | TIME RULE] Exit after 48h if current R < 0.5 before TP1 | Post-close symbol cooldown %dm",
                banner, v51cfg.POST_CLOSE_COOLDOWN_MINUTES)
    logger.info("[%s | CADENCE] Scan=5M/15M/1H | Execute=%ds | Health=5M | Heartbeat=30M", banner, config["interval"])
    return config


def _make_strategies(symbols: list[str], config: dict) -> list[SentinelV9Strategy]:
    strategies = [SentinelV53PaperStrategy(symbol) for symbol in symbols]
    if not strategies:
        raise RuntimeError("SENTINEL_SYMBOLS/SIMPLE_PRECISION_SYMBOLS/SYMBOLS is empty")
    return strategies


_BASE_MAKE_TELEGRAM = run_bot._make_telegram


def _make_telegram(config):
    """Expose only the rendered strategy rules to the authenticated command handler."""
    notifier = _BASE_MAKE_TELEGRAM(config)
    if notifier is not None:
        from trading.sentinel_logic import render_logic
        report = render_logic(config)
        notifier.get_logic_fn = lambda: report
    return notifier


# ---------------------------------------------------------------------------
# Stable per-position V9 setup attribution.
# ---------------------------------------------------------------------------
_V9_ENTRY_CONTEXT: dict[str, dict] = {}


def _humanize_strategy_text(text: str) -> str:
    """Hide the legacy lifecycle key from all user-facing Telegram text."""
    return re.sub(
        r"\bSentinelV9\(([^)]+)\)",
        lambda match: f"SentinelStructure({match.group(1)})",
        str(text or ""),
    )


def _context_from_v9_meta(meta: dict) -> dict:
    meta = meta or {}
    a = meta.get("analysis_15m") or {}
    s = meta.get("setup_5m") or {}
    return {
        "entry_engine": str(meta.get("engine") or "INDEPENDENT_MULTI_STRATEGY+ARBITER"),
        "setup_engine": str(meta.get("selected_strategy") or meta.get("setup_family") or a.get("selected_setup") or "UNKNOWN"),
        "setup_family": str(meta.get("setup_family") or "UNKNOWN"),
        "execution_engine": str(meta.get("structure_trigger") or meta.get("entry_trigger") or s.get("trigger") or "UNKNOWN"),
        "setup_score": meta.get("setup_score") if meta.get("setup_score") is not None else a.get("selected_score"),
        "market_regime": str(meta.get("market_regime") or a.get("market_regime") or "UNKNOWN"),
        "selected_module_confidence": next(
            (item.get("confidence") for item in (a.get("module_candidates") or [])
             if item.get("module") == meta.get("selected_strategy")), None
        ),
        "tp2_r": meta.get("tp2_r_dynamic") or meta.get("rr_ratio"),
        "tp2_source": meta.get("tp2_source") or "FALLBACK_2R",
        "tp1_close_pct": meta.get("tp1_close_pct"),
        "tp1_r": meta.get("tp1_r"),
        "target_tier": meta.get("target_tier"),
        "net_rr": meta.get("net_rr"),
        "quant_version": meta.get("version"),
        "veto": meta.get("veto"),
    }


def _context_lines(ctx: dict) -> list[str]:
    if not ctx:
        return []
    setup = str(ctx.get("setup_engine") or "UNKNOWN")
    score = ctx.get("setup_score")
    if score is not None:
        try:
            setup += f" · score {float(score):.2f}"
        except (TypeError, ValueError):
            pass
    family = str(ctx.get("setup_family") or "")
    if family:
        setup += f" / {family}"
    regime = str(ctx.get("market_regime") or "UNKNOWN")
    module_conf = ctx.get("selected_module_confidence")
    module_text = f" · module confidence {float(module_conf):.2f}" if module_conf is not None else ""
    return [
        f"🧩 Selected Strategy Module : `{setup}`{module_text}",
        f"🌐 Market Regime : `{regime}`",
        f"⚡ Execution : `{ctx.get('execution_engine') or 'UNKNOWN'}`",
    ] + ([f"🛡 Adaptive Veto : `{ctx['veto']}`"] if ctx.get("veto") else [])


def _load_context(sig_state, key: str) -> dict:
    active = getattr(sig_state, "_active", {}).get(key) or {}
    if active.get("engine_context"):
        return dict(active["engine_context"])
    pp = getattr(sig_state, "_paper_positions", {}).get(key) or {}
    if pp.get("engine_context"):
        return dict(pp["engine_context"])
    return dict(_V9_ENTRY_CONTEXT.get(key) or {})


def _persist_context(bot, key: str, ctx: dict, signal=None) -> None:
    if not ctx:
        return
    _V9_ENTRY_CONTEXT[key] = dict(ctx)
    sig = getattr(bot, "_sig", None)
    if sig is None:
        return
    active = getattr(sig, "_active", {}).get(key)
    if isinstance(active, dict):
        active["engine_context"] = dict(ctx)
    pp = getattr(sig, "_paper_positions", {}).get(key)
    if isinstance(pp, dict):
        pp["engine_context"] = dict(ctx)
    if signal is not None:
        fired = getattr(sig, "_fired", [])
        for item in reversed(fired[-20:]):
            if item.get("symbol") == signal.symbol and item.get("strategy") == key.split("||", 1)[1]:
                item.update({
                    "entry_engine": ctx.get("entry_engine"),
                    "setup_engine": ctx.get("setup_engine"),
                    "execution_engine": ctx.get("execution_engine"),
                    "setup_score": ctx.get("setup_score"),
                    "market_regime": ctx.get("market_regime"),
                    "selected_module_confidence": ctx.get("selected_module_confidence"),
                    "veto": ctx.get("veto"),
                    "quant_version": ctx.get("quant_version"),
                })
                break
    try:
        sig._save()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# V9 scan diagnostics.
# ---------------------------------------------------------------------------
_ORIGINAL_LOG_SCAN = TradingBot._log_scan
_LAST_SENTINEL_SCAN: dict[str, dict] = {}


def _sentinel_log_scan(self, symbol, strategy_name, price, signal):
    meta = getattr(signal, "metadata", None) or {}

    if meta.get("engine") == "SENTINEL_QUANT":
        q = meta.get("quant") or {}
        inst = self._resolve_strategy_inst(strategy_name)
        plan = getattr(inst, "quant_plan", None) or {}
        module = meta.get("selected_strategy") or getattr(inst,"quant_module",None) or plan.get("module") or "NONE"
        candidate = signal.type.value.upper() != "HOLD"
        kind = "SIGNAL" if candidate else "5M SCAN" if meta.get("version")==v51cfg.TRI_VERSION else "1H SCAN" if meta.get("version")==v51cfg.VERSION else "15M SCAN"
        bar = getattr(inst,"quant_bar",None)
        closed_at = time.strftime("%H:%M UTC", time.gmtime((bar+(v51cfg.M5 if meta.get("version")==v51cfg.TRI_VERSION else 900000))/1000)) if bar is not None and q.get("regime") not in ("WAIT_DATA","WARMUP") else "N/A"
        reason = meta.get("hold_reason") or signal.reason
        if meta.get("version") in (SentinelStructureStrategy.VERSION, *v51cfg.MOMENTUM_VERSIONS):
            from trading.sentinel_log_format import scan
            logging.getLogger("trading_bot").info("%s", scan(
                meta.get("version"), symbol, price, closed_at, kind,
                signal.type.value.upper(), reason, q, module))
        else:
            logging.getLogger("trading_bot").info("[SENTINEL LEGACY] %s %s | %s | %s", symbol, module, kind, reason)
        return

    # Independent Multi-Strategy has its own diagnostics. Do not route it
    # through the legacy V9 formatter merely because it retains the V9 key.
    if meta.get("engine") == "INDEPENDENT_MULTI_STRATEGY":
        a = meta.get("analysis_15m") or {}
        h1 = a.get("htf_1h") or {}
        modules = a.get("module_status") or {}
        module_line = " ".join(
            f"{name}={modules.get(name, 'NOT_EVALUATED')}"
            for name in ("TREND", "RANGE", "BREAKOUT", "SMC_ICT")
        )
        diagnostics = a.get("module_diagnostics") or {}
        diagnostic_line = " ".join(f"{n}:{diagnostics.get(n, 'NOT_EVALUATED')}" for n in ("TREND", "RANGE", "BREAKOUT", "SMC_ICT"))
        arb = a.get("arbiter") or {}
        scores = arb.get("scores") or {}
        selected = meta.get("selected_strategy") or a.get("selected_setup") or "-"
        score = meta.get("setup_score")
        if score is None:
            score = a.get("selected_score")
        score_text = "-" if score is None else f"{float(score):.2f}"
        rsi = h1.get("rsi")
        smarsi = h1.get("smarsi")
        # Keep the formatter defensive: malformed diagnostics must never
        # interrupt the scan loop.
        h1_text = (
            f"1H={h1.get('bias', 'WARMUP')} "
            f"EMA8/13={_fmt_diag(h1.get('ema8'))}/{_fmt_diag(h1.get('ema13'))} "
            f"RSI/SMARSI={_fmt_diag(rsi)}/{_fmt_diag(smarsi)}"
        )
        cand = a.get("module_candidates") or []
        cand_text = ",".join(
            f"{c.get('module')}:{str(c.get('direction','?')).upper()}:"
            f"{float(c.get('confidence', 0)):.2f}/{c.get('setup','-')}"
            for c in cand
        ) or "none"
        reason = str(getattr(signal, "reason", "") or meta.get("hold_reason") or "-")
        logging.getLogger("trading_bot").info(
            "[SCAN INDEPENDENT MULTI-STRATEGY] %s px=%.4f sig=%s | %s | "
            "15M structure=%s | modules[%s] | candidates=%s | "
            "Arbiter=%s L/S=%.3f/%.3f threshold=%.2f | selected=%s score=%s | "
            "state=%s | regime=%s | diagnostics[%s] | %s",
            symbol, price, getattr(getattr(signal, "type", None), "value", "hold").upper(),
            h1_text, a.get("structure", "WARMUP"), module_line, cand_text,
            a.get("arbiter_reason", arb.get("reason", "NOT_EVALUATED")),
            float(scores.get("long", 0.0) or 0.0), float(scores.get("short", 0.0) or 0.0),
            float(a.get("score_threshold", 0.0) or 0.0), selected, score_text,
            meta.get("hold_reason", "SIGNAL_SELECTED" if selected != "-" else "HOLD"),
            a.get("market_regime", "UNKNOWN"), diagnostic_line, reason[:180],
        )
        return

    if meta.get("strategy") != "SENTINEL_V9":
        return _ORIGINAL_LOG_SCAN(self, symbol, strategy_name, price, signal)

    reason = str(getattr(signal, "reason", "") or "")
    if reason != "5M bar already evaluated" and (meta.get("analysis_15m") or meta.get("setup_5m")):
        _LAST_SENTINEL_SCAN[symbol] = meta
    view = _LAST_SENTINEL_SCAN.get(symbol, meta) if reason == "5M bar already evaluated" else meta
    a = view.get("analysis_15m") or {}
    s = view.get("setup_5m") or {}
    gate = "PASS" if s.get("market_ready") else "BLOCK" if s else "-"
    blocks = s.get("blocks", []) or s.get("gate_blocks", []) or []
    candidate = s.get("trigger_candidate") or s.get("trigger") or "-"
    comp = a.get("components") or {}
    repeat_tag = " | cached=same-5M-bar" if reason == "5M bar already evaluated" else ""

    logging.getLogger("trading_bot").info(
        "[SCAN SENTINEL V9] %s px=%.4f sig=%s | 15M setup=%s side=%s score=%s/%s L/S=%s/%s | "
        "T=%s QL/QS=%s/%s Struct=%s Loc=%s roomL/S=%s/%s ADX15=%s CHOP15=%s RSI=%s/%s HMA=%s | "
        "pts[T/Q/S/L/M]=%s/%s/%s/%s/%s | 5M gate=%s ADX=%s CHOP=%s ATRx=%s candidate=%s trigger=%s "
        "body=%s closePos=%s distEMA=%s volx=%s chase=%s rawRisk=%s%% slATR=%s strict=%s | "
        "TP2R=%s source=%s | blocks=%s | %s%s",
        symbol, price, getattr(getattr(signal, "type", None), "value", "hold").upper(),
        a.get("selected_setup", "-") or "-", a.get("direction", "NEUTRAL") or "NEUTRAL",
        a.get("selected_score", "-"), a.get("score_threshold", "-"), a.get("score_long", "-"), a.get("score_short", "-"),
        a.get("trend", "-"), a.get("trend_quality_long", "-"), a.get("trend_quality_short", "-"),
        a.get("structure", "-"), a.get("location", "-"), a.get("room_long_atr", "-"), a.get("room_short_atr", "-"),
        a.get("adx", "-"), a.get("chop", "-"), a.get("rsi", "-"), a.get("rsi_sma", "-"), a.get("hma_slope_atr", "-"),
        comp.get("trend", "-"), comp.get("quality", "-"), comp.get("structure", "-"), comp.get("location", "-"), comp.get("momentum", "-"),
        gate, s.get("adx", "-"), s.get("chop", "-"), s.get("atr_ratio", "-"), candidate, s.get("trigger", "-") or "-",
        s.get("body_atr", "-"), s.get("close_pos", "-"), s.get("dist_ema_atr", "-"), s.get("volume_ratio", "-"),
        s.get("chase_atr", "-"), s.get("raw_risk_pct", "-"), s.get("sl_atr", s.get("raw_sl_atr", "-")),
        "Y" if s.get("strict_mode") else "N", view.get("tp2_r_dynamic", "-"), view.get("tp2_source", "-"),
        ",".join(blocks) or "none", reason, repeat_tag,
    )


def _fmt_diag(value):
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "-"


# ---------------------------------------------------------------------------
# Lifecycle compatibility across Sentinel versions.
# ---------------------------------------------------------------------------
_ORIGINAL_RESOLVE_STRATEGY = TradingBot._resolve_strategy_inst


def _sentinel_resolve_strategy(self, strategy_name: str):
    inst = _ORIGINAL_RESOLVE_STRATEGY(self, strategy_name)
    if inst is not None:
        return inst
    raw = str(strategy_name or "")
    bare = raw[:-2] if raw.endswith((":L", ":S")) else raw
    prefixes = (
        "SentinelV7(", "SentinelV7.1(", "SentinelV8(", "SentinelV8.1(",
        "SentinelV10(", "SentinelV10.1(", "SentinelV10.2(",
    )
    for prefix in prefixes:
        if bare.startswith(prefix) and bare.endswith(")"):
            symbol = bare[len(prefix):-1]
            return self._strategy_map.get(f"SentinelV9({symbol})")
    return None


# ---------------------------------------------------------------------------
# V9 fill synchronization + context persistence.
# ---------------------------------------------------------------------------
_ORIGINAL_EXECUTE_SIGNAL = TradingBot._execute_signal


async def _sentinel_execute_signal(self, signal, strategy_name: str, direction: str = "long", candles=None):
    is_v9 = str(strategy_name).startswith("SentinelV9")
    key = f"{signal.symbol}||{strategy_name}"
    ctx = {}
    if is_v9 and ((signal.metadata or {}).get("version") not in v51cfg.MOMENTUM_VERSIONS or (signal.metadata or {}).get("version")!=getattr(self._resolve_strategy_inst(strategy_name),"VERSION",None)):
        self._sig.unlock_strategy(signal.symbol,strategy_name)
        self._cancel_pending_entry(strategy_name,reason="RETIRED_SENTINEL_ENTRY")
        return
    if is_v9 and (signal.metadata or {}).get("engine") == "SENTINEL_QUANT":
        if not self.connector.paper:
            self._sig.unlock_strategy(signal.symbol, strategy_name)
            self._cancel_pending_entry(strategy_name, reason="QUANT PAPER ONLY")
            return
        ctx = _context_from_v9_meta(signal.metadata)
        _V9_ENTRY_CONTEXT[key] = dict(ctx)
        result = await _ORIGINAL_EXECUTE_SIGNAL(self, signal, strategy_name, direction=direction, candles=candles)
        saved = self._sig._paper_positions.get(key)
        pos = self.risk._positions.get(key)
        if saved and pos:
            _persist_context(self, key, ctx, signal=signal)
            inst = self._resolve_strategy_inst(strategy_name)
            inst.attach_existing_position(direction, pos.entry_price, pos.stop_loss, pos.take_profit)
            inst.restore_quant_position(saved)
        else:
            _V9_ENTRY_CONTEXT.pop(key,None)
        return result
    if is_v9:
        meta = signal.metadata or {}
        ctx = _context_from_v9_meta(meta)
        _V9_ENTRY_CONTEXT[key] = dict(ctx)
        sl = meta.get("stop_loss")
        if sl:
            try:
                px = float((await self.connector.fetch_ticker(signal.symbol))["last"])
                risk = abs(px - float(sl))
                if risk > 0:
                    rr = float(meta.get("rr_ratio") or SentinelV9Strategy.DYNAMIC_TP_FALLBACK_R)
                    rr = max(SentinelV9Strategy.DYNAMIC_TP_MIN_R, min(SentinelV9Strategy.DYNAMIC_TP_MAX_R, rr))
                    tp1r = float(meta.get("tp1_r") or SentinelV9Strategy.TP1_R)
                    meta["rr_ratio"] = rr
                    meta["take_profit"] = px + rr * risk if direction == "long" else px - rr * risk
                    meta["tp1_price"] = px + tp1r * risk if direction == "long" else px - tp1r * risk
                    signal.metadata = meta
            except Exception as e:
                logging.getLogger("trading_bot").warning("[SENTINEL V9] pre-fill target rebase skipped [%s]: %s", signal.symbol, e)

    result = await _ORIGINAL_EXECUTE_SIGNAL(self, signal, strategy_name, direction=direction, candles=candles)
    if not is_v9:
        return result

    pos_obj = getattr(self.risk, "_positions", {}).get(key)
    if pos_obj is None or pos_obj.stop_loss is None:
        return result
    _persist_context(self, key, ctx, signal=signal)

    try:
        entry = float(pos_obj.entry_price)
        sl = float(pos_obj.stop_loss)
        actual_risk = abs(entry - sl)
        if actual_risk <= 0:
            return result
        meta = signal.metadata or {}
        rr = float(meta.get("rr_ratio") or SentinelV9Strategy.DYNAMIC_TP_FALLBACK_R)
        rr = max(SentinelV9Strategy.DYNAMIC_TP_MIN_R, min(SentinelV9Strategy.DYNAMIC_TP_MAX_R, rr))
        exact_tp = entry + rr * actual_risk if direction == "long" else entry - rr * actual_risk
        exact_tp1 = entry + SentinelV9Strategy.TP1_R * actual_risk if direction == "long" else entry - SentinelV9Strategy.TP1_R * actual_risk
        pos_obj.take_profit = exact_tp
        if self.connector.paper:
            saved = self._sig._paper_positions.get(key)
            if saved is not None:
                saved.update(sl=sl, tp=exact_tp, tp1=exact_tp1, risk_price=actual_risk)
                self._sig._save()
                self.position_monitor.restore(signal.symbol, strategy_name, saved)
        meta["take_profit"] = exact_tp
        meta["tp1_price"] = exact_tp1
        meta["rr_ratio"] = rr
        meta["tp2_r_dynamic"] = rr
        signal.metadata = meta
        ctx["tp2_r"] = rr
        ctx["tp2_source"] = meta.get("tp2_source") or ctx.get("tp2_source")
        _persist_context(self, key, ctx, signal=signal)

        strategy_inst = self._resolve_strategy_inst(strategy_name)
        if hasattr(strategy_inst, "attach_existing_position"):
            strategy_inst.attach_existing_position(direction, entry, sl, exact_tp)
        try:
            await self.connector.set_position_tpsl(signal.symbol, direction, float(pos_obj.amount), sl=sl, tp=exact_tp)
        except Exception as e:
            logging.getLogger("trading_bot").warning("[SENTINEL V9] exact post-fill TP replace failed [%s]: %s", signal.symbol, e)
        logging.getLogger("trading_bot").info(
            "[SENTINEL V9 FILL-SYNC] %s %s entry=%.4f SL=%.4f TP=%.4f exact=%.2fR source=%s setup=%s trigger=%s",
            signal.symbol, direction.upper(), entry, sl, exact_tp, rr, meta.get("tp2_source", "FALLBACK_2R"),
            ctx.get("setup_engine", "-"), ctx.get("execution_engine", "-"),
        )
    except Exception as e:
        logging.getLogger("trading_bot").warning("[SENTINEL V9] post-fill synchronization failed [%s]: %s", signal.symbol, e)
    return result


# ---------------------------------------------------------------------------
# Persist attribution in final journal outcomes / paper stats.
# ---------------------------------------------------------------------------
_ORIGINAL_RECORD_OUTCOME = signal_state_module.SignalState.record_outcome


def _sentinel_record_outcome(self, *args, **kwargs):
    symbol = kwargs.get("symbol") if "symbol" in kwargs else (args[0] if len(args) > 0 else "")
    strategy = kwargs.get("strategy") if "strategy" in kwargs else (args[7] if len(args) > 7 else "")
    key = f"{symbol}||{strategy}"
    ctx = _load_context(self, key) if str(strategy).startswith("SentinelV") else {}
    outcome = _ORIGINAL_RECORD_OUTCOME(self, *args, **kwargs)
    if ctx:
        outcome["engine_context"] = dict(ctx)
        if outcome.get("module") in (None, "UNKNOWN") and ctx.get("setup_engine") in ("TREND","RANGE","BREAKOUT","SMC_ICT",*ALL_PILOT_MODULES):
            outcome["module"] = ctx["setup_engine"]
        for field in ("entry_engine", "setup_engine", "execution_engine", "setup_score", "market_regime", "selected_module_confidence"):
            outcome[field] = ctx.get(field)
        try:
            self._save()
        except Exception:
            pass
    return outcome


_ORIGINAL_SUMMARY = signal_state_module.SignalState.summary


def _sentinel_summary(self):
    data = _ORIGINAL_SUMMARY(self)
    groups: dict[str, dict] = {}
    for o in getattr(self, "_outcomes", []):
        if o.get("virtual") or not str(o.get("strategy") or "").startswith("SentinelV9"):
            continue
        setup = o.get("setup_engine") or (o.get("engine_context") or {}).get("setup_engine") or "UNKNOWN"
        d = groups.setdefault(setup, {"trades": 0, "wins": 0, "losses": 0, "total_r": 0.0, "pnl_usd": 0.0})
        d["trades"] += 1
        won = float(o.get("pnl_usd") or 0) > 0
        d["wins" if won else "losses"] += 1
        d["total_r"] += float(o.get("pnl_r") or 0.0)
        d["pnl_usd"] += float(o.get("pnl_usd") or 0.0)
    for d in groups.values():
        d["win_rate"] = round(d["wins"] / d["trades"] * 100.0, 1) if d["trades"] else 0.0
        d["total_r"] = round(d["total_r"], 2)
        d["pnl_usd"] = round(d["pnl_usd"], 2)
    data["v9_engine_stats"] = groups

    # Regime attribution is stored at entry and carried into each final outcome.
    # Keep this independent from module attribution to isolate environment effects.
    regimes: dict[str, dict] = {}
    for o in getattr(self, "_outcomes", []):
        if o.get("virtual") or not str(o.get("strategy") or "").startswith("SentinelV9"):
            continue
        ctx = o.get("engine_context") or {}
        regime = str(o.get("market_regime") or ctx.get("market_regime") or "UNKNOWN")
        d = regimes.setdefault(regime, {"trades": 0, "wins": 0, "losses": 0, "total_r": 0.0, "pnl_usd": 0.0})
        d["trades"] += 1
        won = float(o.get("pnl_usd") or 0) > 0
        d["wins" if won else "losses"] += 1
        d["total_r"] += float(o.get("pnl_r") or 0.0)
        d["pnl_usd"] += float(o.get("pnl_usd") or 0.0)
    for d in regimes.values():
        d["win_rate"] = round(d["wins"] / d["trades"] * 100.0, 1) if d["trades"] else 0.0
        d["total_r"] = round(d["total_r"], 2)
        d["pnl_usd"] = round(d["pnl_usd"], 2)
    data["v9_regime_stats"] = regimes
    return data


# ---------------------------------------------------------------------------
# Telegram lifecycle — OPEN / TP1 / TP2 / SL / technical close.
# ---------------------------------------------------------------------------
_ORIGINAL_BUILD_ORDER_CAPTION = TelegramNotifier.build_order_caption


def _sentinel_build_order_caption(self, *args, **kwargs):
    text = _ORIGINAL_BUILD_ORDER_CAPTION(self, *args, **kwargs)
    strategy = kwargs.get("strategy")
    symbol = kwargs.get("symbol")
    if strategy is None and len(args) >= 5:
        strategy = args[4]
    if symbol is None and len(args) >= 1:
        symbol = args[0]
    if "SentinelV9" in str(strategy or "") or "SentinelV9" in text:
        ctx = _V9_ENTRY_CONTEXT.get(f"{symbol}||{strategy}") or {}
        module = ctx.get("setup_engine") or kwargs.get("selected_strategy")
        if module==v51cfg.HYBRID_MODULE:
            text=text.replace("🎯 TP2 :", "🎯 TP :").replace("🏁 Exit : trend flip (EMA cross-back / close past EMA)","🏁 Hybrid Regime V1.1: fixed TP 1.50R / 100%; hard SL, 24h time exit")
            if ctx:text+="\n"+"\n".join(_context_lines(ctx))
            return _humanize_strategy_text(text).replace("SentinelStructure(","SentinelV5.3(")
        if module==v51cfg.HUNTER_MODULE:
            text=text.replace("🎯 TP2 :", "🎯 TP :").replace("🏁 Exit : trend flip (EMA cross-back / close past EMA)","🏁 V5.3 SMC Hunter Exit: fixed TP 1.35R / 100%; hard SL, no partial or runner")
            if ctx:text+="\n"+"\n".join(_context_lines(ctx))
            return _humanize_strategy_text(text).replace("SentinelStructure(","SentinelV5.3(")
        if module in v51cfg.RUNNER_MODULES:
            vers="V5.3" if ctx.get("quant_version")==v51cfg.TRI_VERSION else "V5.2" if ctx.get("quant_version")==v51cfg.ACTIVE_VERSION else "V5.1"
            engine="EMA/Fib M15" if module==v51cfg.FIB_MODULE else "Donchian 24H"
            exit_text = (f"{vers} {engine} | TP1 1.50R trim50% | BE+0.15R | Chandelier 22/3 runner | "
                         f"No fixed TP2 | Time exit 48h / Cooldown {v51cfg.POST_CLOSE_COOLDOWN_MINUTES}m")
            text = text.replace("🏁 Exit : trend flip (EMA cross-back / close past EMA)", f"🏁 {vers} Exit : "+exit_text)
            if ctx: text += "\n" + "\n".join(_context_lines(ctx))
            return _humanize_strategy_text(text).replace("SentinelStructure(", f"Sentinel{vers}(")
        if module in ALL_PILOT_MODULES:
            exit_text = ("VWAP fixed target / 12-bar time stop (full close)" if module==QUANT_MODULES[0]
                         else f"TP1 1.5R trim{float(ctx.get('tp1_close_pct') or .30):.0%} / TP2 {float(ctx.get('tp2_r') or 2.5):.2f}R ({ctx.get('target_tier') or 'LEGACY'}) / BE+0.15R / ATR trail / time stop")
            text = text.replace("🏁 Exit : trend flip (EMA cross-back / close past EMA)", ("🏁 Structure Exit : " if module in V3_MODULES else "🏁 Quant Exit : ")+exit_text)
            if module==QUANT_MODULES[0]: text=text.replace("🎯 TP2 :", "🎯 VWAP Target :")
            if ctx: text += "\n" + "\n".join(_context_lines(ctx))
            return _humanize_strategy_text(text)
        text = text.replace(
            "🏁 Exit : trend flip (EMA cross-back / close past EMA)",
            "🧠 Signal : independent Trend / Range / Breakout / SMC-ICT modules + Arbiter\n"
            "⚡ MTF : 1H EMA8/13 + RSI/SMARSI · 15M structure · 5M execution\n"
            "🛑 SL : existing fee-aware 5M structure risk manager\n"
            "🎯 TP1 : existing +1R partial / runner lock lifecycle\n"
            "🎯 TP2 : module-specific RR proposal\n"
            "🏁 Exit : existing technical exit + hard SL/TP lifecycle",
        )
        ctx = _V9_ENTRY_CONTEXT.get(f"{symbol}||{strategy}") or {}
        if ctx:
            text += "\n" + "\n".join(_context_lines(ctx))
    return _humanize_strategy_text(text)


_ORIGINAL_NOTIFY = TelegramNotifier.notify


def _sentinel_notify(self, text: str):
    if text and "SentinelV9" in text and ("Partial Take-Profit" in text or "SL moved to lock profit" in text):
        strat_m = re.search(r"\[(SentinelV9[^\]]+)\]", text)
        sym_m = re.search(r"`([^`]+)`", text)
        if strat_m and sym_m:
            ctx = _V9_ENTRY_CONTEXT.get(f"{sym_m.group(1)}||{strat_m.group(1)}") or {}
            if ctx:
                text += "\n" + "\n".join(_context_lines(ctx))
                if ctx.get("quant_version") in v51cfg.MOMENTUM_VERSIONS:
                    text=text.replace("SentinelV9(", "Sentinel"+ctx["quant_version"].replace("MOMENTUM","V")+"(")
    return _ORIGINAL_NOTIFY(self, _humanize_strategy_text(text))


_ORIGINAL_NOTIFY_TRADE_CLOSED = TelegramNotifier.notify_trade_closed


def _sentinel_notify_trade_closed(self, symbol: str, outcome: dict, stats: dict):
    strategy = str(outcome.get("strategy") or "")
    if not strategy.startswith("SentinelV"):
        return _ORIGINAL_NOTIFY_TRADE_CLOSED(self, symbol, outcome, stats)
    ctx = outcome.get("engine_context") or {}
    won = outcome.get("won", outcome.get("pnl_usd", 0) > 0)
    result_emoji = "✅" if won else "❌"
    label = outcome.get("reason_label", "Position Closed")
    side = str(outcome.get("side") or "").upper()
    entry = float(outcome.get("entry") or 0.0)
    exit_px = float(outcome.get("exit") or 0.0)
    pnl_r = float(outcome.get("pnl_r") or 0.0)
    pnl_usd = float(outcome.get("pnl_usd") or 0.0)
    fill = outcome.get("fill") or {}
    if outcome.get("paper_mode") is not True and fill.get("net_pnl") is not None:
        pnl_usd = float(fill.get("net_pnl") or 0.0)
    sign = "+" if pnl_usd >= 0 else "-"
    from trading.sentinel_stats import is_v51_trade, is_v52_trade, is_v53_trade, entry_version_label
    active_entry = is_v53_trade(outcome) or is_v52_trade(outcome) or is_v51_trade(outcome)
    vers="V5.3" if is_v53_trade(outcome) else "V5.2" if is_v52_trade(outcome) else "V5.1"
    display=strategy.replace("SentinelV9(",f"Sentinel{vers}(") if active_entry else _humanize_strategy_text(strategy)
    lines = [
        f"{result_emoji} *{label}*",
        f"`{symbol}` {side} · `{display}`",
        f"Entry version: {entry_version_label(outcome)} · " + (f"{vers} performance" if active_entry else "Legacy / not counted in V5.1–V5.3"),
        f"Entry `{entry:,.4f}` → Exit `{exit_px:,.4f}`",
        f"💵 Net P&L `{sign}${abs(pnl_usd):,.4f}` | `{pnl_r:+.2f}R`",
    ]
    if ctx:
        lines.extend(_context_lines(ctx))
    lines.append(f"📌 Reason : `{outcome.get('reason', 'closed')}`")
    if outcome.get("paper_mode") is not False and not outcome.get("virtual"):
        lines.append(f"⏳ Symbol re-entry cooldown: {v51cfg.POST_CLOSE_COOLDOWN_MINUTES}m; requires a new engine candle close.")
    self.notify("\n".join(lines))


_ORIGINAL_RENDER_STATS = TelegramNotifier._render_stats


def _sentinel_render_stats(self, s: dict) -> str:
    text = _ORIGINAL_RENDER_STATS(self, s)
    groups = s.get("v9_engine_stats") or {}
    text = _humanize_strategy_text(text)
    if not groups:
        return text
    lines = [text, "", "—" * 16, "MULTI-STRATEGY · BY MODULE", "—" * 16]
    for name, d in sorted(groups.items(), key=lambda kv: -kv[1].get("total_r", 0.0)):
        sign = "+" if d.get("pnl_usd", 0.0) >= 0 else "-"
        lines.append(
            f"`{name}` {d.get('trades', 0)} trades · {d.get('win_rate', 0):.1f}%WR · "
            f"`{d.get('total_r', 0):+.2f}R` · `{sign}${abs(d.get('pnl_usd', 0.0)):.2f}`"
        )
    regimes = s.get("v9_regime_stats") or {}
    if regimes:
        lines.extend(["", "—" * 16, "MULTI-STRATEGY · BY MARKET REGIME", "—" * 16])
        for name, d in sorted(regimes.items(), key=lambda kv: -kv[1].get("total_r", 0.0)):
            sign = "+" if d.get("pnl_usd", 0.0) >= 0 else "-"
            lines.append(
                f"`{name}` {d.get('trades', 0)} trades · {d.get('win_rate', 0):.1f}%WR · "
                f"`{d.get('total_r', 0):+.2f}R` · `{sign}${abs(d.get('pnl_usd', 0.0)):.2f}`"
            )
    return "\n".join(lines)


# Human-facing startup name; keep strategy.name unchanged for position keys.
_ORIGINAL_NOTIFY_BOT_STARTED = TelegramNotifier.notify_bot_started


def _multi_notify_bot_started(self, paper: bool, strategies: list[str], symbols: list[str]):
    display = [
        re.sub(r"^SentinelV9\((.*)\)$", r"SentinelV5.3(\1)", str(name))
        for name in strategies
    ]
    return _ORIGINAL_NOTIFY_BOT_STARTED(self, paper, display, symbols)




# ---------------------------------------------------------------------------
# Exit labels.
# ---------------------------------------------------------------------------
_ORIGINAL_CLASSIFY_EXIT_REASON = signal_state_module.classify_exit_reason


def _sentinel_classify_exit_reason(reason: str, won: bool):
    if "quant_time_exit" in (reason or "").lower() or "quant_no_follow_through_exit" in (reason or "").lower():
        return ("Legacy Time Exit (2h / MFE below 0.60R)" if "v6 " in (reason or "").lower() else "Quant Time / No Follow-through Exit", "⏱️")
    if "bias_flip_exit" in (reason or "").lower():
        return ("15M Scored Setup Flip Exit", "↩️")
    return _ORIGINAL_CLASSIFY_EXIT_REASON(reason, won)


# ---------------------------------------------------------------------------
# PAPER: hard SL/TP has priority and fills at the configured trigger level.
# ---------------------------------------------------------------------------
_ORIGINAL_TICK = TradingBot._tick


async def _sentinel_tick_hard_stop_first(self):
    if getattr(self.connector, "paper", False):
        for pos_info in list(self.risk.get_positions()):
            strategy_name = pos_info.get("strategy", "")
            if not str(strategy_name).startswith("SentinelV"):
                continue
            sym = pos_info["symbol"]
            try:
                key = f"{sym}||{strategy_name}"
                persisted = _load_context(self._sig, key)
                if persisted:
                    _V9_ENTRY_CONTEXT[key] = persisted
                price = float((await self.connector.fetch_ticker(sym))["last"])
                self._observe_legacy_progress(self._resolve_strategy_inst(strategy_name),key,price)
                trigger = self.risk.check_stops(sym, price, strategy=strategy_name)
                if not trigger:
                    continue
                trigger_px = pos_info.get("stop_loss") if trigger == "stop_loss" else pos_info.get("take_profit") if trigger == "take_profit" else price
                trigger_px = float(trigger_px or price)
                saved = self._sig._paper_positions.get(key) or {}
                if saved.get("module")==v51cfg.LEGACY_FIXED_MODULE and trigger=="take_profit" and not saved.get("tp1_hit"):
                    # On a jump through both targets, book the first half at its
                    # configured TP1 before closing the remaining half at TP2.
                    inst=self._resolve_strategy_inst(strategy_name)
                    update=inst.tick_open_position(price,key) if inst else None
                    if update and update.action=="partial_tp":
                        await self._handle_pos_update(pos_info,update,price,inst)
                        pos_info=next((p for p in self.risk.get_positions() if p.get("symbol")==sym and p.get("strategy")==strategy_name),None)
                        if pos_info is None:continue
                        saved=self._sig._paper_positions.get(key) or {}
                        if not saved.get("tp1_hit"):
                            logger.warning("[SENTINEL LEGACY] TP1 proxy incomplete; protecting remaining position at TP2")
                if saved.get("module") in ALL_PILOT_MODULES and trigger=="stop_loss":
                    trigger_px = min(trigger_px,price) if pos_info["side"]=="long" else max(trigger_px,price)
                side = "sell" if pos_info["side"] == "long" else "buy"
                pos_side = pos_info["side"] if self._hedge_mode else None
                close_order = await self.connector.create_order(
                    sym, side, pos_info["amount"], order_type="limit", price=trigger_px, pos_side=pos_side
                )
                fill = self._close_fill_info(key, close_order, trigger_px, pos_info["amount"], 1.0, final=True)
                exit_px = fill["exit_avg_px"]
                pnl = fill["net_pnl"] if fill["net_pnl"] is not None else (
                    (exit_px - pos_info["entry"]) * pos_info["amount"] if pos_info["side"] == "long"
                    else (pos_info["entry"] - exit_px) * pos_info["amount"]
                )
                self._record_trade(TradeRecord(
                    timestamp=int(time.time() * 1000), symbol=sym, side=side, price=exit_px,
                    amount=fill["exit_sz"], pnl=round(pnl, 4), strategy=strategy_name,
                    reason=trigger, paper=True,
                ))
                outcome = self._sig.record_outcome(
                    symbol=sym, side=pos_info["side"], entry=pos_info["entry"], exit_price=exit_px,
                    sl=pos_info.get("stop_loss"), tp=pos_info.get("take_profit"), reason=trigger,
                    strategy=strategy_name, fill=fill, paper_mode=True,
                )
                self._sig.unlock_strategy(sym, strategy_name)
                self.risk.close_position(sym, strategy=strategy_name)
                strategy_inst = self._resolve_strategy_inst(strategy_name)
                self._on_position_closed(sym, strategy_name, exit_px, trigger, strategy_inst)
                logging.getLogger("trading_bot").info(
                    "[SENTINEL PAPER TRIGGER-FILL] %s closed by %s @ %.4f [%s]",
                    sym, trigger, exit_px, strategy_name,
                )
                if self.telegram:
                    self.telegram.notify_trade_closed(sym, outcome, self._sig.summary())
                self._check_cooldown_trigger(pnl, sym)
                _V9_ENTRY_CONTEXT.pop(key, None)
            except Exception as e:
                logging.getLogger("trading_bot").error(
                    "[SENTINEL V9 PAPER] hard-stop precheck failed [%s %s]: %s",
                    strategy_name, sym, e,
                )
    return await _ORIGINAL_TICK(self)


run_bot.build_config = _build_config
run_bot._make_strategies = _make_strategies
run_bot._make_telegram = _make_telegram
TradingBot._log_scan = _sentinel_log_scan
TradingBot._resolve_strategy_inst = _sentinel_resolve_strategy
TradingBot._execute_signal = _sentinel_execute_signal
TradingBot._tick = _sentinel_tick_hard_stop_first
TelegramNotifier.notify_bot_started = _multi_notify_bot_started
TelegramNotifier.build_order_caption = _sentinel_build_order_caption
TelegramNotifier.notify = _sentinel_notify
TelegramNotifier.notify_trade_closed = _sentinel_notify_trade_closed
TelegramNotifier._render_stats = _sentinel_render_stats
signal_state_module.SignalState.record_outcome = _sentinel_record_outcome
signal_state_module.SignalState.summary = _sentinel_summary
signal_state_module.classify_exit_reason = _sentinel_classify_exit_reason

logger.info(
    "[SENTINEL V%s | BOOT] Quad Donchian + EMA/Fib + SMC Hunter + Hybrid Regime V1.1 | separate PAPER/LIVE books",
    SentinelV53PaperStrategy.VERSION.removeprefix("MOMENTUM"),
)


if __name__ == "__main__":
    try:
        asyncio.run(run_bot.main())
    except KeyboardInterrupt:
        pass

