"""Adaptive V9.3S hybrid PAPER runner.

Closed-candle decision pipeline:
  1H  Trend direction
  15M Market Structure + AMD
  5M  Momentum quality + IFVG -> micro BOS -> pullback/entry

No 1M market data is requested. Entry decisions are evaluated once per newly
closed 5M candle; live price polling remains available for position management.
Higher-timeframe candle sets are cached and refreshed on their own time buckets.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import signal
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
import uuid

from trading.command_center_telemetry import heartbeat_loop
from datetime import datetime, timezone

import ccxt

from trading.connectors.binance_conn import BinanceConnector
from trading.adaptive_trading_bot import BE_LOCK_R, TP1_R, TP2_R, TradingBot
from trading.indicator_engine import compute, ema
from trading import aegis, aegis_v21, aegis_v22, adaptive_v92 as v92
from trading import aegis_alert_chart, council_watch_chart, eia_calendar
from trading.adaptive_simple_v93 import diagnose as simple_diagnose
from trading.adaptive_simple_v93_bot import SimpleV93Bot, STYLE as SIMPLE_STYLE, asset as simple_asset

from trading.adaptive_hybrid_sk import HybridSKBot, BUILD as BUILD_ID, rule_for
from trading.adaptive_hybrid_v93s import BUILD as PREVIOUS_BUILD, budgets
from trading.adaptive_hybrid_sk import smc_preflight
from trading.adaptive_sk_quality import STYLE as SK_STYLE, diagnose as sk_diagnose, RULES as SK_RULES
from trading.adaptive_sk_history import SKHistory
from trading.adaptive_council_shadow import Shadow as CouncilShadow
from trading.adaptive_council_bot import CouncilPaperBot
from trading.adaptive_council_live import CouncilLiveBot
from trading.live_account_epoch import prepare_live_epoch
from trading import engine_guard, regime_live, adaptive_v11, adaptive_risk_guard, adaptive_v10_shadow, trade_journal
from trading.live_execution_rules import OrderNotSent
from trading.paper_account_epoch import (prepare_paper_epoch, entry_after_reset,
    LEDGER_NAME, STATS_NAME, ACCOUNT_NAME, ACCOUNT_EPOCH)
from trading import adaptive_council as council_policy
from trading import bitget_real_history as real_history
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("adaptive_v9_3h_sk")


class LegacyPositionLogCadence(logging.Filter):
    """Coalesce identical legacy-position notices only; all other warnings pass."""
    def __init__(self):
        super().__init__()
        self.last = {}

    def filter(self, record):
        try:
            if record.levelno != logging.WARNING or not isinstance(record.msg,str) or not record.msg.startswith("[LIVE LEGACY POSITION] "):
                return True
            # Symbol, margin mode and leverage are already logged; no new reads.
            args=record.args
            if not isinstance(args,tuple) or len(args)!=3:return True
            symbol=str(args[0])
            current=(int(record.created)//1800,record.getMessage())
            if self.last.get(symbol)==current:return False
            self.last[symbol]=current
            return True
        except Exception:
            return True


logger.addFilter(LegacyPositionLogCadence())


def env_bool(key: str, default: bool = False) -> bool:
    value = os.getenv(key)
    return default if value is None else value.lower() in ("1", "true", "yes", "on")


def first_env(*keys: str) -> str:
    for key in keys:
        value = os.getenv(key, "").strip()
        if value:
            return value
    return ""


def fx_open(now: datetime) -> bool:
    try:
        from zoneinfo import ZoneInfo
        ny = now.astimezone(ZoneInfo("America/New_York"))
    except Exception:
        ny = now
    if ny.weekday() < 4:
        return True
    if ny.weekday() == 4:
        return ny.hour < 17
    if ny.weekday() == 5:
        return False
    return ny.hour >= 14


def load_json(path: str, default):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return default


def save_json(path: str, value) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False)
        handle.flush();os.fsync(handle.fileno())
    os.replace(temp, path)


def apply_council_account_event(account,path,event,event_id):
    applied=account.get("council_applied_events",[])
    if event_id in applied:return
    next_account=dict(account,realized_pnl=float(account.get("realized_pnl",0))+float(event.get("pnl",0)),updated_at=time.time(),council_applied_events=applied+[event_id])
    save_json(path,next_account)
    account.update(next_account)


def field(candle, name: str, index: int) -> float:
    value = getattr(candle, name, None)
    if value is None and isinstance(candle, dict):
        value = candle.get(name)
    if value is None and isinstance(candle, (list, tuple)) and len(candle) > index:
        value = candle[index]
    return float(value or 0.0)


def timestamp(candle):
    value = getattr(candle, "timestamp", None)
    if value is None and isinstance(candle, dict):
        value = candle.get("timestamp")
    if value is None and isinstance(candle, (list, tuple)) and candle:
        value = candle[0]
    return value


def duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes = seconds // 60
    return f"{days}d {hours}h {minutes}m" if days else f"{hours}h {minutes}m" if hours else f"{minutes}m"


def display_payload(value):
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {key: display_payload(item) for key, item in value.items()}
    if isinstance(value, list):
        return [display_payload(item) for item in value]
    return value


def trade_text(order_type: str, payload: dict, paper: bool) -> str:
    mode = "PAPER" if paper else "LIVE"
    direction = str(payload.get("direction", ""))
    symbol = str(payload.get("symbol", ""))
    style = str(payload.get("style", "LEGACY"))

    if order_type.startswith("OPEN_") and payload.get("council_origin"):
        entry=payload["entry"] if paper else float(payload.get("actual_entry_price") or payload["entry"])
        lines=[f"{'🟢' if direction=='LONG' else '🔴'} ADAPTIVE COUNCIL — {mode} | {symbol} {direction}",
               f"Origin: {payload['council_origin']} | Vote: {payload.get('council_votes',0)}/{3 if paper else 5} | AEGIS: PASS (separate)",
               f"Entry {entry:.6g} | SL {payload['sl']:.6g}",
               f"TP {payload['tp']:.6g} (100%)" if style==SIMPLE_STYLE or payload.get("single_tp") else f"TP1 {payload['tp1']:.6g} (50%) | TP2 {payload['tp2']:.6g}",
               f"Estimated SL risk USDT {payload['risk_usdt']:.2f}"]
        if payload.get("single_tp"):lines.append(f"TP planned {payload.get('tp1_r',0):.2f}R gross | Net RR {payload.get('net_rr',0):.2f} (pre-fill estimate)")
        if paper:lines.append("PAPER simulation; no exchange order.")
        else:
            lines.extend([f"Filled size {payload['size']:.8g} | Position value ${entry*payload['size']:.2f}",
                          f"Margin {payload.get('margin_usdt') if payload.get('margin_usdt') is not None else 'N/A'} USDT | {payload.get('margin_mode') or 'UNKNOWN'} {payload.get('exchange_leverage') or 'N/A'}x",
                          f"Entry fee {float(payload.get('entry_fee_usdt') or 0):.8f} USDT (fill history)" if payload.get("entry_fill_verified") and payload.get("fee_data_complete") else "Entry fee pending fill history verification"])
        return "\n".join(lines)
    if order_type.startswith("OPEN_") and style==SK_STYLE:
        return "\n".join([
            f"{'🟢' if direction=='LONG' else '🔴'} ADAPTIVE V9.3H-SK · {mode} — {symbol} {direction}",
            "H1 Special K + 4H EMA20/50 bias",
            f"ADX {payload.get('adx') or 0:.1f} | CHOP {payload.get('chop') or 0:.1f} | RVOL {payload.get('rvol') or 0:.2f} | Cost/R {payload['cost_r']:.3f}",
            f"Entry {payload['entry']:.6g} | SL {payload['sl']:.6g}",
            f"TP1 {payload['tp1']:.6g} ({payload.get('tp1_r',1.5):g}R · 50% · SL→BE)",
            f"TP2 {payload['tp2']:.6g} ({payload.get('tp2_r',2.5):g}R · remaining 50%)",
            f"Risk ${payload['risk_usdt']:.2f} | PAPER simulation, no exchange order."
        ])
    if order_type.startswith("OPEN_") and style==SIMPLE_STYLE:
        return ("🟢" if direction=="LONG" else "🔴")+f" ADAPTIVE V9.3H-SK · {mode} · BTC SIMPLE {symbol} {direction}\n4H {payload.get('tss_bias')} | M15 EMA9/21 pullback + BOS\nRVOL {payload.get('rvol',0):.2f} | ATR1H {payload.get('atr_1h',0):.4f}\nEntry {payload['entry']:.6g} | SL {payload['sl']:.6g}\nTP {payload['tp']:.6g} (1.8R gross · 100%)\nNet RR {payload['net_rr']:.2f} | Risk ${payload['risk_usdt']:.2f}\nSimulated PAPER fill; no exchange order."
    if order_type.startswith("OPEN_"):
        profile = v92.by_name(payload.get("v92_profile"))
        tp1_r, tp2_r = (profile.tp1_r, profile.tp2_r) if profile else (TP1_R, TP2_R)
        lock_text = "cost-aware BE lock" if profile and profile.cost_lock else f"BE+{BE_LOCK_R:g}R"
        return "\n".join([
            f"{'🟢' if direction == 'LONG' else '🔴'} ADAPTIVE V9.3H-SK · CL SMC {direction} — {symbol}",
            f"Mode: {mode} | Engine: V9.2 SMC | M5 CLOSED | {profile.name if profile else 'legacy'}",
            f"1H Trend: {payload.get('tss_bias','-')} ({float(payload.get('tss_score',0)):.0f})",
            f"M15 Structure: {payload.get('structure','-')}",
            f"M5 AMD: {payload.get('amd_phase','-')}",
            f"M5 ENTRY ZONE: {float(payload.get('ifvg_low',0)):,.4f} – {float(payload.get('ifvg_high',0)):,.4f}",
            f"Trigger: {payload.get('trigger', '-')}",
            "",
            f"Entry: {float(payload.get('entry',0)):,.4f}",
            f"SL: {float(payload.get('sl',0)):,.4f} ({float(payload.get('sl_pct',0)):.2f}%)",
            f"TP1: {float(payload.get('tp1',0)):,.4f} (Gross {tp1_r:g}R · close 50% · SL→{lock_text})",
            f"TP2: {float(payload.get('tp2',0)):,.4f} (Gross {tp2_r:g}R · close remaining)",
            "Runner after TP1: M15/M5 invalidation can exit early",
            f"Size: {float(payload.get('size',0)):,.6g} | Risk: ${float(payload.get('risk_usdt',0)):.2f}",
        ])

    pnl = float(payload.get("pnl", 0.0))
    gross_pnl = float(payload.get("gross_pnl", pnl))
    fees = float(payload.get("fees_usdt", 0.0))
    fee_complete = bool(payload.get("fee_data_complete", False))
    r_line = ("Net R: {:+.3f}R".format(float(payload.get("net_r_multiple", payload.get("r_multiple", 0.0))))
              if fee_complete else "Net R: N/A · exchange fee data incomplete/not available")
    return (
        f"{'✅' if pnl >= 0 else '❌'} [{mode}] {'V9.3H-SK' if payload.get('entry_build')==BUILD_ID else 'LEGACY'} {style} {payload.get('reason','CLOSE')} — {symbol} {direction}\n"
        f"Price: {float(payload.get('price',0)):,.4f}\n"
        f"Gross PnL: ${gross_pnl:+.2f} · Fees: ${fees:.4f}\n"
        f"Net PnL (fee status: {'complete' if fee_complete else 'incomplete'}): ${pnl:+.2f}\n"
        f"Gross R: {float(payload.get('gross_r_multiple',0)):+.3f}R · {r_line}"
        + (f"\n🛡 AEGIS: {payload['aegis_detail']}\nRe-entry cooldown: 30m minimum" if payload.get("aegis_detail") else "")
        + (f"\nCouncil origin: {payload['council_origin']} | {payload.get('council_reason','Native risk management')}" if payload.get("council_origin") else "")
    )



def position_health(position, indicators: dict) -> dict:
    """Read-only health score for an open Adaptive SMC position."""
    direction = position.direction.upper()
    if position.style==SK_STYLE:
        sg=1 if direction=="LONG" else -1
        macro=indicators.get("macro");sk=indicators.get("sk");sig=indicators.get("sk_signal")
        if macro is None or sk is None or sig is None:
            score=50;reasons=["H1 SK context warming up"]
        else:
            aligned=macro==sg;primary=sg*(sk-sig)>0
            score=50*int(aligned)+40*int(primary)+10*int(position.tp1_hit)
            reasons=[f"4H bias {macro}",f"SK primary {'aligned' if primary else 'opposing'}"]
        return dict(score=score,label="HEALTHY" if score>=80 else "CAUTION" if score>=60 or macro is None else "WEAK",
                    reasons=reasons,trend_bias={1:"LONG",-1:"SHORT"}.get(macro,"UNKNOWN"),structure="SPECIAL_K_H1",quality=score,
                    adx_state=str(indicators.get("adx","N/A")),opposing_choch=False)
    if position.style==SIMPLE_STYLE:
        sg=1 if direction=="LONG" else -1;bias=indicators.get("bias_4h",0)
        ema9=indicators.get("ema9") or 0;ema21=indicators.get("ema21") or 0
        aligned=sg*(ema9-ema21)>0
        score=(50 if bias==sg else 20 if bias==0 else 0)+(30 if aligned else 0)+(20 if (indicators.get("shock") or 999)<=3.5 else 0)
        return dict(score=score,label="HEALTHY" if score>=80 else "CAUTION" if score>=60 else "WEAK",reasons=["4H bias "+str(bias),"M15 EMA alignment "+str(aligned)],trend_bias={1:"LONG",-1:"SHORT"}.get(bias,"NEUTRAL"),structure="EMA_PULLBACK",quality=score,adx_state=str(indicators.get("adx_1h","N/A")),opposing_choch=False)

    structure = indicators.get("m15") or {}
    quality = indicators.get("quality_long" if direction == "LONG" else "quality_short") or {}
    context = indicators.get("m15_context") or {}
    score, reasons = 0.0, []
    trend_bias = str(indicators.get("trend_bias", indicators.get("tss_bias", "NEUTRAL"))).upper()
    if trend_bias == direction:
        score += 35; reasons.append("1H aligned")
    elif trend_bias == "NEUTRAL":
        score += 17.5; reasons.append("1H neutral")
    else:
        reasons.append("1H opposing")
    structure_ok = bool(structure.get("allow_long" if direction == "LONG" else "allow_short"))
    structure_bias = str(indicators.get("structure_bias", "NEUTRAL")).upper()
    if structure_ok:
        score += 25; reasons.append("M15 structure supports")
    elif structure_bias in {"NEUTRAL", "UNKNOWN"} or indicators.get("structure") == "TRANSITION":
        score += 12; reasons.append("M15 transition")
    else:
        reasons.append("M15 structure opposing")
    quality_score = max(0.0, min(100.0, float(quality.get("score", 0.0) or 0.0)))
    score += quality_score * 0.25
    reasons.append("M5 quality {:.0f}/100".format(quality_score))
    if quality.get("veto"):
        score = max(0.0, score - 10.0); reasons.append("KDJ veto")
    context_state = str(context.get("state", "WARMUP")).upper()
    score += {"STRONG": 10.0, "MODERATE": 8.0, "BUILDING": 5.0, "WEAK": 1.0}.get(context_state, 4.0)
    reasons.append("M15 ADX " + context_state)
    opposing_choch = bool(indicators.get("runner_exit_long" if direction == "LONG" else "runner_exit_short"))
    if not opposing_choch:
        score += 5.0; reasons.append("No opposing CHOCH")
    else:
        reasons.append("Opposing M15 CHOCH")
    score = round(max(0.0, min(100.0, score)))
    label = "HEALTHY" if score >= 80 else "CAUTION" if score >= 60 else "WEAK"
    return {"score": score, "label": label, "reasons": reasons, "trend_bias": trend_bias,
            "structure": str(indicators.get("structure", "UNKNOWN")), "quality": quality_score,
            "adx_state": context_state, "opposing_choch": opposing_choch}


def position_health_badge(health: dict) -> str:
    """Green for HEALTHY, orange for CAUTION, red for WEAK."""
    label = health["label"]
    icon = {"HEALTHY": "🟢", "CAUTION": "🟠", "WEAK": "🔴"}.get(label, "🔴")
    return f"{icon} {label} {health['score']}/100"


def position_monitor_text(symbol: str, position, mark_price: float, indicators: dict) -> str:
    """Build one-line, read-only Railway log snapshot; does not influence order management."""
    mark = float(mark_price or position.entry)
    long_side = position.direction == "LONG"
    sign = 1.0 if long_side else -1.0

    def distance(target: float, absolute: bool = False) -> str:
        raw = (float(target) - mark) * sign
        remaining = abs(raw) if absolute else max(0.0, raw)
        pct = remaining / max(abs(mark), 1e-12) * 100.0
        return "{:,.5f} ({:.2f}%)".format(remaining, pct)

    snap=getattr(position,"exchange_snapshot",{}) or {}
    if snap.get("mark") is not None:mark=snap["mark"]
    entry=position.actual_entry_price or position.entry if snap else position.entry
    unrealized = (mark-entry)*position.size if long_side else (entry-mark)*position.size
    if snap.get("unrealized") is not None:unrealized=snap["unrealized"]
    total_open_pnl = float(position.realized_pnl) + unrealized
    if position.style==SIMPLE_STYLE or getattr(position,"single_tp",False):
        health=position_health(position,indicators)
        return f"{position_health_badge(health)} [{symbol}] {'V9.3H-SK' if position.entry_build==BUILD_ID else 'LEGACY V9.3'} {position.direction} | Entry={position.entry:.6g} Mark={mark:.6g} SL={position.sl:.6g} TP={position.tp:.6g} | Gross floating ${unrealized:+.2f} | Held={duration(time.time()-position.opened_at)} | {', '.join(health['reasons'])}"
    tp1_state = "HIT · 50% BANKED" if position.tp1_hit else "WAITING"
    tp2_state = "HIT" if position.tp2_hit else ("WAITING TP1" if not position.tp1_hit else "WAITING")
    health = position_health(position, indicators or {})
    health_detail = ", ".join(health["reasons"])
    parts = [
        "{} [{}] POSITION MONITOR".format(position_health_badge(health), symbol),
        "{} {}".format(position.direction, position.style),
        "Entry={:,.5f}".format(position.entry),
        "Mark={:,.5f}".format(mark),
        "Remaining={:.6g}".format(position.size),
        "SL={:,.5f}".format(position.sl),
        "SL distance={}".format(distance(position.sl, absolute=True)),
        "SL LOCKED" if position.be_moved else "SL ACTIVE",
        "TP1={:,.5f}".format(position.tp1),
        "TP1 status={}".format(tp1_state),
        "To TP1={}".format(distance(position.tp1)),
        "TP2={:,.5f}".format(position.tp2),
        "TP2 status={}".format(tp2_state),
        "To TP2={}".format(distance(position.tp2)),
        "Unrealized PnL=$" + "{:+.2f}".format(unrealized),
        "Realized partial=$" + "{:+.2f}".format(position.realized_pnl),
        "Open trade PnL=$" + "{:+.2f}".format(total_open_pnl),
        "POSITION HEALTH={} {}/100".format(health["label"], health["score"]),
        "Health detail={}".format(health_detail),
        "1H={}".format(health["trend_bias"]),
        "M15={}".format(health["structure"]),
        "M5 quality={:.0f}/100".format(health["quality"]),
        "M15 context={}".format(health["adx_state"]),
        "Held={}".format(duration(time.time() - position.opened_at)),
    ]
    return " | ".join(parts)


def _trade_analytics(trades):
    """Rebuild round trips and keep gross metrics separate from fee-complete net metrics."""
    groups, pending = {}, {}
    seen_events = set()
    for event in sorted(trades, key=lambda item: float(item.get("timestamp", 0) or 0)):
        kind = str(event.get("event", "")).upper()
        if kind not in {"OPEN", "PARTIAL", "CLOSE"}: continue
        event_id=event.get("event_id")
        if event_id and event_id in seen_events: continue
        if event_id: seen_events.add(event_id)
        symbol, direction = str(event.get("symbol", "UNKNOWN")), str(event.get("direction", ""))
        entry = float(event.get("entry", 0) or 0); position_id = str(event.get("position_id") or "")
        if not position_id:
            key = (symbol, direction, round(entry, 10))
            if kind == "OPEN":
                position_id = "legacy:{}:{}:{}:{}".format(symbol, direction, entry, int(float(event.get("timestamp", 0) or 0) * 1000)); pending.setdefault(key, []).append(position_id)
            else:
                position_id = next((candidate for candidate in reversed(pending.get(key, [])) if not groups.get(candidate, {}).get("close")), "")
                if not position_id: position_id = "legacy-exit:{}:{}:{}:{}".format(symbol, direction, entry, int(float(event.get("timestamp", 0) or 0) * 1000))
        row = groups.setdefault(position_id, {"position_id": position_id, "symbol": symbol, "direction": direction, "entry": entry,
            "pnl": 0.0, "gross_pnl": 0.0, "fees_usdt": 0.0, "funding_usdt": 0.0, "accounting_version":"legacy", "has_open":False, "r": 0.0, "gross_r": 0.0,
            "fee_data_complete": bool(event.get("fee_data_complete", False)), "partials": [], "close": None,
            "entry_health_score": int(event.get("entry_health_score", 0) or 0),
            "mae_price": None, "mfe_price": None, "mae_r": None, "mfe_r": None})
        if kind == "OPEN": row["has_open"] = True
        if event.get("accounting_version"): row["accounting_version"] = event["accounting_version"]
        if event.get("entry_health_score"): row["entry_health_score"] = int(event.get("entry_health_score") or 0)
        if kind in {"PARTIAL", "CLOSE"}:
            row["fee_data_complete"] = bool(row["fee_data_complete"] and event.get("fee_data_complete", False))
            row["pnl"] += float(event.get("pnl", 0) or 0)
            row["gross_pnl"] += float(event.get("gross_pnl", event.get("pnl", 0)) or 0)
            row["fees_usdt"] += float(event.get("fees_usdt", 0) or 0)
            row["funding_usdt"] += float(event.get("funding_usdt", 0) or 0)
            row["r"] += float(event.get("net_r_multiple", event.get("r_multiple", 0)) or 0)
            row["gross_r"] += float(event.get("gross_r_multiple", event.get("r_multiple", 0)) or 0)
        if kind == "PARTIAL": row["partials"].append(event)
        elif kind == "CLOSE":
            row["close"] = event
            for field in ("mae_price", "mfe_price", "mae_r", "mfe_r"):
                if event.get(field) is not None: row[field] = float(event.get(field) or 0)
            if event.get("entry_health_score"): row["entry_health_score"] = int(event.get("entry_health_score") or 0)
    rows = [row for row in groups.values() if row.get("close")]
    for row in rows:
        verified=row["close"].get("exchange_round_trip")
        if verified:
            ir=float(row["close"].get("initial_risk_usdt") or 0)
            row.update(pnl=float(verified["net_pnl"]),gross_pnl=float(verified["gross_pnl"]),
                       fees_usdt=float(verified["fees_usdt"]),funding_usdt=float(verified["funding_usdt"]),
                       accounting_version="live_verified",fee_data_complete=True)
            row["r"]=row["pnl"]/ir if ir else 0.0
            row["gross_r"]=row["gross_pnl"]/ir if ir else 0.0
        complete=row["accounting_version"] in {"live_verified","paper_v9"} and row["fee_data_complete"] and (row["has_open"] or verified)
        row["net_pnl"]=row["pnl"] if complete else None
        row["net_r"]=row["r"] if complete else None
        row["fee_data_complete"]=bool(complete)
    return rows


def _performance_metrics(rows):
    pnls = [float(row.get("gross_pnl", row.get("pnl", 0)) or 0) for row in rows]
    wins = [v for v in pnls if v > 0]; losses = [v for v in pnls if v < 0]
    gross_profit, gross_loss = sum(wins), abs(sum(losses))
    gross_pf = gross_profit / gross_loss if gross_loss else (float("inf") if gross_profit else 0.0)
    net_rows = [row for row in rows if row.get("fee_data_complete") and row.get("net_pnl") is not None]
    net_pnls = [float(row["net_pnl"]) for row in net_rows]
    net_wins = [v for v in net_pnls if v > 0]; net_losses = [v for v in net_pnls if v < 0]
    net_gp, net_gl = sum(net_wins), abs(sum(net_losses))
    net_pf = net_gp / net_gl if net_gl else (float("inf") if net_gp else 0.0)
    return {"trades": len(rows), "wins": len(wins), "losses": len(losses),
        "win_rate": 100.0 * len(wins) / len(rows) if rows else 0.0,
        "avg_win": sum(wins) / len(wins) if wins else 0.0,
        "avg_loss": sum(losses) / len(losses) if losses else 0.0,
        "profit_factor": gross_pf, "expectancy_r": sum(float(row.get("gross_r", 0) or 0) for row in rows) / len(rows) if rows else 0.0,
        "gross_pnl": sum(pnls), "net_trades": len(net_rows),
        "net_profit_factor": net_pf,
        "net_expectancy_r": sum(float(row["net_r"]) for row in net_rows) / len(net_rows) if net_rows else None,
        "net_pnl": sum(net_pnls) if net_rows else None}


def _format_pf(value): return "∞" if value == float("inf") else "{:.2f}".format(value)
def _exit_bucket(reason):
    reason = str(reason or "").upper()
    if reason.startswith("AEGIS_"): return "AEGIS EXIT"
    if reason == "TP2": return "TP2"
    if reason in {"TP1_EXCHANGE_FULL", "TP1"}: return "TP1"
    if reason in {"SL", "LOCKED_SL"}: return "SL"
    if reason in {"RUNNER_M15_CHOCH", "RUNNER_STRUCTURE_EXIT", "RUNNER_M5_OPPOSITE_DISTRIBUTION"}: return "RUNNER EXIT"
    if reason.startswith("EXCHANGE_"): return "EXCHANGE"
    return reason or "OTHER"
def _performance_report(rows, heading):
    m = _performance_metrics(rows)
    net_line = ("Net PF: {} · Net Expectancy: {:+.3f}R · Net PnL: ${:+.2f} · Fee-complete: {}".format(
        _format_pf(m["net_profit_factor"]), m["net_expectancy_r"], m["net_pnl"], m["net_trades"])
        if m["net_trades"] else "Net metrics: N/A · no complete exchange entry/exit fee records")
    return [heading, "Closed trades: {} · Gross win rate: {:.1f}%".format(m["trades"], m["win_rate"]),
        "Gross Avg Win: $" + "{:+.2f}".format(m["avg_win"]) + " · Gross Avg Loss: $" + "{:+.2f}".format(m["avg_loss"]),
        "Gross PF: {} · Gross Expectancy: {:+.3f}R · Gross PnL: ${:+.2f}".format(_format_pf(m["profit_factor"]), m["expectancy_r"], m["gross_pnl"]),
        net_line]
def stats_text(trades, bots, prices, paper: bool, margin: float, stats_started_at: float, paper_account: dict | None = None) -> str:
    profile=v92.active_profile()
    closed = [t for t in trades if t.get("event") == "CLOSE"]
    partials = [t for t in trades if t.get("event") == "PARTIAL"]
    rows=sorted(_trade_analytics(trades),key=lambda row:float(row["close"].get("timestamp",0)))
    eligible=[row for row in rows if paper or row.get("accounting_version")=="live_verified"]
    wins=[row for row in eligible if row["pnl"]>1e-9]
    losses=[row for row in eligible if row["pnl"]< -1e-9]
    breakeven=len(eligible)-len(wins)-len(losses)
    net=sum(row["pnl"] for row in eligible)
    metrics=_performance_metrics(eligible)
    started = datetime.fromtimestamp(stats_started_at, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines = [
        "📊 Adaptive SMC MTF V9.2 · AEGIS · Accounting Stats", "",
        f"Mode: {'PAPER' if paper else 'LIVE'}",
        "Pipeline: 1H Trend → M15 Structure → M5 AMD + Momentum + IFVG/BOS/Pullback",
        "Signals: CLOSED candles only · M5 entry cadence",
        "1H: WMA10/20 + RSI14/SMARSI14 (LONG: WMA10>WMA20, close>WMA10, RSI>SMARSI | SHORT: WMA10<WMA20, close<WMA10, RSI<SMARSI)",
        "M15: HH/HL · LH/LL · BOS/CHOCH",
        f"Profile: {profile.name} · {'cost-aware PAPER' if paper else 'exchange verified LIVE'}",
        f"M5: sweep/MSS + zone rejection; fresh={profile.fresh_trigger} | AMD veto={profile.amd_guard}",
        f"Net RR ≥{profile.min_net_rr if paper else .70:g} | No-Chase {profile.chase_atr or 'not gated'} ATR",
        (f"Risk: TP1 {profile.tp1_r:g}R 50% → cost-aware lock · TP2 {profile.tp2_r:g}R" if paper else "New LIVE positions: TP 1.15–1.35R gross · close 100%"),
        ("Early runner exit: M15 CHOCH or opposite M5 distribution after TP1" if paper else "Legacy positions retain their targets; Council/AEGIS defense remains."),
        f"Stats since: {started}", "",
        f"OPEN POSITIONS ({sum(int(bot.position_open) for bot in bots.values())})",
        "――――――――――――――――",
    ]

    if not paper:
        lines=["📊 Adaptive V11.1 · Bitget · Council LIVE · AEGIS",
               "Closed M5 · 3/5 independent · E3 reversal · 2 losses/engine → 4h vote only",
               "TP 1.15–1.35R gross · 100% | Net RR ≥0.70 | Risk cap $1–2",
               f"Stats since: {started}", "", *lines[-2:]]
    count = 0
    floating = 0.0
    used_margin=0.0
    unallocated_fees=0.0
    for symbol, bot in bots.items():
        p = bot.position
        if not p:
            continue
        count += 1
        current = float(prices.get(symbol, p.entry))
        actual_entry=getattr(p,"actual_entry_price",0) or p.entry
        pnl=(current-actual_entry)*p.size if p.direction=="LONG" else (actual_entry-current)*p.size
        snap=p.exchange_snapshot if not paper else {}
        if snap.get("mark") is not None:current=snap["mark"]
        if snap.get("unrealized") is not None:pnl=snap["unrealized"]
        floating+=pnl
        used_margin+=snap["margin"] if snap.get("margin") is not None else actual_entry*p.size/max(float(getattr(bot,"leverage",20)),1)
        unallocated_fees+=float(getattr(p,"entry_fee_remaining_usdt",0) or 0)
        lines += [
            f"{'🟢' if p.direction == 'LONG' else '🔴'} {symbol.split('/')[0]} {p.v92_profile or ('LEGACY ' + p.style)} {p.direction}",
            f"Entry : {actual_entry:,.4f}",
            f"Now   : {current:,.4f}",
            f"PnL   : ${pnl:+.2f}",
            *(([f"Exchange: {snap.get('margin_mode') or 'N/A'} {snap.get('leverage') or 'N/A'}x | Margin {snap.get('margin') if snap.get('margin') is not None else 'N/A'} USDT",
                f"Exchange fee: {snap.get('fees') if snap.get('fees') is not None else 'N/A'} | Funding: {snap.get('funding') if snap.get('funding') is not None else 'N/A'} USDT",
                f"Fill history: {'VERIFIED' if p.entry_fill_verified else 'PENDING'}"] if not paper else [])),
            f"SL    : {p.sl:,.4f}{' (LOCK)' if p.be_moved else ''}",
            *([f"TP    : {p.tp:,.4f} (100%)"] if getattr(p,"single_tp",False) or p.style==SIMPLE_STYLE else [f"TP1   : {p.tp1:,.4f} {'✅' if p.tp1_hit else ''}",f"TP2   : {p.tp2:,.4f} {'✅' if p.tp2_hit else ''}"]),
            f"1H/M15/M5: {p.tss_bias or '-'} / {p.structure or '-'} / {p.amd_phase or '-'}",
            f"IFVG  : {p.ifvg_low:,.4f} – {p.ifvg_high:,.4f}",
            f"Held  : {duration(time.time() - p.opened_at)}", "",
        ]

    if not count:
        lines += ["No open positions", ""]

    wr = 100 * len(wins) / len(eligible) if eligible else 0.0
    if paper:
        account = paper_account or {}
        starting_balance = float(account.get("starting_balance", 1000.0) or 1000.0)
        realized_balance_pnl = float(account.get("realized_pnl", 0.0) or 0.0)
        equity = starting_balance + realized_balance_pnl + floating - unallocated_fees
        available_balance = equity - used_margin
        roi = ((equity - starting_balance) / starting_balance * 100.0) if starting_balance else 0.0
        lines += [
            "ACCOUNT BALANCE — PAPER", "――――――――――――――――",
            f"Starting Balance : ${starting_balance:,.2f}",
            f"Current Equity   : ${equity:,.2f}",
            f"Available Balance: ${available_balance:,.2f}",
            f"Used Margin      : ${used_margin:,.2f}",
            f"Realized PnL     : ${realized_balance_pnl:+.2f}",
            f"Unrealized PnL   : ${floating:+.2f}",
            f"ROI              : {roi:+.2f}%", "",
        ]
    else:
        lines += [
            "ACCOUNT BALANCE — LIVE",
            "Exchange equity: N/A (not queried by /stats)",
            "Exchange available balance: N/A", "",
        ]

    if not paper:
        opens={t["position_id"]:t for t in trades if t.get("event")=="OPEN" and t.get("position_id")}
        def origin(row):
            return opens.get(row["position_id"],{}).get("council_origin") or row["close"].get("council_origin") or "UNKNOWN"
        lines+=["VERIFIED RESULTS · BY ENTRY VERSION"]
        def policy(row):
            opened=opens.get(row["position_id"],{})
            version=(opened.get("decision_context") or {}).get("policy")
            if version in ("V11","V11.1"):return version
            if (opened.get("decision_context") or {}).get("policy")=="V10.1":return "V10.1"
            ts=float(row["close"].get("opened_at") or opened.get("timestamp") or 0)
            # First V10 LIVE activation, 2026-12-31 01:47:03 UTC.
            return "V10" if ts>=1798681623 else "Pre-V10" if ts else "Unknown"
        for label in ("Pre-V10","V10","V10.1","V11","V11.1","Unknown"):
            cohort=[r for r in eligible if policy(r)==label]
            if label=="Unknown" and not cohort:continue
            lines.append(f"{label} · {len(cohort)} closed · net ${sum(r['pnl'] for r in cohort):+.2f}")
        lines+=["","EXPOSURE",f"Margin used ~${used_margin:.2f} · Floating ${floating:+.2f}","",
                f"OVERALL · {len(eligible)} verified ({len(wins)}W / {len(losses)}L / {breakeven}BE) · pending {len(rows)-len(eligible)}",
                f"Win rate {wr:.1f}% · Net ${net:+.2f}" if eligible else "No verified closes",
                f"Gross ${sum(r['gross_pnl'] for r in eligible):+.2f} · Fees ${sum(r['fees_usdt'] for r in eligible):.4f} · Funding ${sum(r['funding_usdt'] for r in eligible):+.4f}",
                f"Net PF {_format_pf(metrics['net_profit_factor'])} · Expectancy {metrics['net_expectancy_r']:+.3f}R" if metrics["net_trades"] else "Net PF N/A",
                "", "BY ENGINE · verified"]
        for name in sorted({origin(r) for r in eligible}):
            group=[r for r in eligible if origin(r)==name]
            lines.append(f"{name} · {len(group)} closed · {sum(r['pnl']>1e-9 for r in group)}W · ${sum(r['pnl'] for r in group):+.2f}")
        from collections import Counter
        reasons=Counter(r["close"].get("reason") or "UNKNOWN" for r in eligible)
        lines+=["","EXIT REASONS · verified"]+[f"{k} × {v}" for k,v in reasons.items()]
        if reasons["EXCHANGE_CLOSED"]:lines.append("EXCHANGE_CLOSED = ปิดที่ตลาด ยังไม่ยืนยันว่า SL หรือ TP")
    else:
        current_rows=[r for r in eligible if r.get("close",{}).get("v92_profile")]
        current_metrics=_performance_metrics(current_rows)
        current_wins=sum(float(r["pnl"])>0 for r in current_rows)
        lines += ["V9.2 CLOSED ROUND TRIPS", "――――――――――――――――",
                  f"Trades: {len(current_rows)} | Net wins: {current_wins}/{len(current_rows)}",
                  f"Net PnL: ${sum(float(r['pnl']) for r in current_rows):+.2f}",
                  f"Net PF: {_format_pf(current_metrics['net_profit_factor'])}" if current_metrics["net_trades"] else "Net PF: N/A",""]
        lines += [
            "EXPOSURE", "――――――――――――――――",
            f"Margin Target : ${count * margin:.2f}",
            f"Floating PnL  : ${floating:+.2f}", "",
            "OVERALL (includes legacy)", "――――――――――――――――",
            f"Trades   : {len(eligible)} ({len(wins)}W / {len(losses)}L / {breakeven}BE)",
            f"Pending/Unverified LIVE: {len(rows)-len(eligible)}",
            f"Win rate : {wr:.0f}%",
            f"TP1 hit  : {sum(t.get('reason') == 'TP1' for t in partials) + sum(t.get('reason') == 'TP1_EXCHANGE_FULL' for t in closed)}",
            f"TP2 hit  : {sum(t.get('reason') == 'TP2' for t in closed)}",
            f"Single TP exits: {sum(t.get('reason') == 'TP' for t in closed)}",
            f"SL hit   : {sum(t.get('reason') == 'SL' for t in closed)}",
            f"Locked SL: {sum(t.get('reason') == 'LOCKED_SL' for t in closed)}",
            f"M15 CHOCH runner exits: {sum(t.get('reason') in {'RUNNER_M15_CHOCH', 'RUNNER_STRUCTURE_EXIT'} for t in closed)}",
            f"M5 opposite-distribution exits: {sum(t.get('reason') == 'RUNNER_M5_OPPOSITE_DISTRIBUTION' for t in closed)}",
            f"SMC runner exits total: {sum(t.get('reason') in {'RUNNER_M15_CHOCH', 'RUNNER_STRUCTURE_EXIT', 'RUNNER_M5_OPPOSITE_DISTRIBUTION'} for t in closed)}",
            f"AEGIS exits: {sum(str(t.get('reason','')).startswith('AEGIS_') for t in closed)}",
            f"Exchange reconciles: {sum(str(t.get('reason','')).startswith('EXCHANGE_') for t in closed)}",
            f"Completed Position PnL (legacy mixed): ${net:+.2f}",
            f"Gross PnL: ${metrics['gross_pnl']:+.2f}",
            f"Net PnL (cost-complete subset): ${metrics['net_pnl']:+.2f}" if metrics["net_pnl"] is not None else "Net PnL (cost-complete): N/A",
            f"Fees (closed): ${sum(row['fees_usdt'] for row in eligible):.4f} | Funding: ${sum(row['funding_usdt'] for row in eligible):+.4f}",
            f"Gross PF: {_format_pf(metrics['profit_factor'])} | Gross expectancy: {metrics['expectancy_r']:+.3f}R",
            f"Net PF: {_format_pf(metrics['net_profit_factor'])} | Net expectancy: {metrics['net_expectancy_r']:+.3f}R" if metrics["net_trades"] else "Net PF/expectancy: N/A",
            f"Legacy/unknown: {sum(row['accounting_version']=='legacy' for row in rows)} | Paper model: {sum(row['accounting_version']=='paper_v9' for row in rows)}",
            "Paper costs are estimates; legacy records retained.", "",
            "BY STRATEGY", "――――――――――――――――",
        ]
    
        current=[row for row in eligible if row["close"].get("style") in {"SMC_MTF_V1","SMC_MTF_V2"}]
        current_wr=100*sum(row["pnl"]>1e-9 for row in current)/len(current) if current else 0.0
        lines.append(f"SMC_MTF_V2 {len(current)} closes · {current_wr:.0f}%WR · ${sum(row['pnl'] for row in current):+.2f}")
    if rows:
        lines += ["", "LAST 5 COMPLETED POSITIONS", "――――――――――――――――"]
        for idx,row in enumerate(reversed(rows[-5:]),1):
            trade=row["close"]; pnl=row["pnl"]
            label="PENDING" if not paper and row["accounting_version"]!="live_verified" else ("✅" if pnl>1e-9 else "❌" if pnl < -1e-9 else "➖")
            amount="N/A" if label=="PENDING" else f"${pnl:+.2f}"
            lines.append(f"{idx}. {label} {row['symbol'].split('/')[0]} {row['direction']} {amount} — {trade.get('reason','')}")
    return "\n".join(lines)


def reporting_trades(trades,started_at):
    # Keep full source ledger for exposure/daily-risk/account reconciliation.
    # Include all legs of a round trip closed since the new baseline.
    completed={e.get("position_id") for e in trades if e.get("event")=="CLOSE" and float(e.get("timestamp",0))>=started_at and e.get("position_id")}
    return [e for e in trades if float(e.get("timestamp",0))>=started_at or e.get("position_id") in completed]

def reset_stats_metadata(metadata,path,now,request_id=None):
    if request_id and metadata.get("last_reset_request")==request_id:return False
    updated=dict(metadata,started_at=float(now))
    if request_id:updated["last_reset_request"]=request_id
    save_json(path,updated);metadata.update(updated)
    return True

def simple_stats_text(trades,bots,prices,account,started_at=None):
    rows=sorted(_trade_analytics(trades),key=lambda r:float(r["close"].get("timestamp",0)))
    active=env_bool("COUNCIL_ACTIVE_PAPER",True)
    current=[r for r in rows if r["close"].get("council_origin")] if active else [r for r in rows if r["close"].get("entry_build")==BUILD_ID]
    legacy=[r for r in rows if r not in current]
    lines=["📊 ADAPTIVE COUNCIL — PAPER" if active else "📊 ADAPTIVE V9.3H-SK — PAPER",
           "V9.3H-SK + V9.3S + V8.4 | 2/3 | AEGIS separate" if active else "BTC Simple | SOL/XAU SK | CL Strict",
           "Risk caps by issuing engine; shared account",f"Stats since: {datetime.fromtimestamp(started_at,timezone.utc):%Y-%m-%d %H:%M UTC}" if started_at is not None else "Stats: ledger period","","📌 OPEN POSITIONS"]
    floating=used=0.
    for symbol,bot in bots.items():
        p=bot.position
        if not p:continue
        mark=float(prices.get(symbol,p.entry));sg=1 if p.direction=="LONG" else -1
        est=sg*(mark-(p.actual_entry_price or p.entry))*p.size-p.entry_fee_remaining_usdt-mark*p.size*(p.paper_fee_rate+p.paper_slippage)
        if bot.is_simple or p.entry_build in {BUILD_ID,PREVIOUS_BUILD}:est+=p.funding_total
        floating+=est;used+=p.entry*p.size/max(1,bot.leverage)
        levels=f"TP {p.tp:.6g}" if bot.is_simple or getattr(p,"single_tp",False) else f"TP1 {p.tp1:.6g} | TP2 {p.tp2:.6g}"
        origin=getattr(p,"council_origin","") or ('V9.3H-SK' if p.entry_build==BUILD_ID else 'LEGACY')
        lines.extend([f"{'🟢' if sg==1 else '🔴'} {symbol} {p.direction} {origin} · {'SIMPLE' if bot.is_simple else 'SK' if bot.is_sk else 'SMC'}",
                      f"Entry {p.entry:.6g} | Now {mark:.6g} | Net est. ${est:+.2f}",f"SL {p.sl:.6g} | {levels} | Held {duration(time.time()-p.opened_at)}"])
    if not any(b.position for b in bots.values()):lines.append("None")
    start=float(account.get("starting_balance",1000.));realized=float(account.get("realized_pnl",0.));eq=start+realized+floating
    wins=sum(r["pnl"]>0 for r in current);losses=sum(r["pnl"]<0 for r in current)
    win_cash=sum(max(0.,r["pnl"]) for r in current);loss_cash=-sum(min(0.,r["pnl"]) for r in current)
    pf=f"{win_cash/loss_cash:.2f}" if loss_cash else "∞" if wins else "N/A"
    wr=f"{100*wins/len(current):.1f}%" if current else "N/A"
    lines.extend(["","💰 ACCOUNT — PAPER (all versions)",f"Starting balance: ${start:.2f}",f"Equity: ${eq:.2f} | Available: ${eq-used:.2f}",f"Realized: ${realized:+.2f} | Floating est.: ${floating:+.2f}","",
                  "📈 ADAPTIVE CLOSED ROUND TRIPS",f"Trades: {len(current)} ({wins}W / {losses}L / {len(current)-wins-losses}BE)",f"WR {wr} | Net PF {pf} | Net PnL ${sum(r['pnl'] for r in current):+.2f}",
                  f"Total R {sum(r['r'] for r in current):+.2f} | TP {sum(r['close'].get('reason') in ('TP','TP2') for r in current)} | SL {sum(r['close'].get('reason')=='SL' for r in current)}",
                  "","🌐 BY SYMBOL"])
    for symbol in bots:
        rs=[r for r in current if r["symbol"]==symbol]
        lines.append(f"{symbol.split('/')[0]}: {len(rs)} closes | ${sum(r['pnl'] for r in rs):+.2f}")
    if active or any(r["close"].get("council_origin") for r in current):
        lines+=["","🗳 BY COUNCIL ORIGIN"]
        for v in council_policy.VERSIONS:
            rr=[r for r in current if r["close"].get("council_origin")==v]
            lines.append(f"{v}: {len(rr)} closes | WR {100*sum(r['pnl']>0 for r in rr)/len(rr):.1f}% | USDT {sum(r['pnl'] for r in rr):+.2f}" if rr else f"{v}: 0 closes")
    lines.extend(["",f"Legacy retained: {len(legacy)} closes | ${sum(r['pnl'] for r in legacy):+.2f}","","📝 LAST 5 ADAPTIVE CLOSES"])
    lines.extend(f"{r['symbol']} {r['direction']} ${r['pnl']:+.2f} | {r['close'].get('reason')}" for r in current[-5:])
    if not current:lines.append("None")
    lines.append("Paper fees/slippage/funding estimated. Earlier account epochs are archived separately.")
    return "\n".join(lines)


def signal_entry_text(order_type: str, payload: dict, paper: bool) -> str:
    """Entry notification only: distinguish executed PAPER fill from watch."""
    caption = trade_text(order_type, payload, paper)
    try:
        actual = float(payload.get("actual_entry_price", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        actual = 0.
    if paper and math.isfinite(actual) and actual > 0:
        return f"📈 SIGNAL ENTRY — PAPER FILL\n{caption}\nSimulated fill {actual:.6g} (entry reference shown above)."
    return f"📈 SIGNAL ENTRY — {'PAPER accepted' if paper else 'LIVE FILL'}\n{caption}"


def chart(candles, payload: dict, path: str) -> bool:
    """M5 entry chart for Telegram. EMA20 is visual context only."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except Exception as error:
        logger.error("Chart unavailable: %s", error)
        return False

    rows = list(candles[-120:])
    if len(rows) < 50:
        return False
    opens = [field(r, "open", 1) for r in rows]
    highs = [field(r, "high", 2) for r in rows]
    lows = [field(r, "low", 3) for r in rows]
    closes = [field(r, "close", 4) for r in rows]
    volumes = [field(r, "volume", 5) for r in rows]
    e20 = ema(closes, 20)

    fig, (axis, volume_axis) = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [4, 1]}
    )
    for idx, (o, h, l, c, v) in enumerate(zip(opens, highs, lows, closes, volumes)):
        color = "#26a69a" if c >= o else "#ef5350"
        axis.vlines(idx, l, h, color=color, linewidth=1)
        axis.add_patch(Rectangle(
            (idx - 0.3, min(o, c)), 0.6,
            max(abs(c - o), max(c, 1) * 1e-6),
            facecolor=color, edgecolor=color,
        ))
        volume_axis.bar(idx, v, width=0.7, color=color)

    axis.plot(e20, label="M5 EMA20 (visual)", linewidth=1.2)
    levels = (
        ("entry", "ENTRY REF"), ("sl", "SL"), ("tp1", "TP1"), ("tp2", "TP2"),
        ("ifvg_low", "ENTRY ZONE LOW"), ("ifvg_high", "ENTRY ZONE HIGH"),
        ("manipulation_low", "M5 MANIP LOW"), ("manipulation_high", "M5 MANIP HIGH"),
    )
    if payload.get("style")==SIMPLE_STYLE or payload.get("single_tp"):levels=(("entry","ENTRY REF"),("sl","SL"),("tp","TP"))
    for key, label in levels:
        value = float(payload.get(key, 0) or 0)
        if value:
            axis.axhline(value, linestyle="--", linewidth=1.0, label=f"{label} {value:,.4f}")
    fill_label="LIVE FILL" if str(payload.get("accounting_version","")).startswith("live") else "PAPER FILL"
    reference = float(payload.get("entry", 0))
    actual = float(payload.get("actual_entry_price", 0) or 0)
    has_fill = bool(math.isfinite(actual) and actual > 0)
    entry = actual if has_fill else reference
    if has_fill and actual != reference:
        axis.axhline(actual, color="#f0b90b", linestyle="-", linewidth=1.2,
                     label=f"{fill_label} {actual:,.4f}")
    if entry > 0:
        axis.scatter(
            len(rows) - 1, entry,
            marker="^" if payload.get("direction") == "LONG" else "v",
            s=120, zorder=6, label=fill_label if has_fill else "ENTRY REF",
        )
    axis.legend(loc="best", fontsize=7)
    axis.grid(alpha=0.2)
    volume_axis.grid(alpha=0.15)
    axis.set_title(
        f"{payload.get('signal_label') or (str(payload.get('symbol'))+' '+str(payload.get('direction'))+' | Adaptive SMC V9.2')} | "
        f"1H {payload.get('tss_bias')} · M15 {payload.get('structure')}+AMD · M5 {payload.get('amd_phase')}"
    )
    if payload.get("style")==SK_STYLE:axis.set_title(f"{payload.get('symbol')} {payload.get('direction')} | V9.3H-SK H1 {fill_label}")
    if payload.get("style")==SIMPLE_STYLE:axis.set_title(f"{payload.get('symbol')} {payload.get('direction')} | Adaptive V9.3H-SK BTC Simple {fill_label}")
    axis.set_title("SIGNAL ENTRY | "+(fill_label+" | " if has_fill else "")+axis.get_title())
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return os.path.exists(path) and os.path.getsize(path) > 0


# User-confirmed account mapping; never infer bot identity from API response order.
BITGET_SUBACCOUNT_NAMES = {
    "4386632097": "Sentinel Multi-Strategy",
    "7339173473": "EMA Hybrid",
}


def bitget_subaccount_label(uid: str) -> str:
    return f"{BITGET_SUBACCOUNT_NAMES.get(uid, 'Unmapped Sub-account')} (UID {uid})"


def format_bitget_balance(balance: dict, paper: bool, sub_response: dict | None = None, spot_response: dict | None = None, overview_response: dict | None = None) -> str:
    """Read-only wallet valuations (main account) and separate bot capital."""
    from decimal import Decimal, InvalidOperation

    def number(*values):
        for value in values:
            try:
                result = Decimal(str(value))
                if result.is_finite():
                    return result
            except (InvalidOperation, ValueError, TypeError):
                pass
        return None

    def money(value):
        if value is None:
            return "N/A"
        # Do not round a nonzero balance down to an apparent zero.
        if value != 0 and abs(value) < Decimal("0.005"):
            return f"{value:,.8f} USDT"
        return f"{value:,.2f} USDT"

    def unique_asset(rows, field):
        matches = [row for row in rows if isinstance(row, dict) and str(row.get(field, "")).upper() == "USDT"] if isinstance(rows, list) else []
        return matches[0] if len(matches) == 1 else {}

    def response_rows(response):
        return response["data"] if isinstance(response, dict) and str(response.get("code")) == "00000" and isinstance(response.get("data"), list) else None

    info = balance.get("info")
    data = info.get("data", info) if isinstance(info, dict) else info
    raw = unique_asset(data if isinstance(data, list) else [data], "marginCoin")
    usdt = balance.get("USDT")
    usdt = usdt if isinstance(usdt, dict) else {}
    main_equity = number(raw.get("accountEquity"), raw.get("usdtEquity"))
    main_available = number(raw.get("available"), usdt.get("free"))

    # Account-level valuations include other coins, not only available USDT.
    # Keep them separate from bot equity to avoid double-counting Main Futures.
    wallet_types = (("spot", "Spot"), ("futures", "Futures"), ("margin", "Margin"),
                    ("earn", "Earn"), ("funding", "Funding"), ("bots", "Bots"))
    overview_rows = response_rows(overview_response)
    wallet_values = {}
    for kind, label in wallet_types:
        matches = [row for row in overview_rows if isinstance(row, dict) and str(row.get("accountType", "")).lower() == kind] if overview_rows is not None else []
        wallet_values[kind] = number(matches[0].get("usdtBalance")) if len(matches) == 1 else None
    known_types = {kind for kind, _ in wallet_types}
    complete = (overview_rows is not None and all(isinstance(row, dict) and str(row.get("accountType", "")).lower() in known_types for row in overview_rows)
                and all(value is not None for value in wallet_values.values()))
    overview_total = sum(wallet_values.values(), Decimal(0)) if complete else None

    lines = [
        "💰 BITGET — REAL BALANCE",
        f"Bot mode: {'PAPER' if paper else 'LIVE'} · Read-only",
        "",
        "🏦 MAIN ACCOUNT · WALLET VALUES",
        f"Overview: {money(overview_total)}",
        *[f"{label}: {money(wallet_values[kind])}" for kind, label in wallet_types],
        "",
        "📈 BOTS · USDT-M FUTURES",
        f"Adaptive Trading: {money(main_equity)}",
        f"  Available: {money(main_available)}",
    ]
    equity_values = [main_equity]
    available_values = [main_available]
    accounts = response_rows(sub_response)
    for uid, name in BITGET_SUBACCOUNT_NAMES.items():
        matches = [row for row in accounts if isinstance(row, dict) and str(row.get("userId") or "") == uid] if accounts is not None else []
        item = unique_asset(matches[0].get("assetList"), "marginCoin") if len(matches) == 1 else {}
        equity = number(item.get("accountEquity"), item.get("equity"), item.get("usdtEquity"))
        available = number(item.get("available"))
        equity_values.append(equity)
        available_values.append(available)
        lines += [f"{name}: {money(equity)}", f"  Available: {money(available)}"]

    spot = unique_asset(response_rows(spot_response), "coin")
    spot_available = number(spot.get("available"))
    if spot_available is not None and spot_available < 0:
        spot_available = None

    def confirmed_sum(values):
        return sum(values, Decimal(0)) if all(v is not None for v in values) else None

    futures_equity = confirmed_sum(equity_values)
    futures_available = confirmed_sum(available_values)
    tracked_total = confirmed_sum([futures_equity, spot_available])
    lines += [
        "",
        f"Spot USDT available: {money(spot_available)}",
        f"Total bot Futures equity: {money(futures_equity)}",
        f"Total bot Futures available: {money(futures_available)}",
        "Overview = Main only; bot balances shown separately.",
    ]
    if tracked_total is None or overview_total is None:
        lines.append("N/A = incomplete API data")
    lines += ["", f"Updated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC"]
    return "\n".join(lines)


def format_bitget_rebalance(balance: dict, sub_response, spot_response, paper: bool) -> str:
    """Read-only treasury budget review. Never treats floating PnL as profit or moves funds."""
    from decimal import Decimal, InvalidOperation

    def num(*items):
        for item in items:
            try:
                value = Decimal(str(item))
                if value.is_finite():
                    return value
            except (InvalidOperation, TypeError, ValueError):
                pass
        return None

    def money(value):
        return "N/A" if value is None else f"{value:,.2f} USDT"

    def rows(response):
        return response["data"] if isinstance(response, dict) and str(response.get("code")) == "00000" and isinstance(response.get("data"), list) else None

    def unique_asset(items, field):
        matches = [r for r in items if isinstance(r, dict) and str(r.get(field, "")).upper() == "USDT"] if isinstance(items, list) else []
        return matches[0] if len(matches) == 1 else {}

    def pnl(item):
        value = num(item.get("unrealizedPL"), item.get("unrealizedPnl"))
        if value is None:
            cross, isolated = num(item.get("crossedUnrealizedPL")), num(item.get("isolatedUnrealizedPL"))
            if cross is not None and isolated is not None:
                value = cross + isolated
        return value

    target, low, high = Decimal(200), Decimal(180), Decimal(220)
    main_target, reserve_floor = Decimal(200), Decimal(100)
    info = balance.get("info")
    data = info.get("data", info) if isinstance(info, dict) else info
    main = unique_asset(data if isinstance(data, list) else [data], "marginCoin")
    main_equity = num(main.get("accountEquity"), main.get("equity"), main.get("usdtEquity"))
    spot_usdt = unique_asset(rows(spot_response), "coin")
    reserve = num(spot_usdt.get("available"))
    main_available = num(main.get("available"))
    budget = max(Decimal(0), reserve - reserve_floor) if reserve is not None and reserve >= 0 else None
    lines = [
        "⚖️ ADAPTIVE TREASURY V1.2 — REBALANCE REVIEW",
        "READ-ONLY · no transfers or trading changes",
        f"Bot mode: {'PAPER' if paper else 'LIVE'}",
        "All three Futures accounts: 200 each | Low alert: 180 | Excess review: 220 USDT",
        "Main Spot reserve: flexible, no upper cap | Low reserve alert: below 100 USDT",
        "Starting allocation only: 750 USDT (Spot starting reserve 150 USDT)",
        "",
        "Adaptive Trading — MAIN ACCOUNT",
        f"Main Futures equity: {money(main_equity)} / 200",
        f"Main Futures available: {money(main_available)}",
        f"Main Spot available: {money(reserve)}",
        "Reserve status: " + ("UNKNOWN — review manually" if budget is None else "LOW — below 100 USDT" if reserve < reserve_floor else "OK — flexible reserve, no upper cap"),
        f"Spot above reserve floor: {money(budget)}",
        "Spot above floor is not an approved transfer amount.",
    ]
    main_gap = None
    if main_equity is None:
        lines.append("MAIN CAPITAL UNAVAILABLE — manual review.")
    elif main_equity <= low:
        main_gap = main_target - main_equity
        lines.append(f"MAIN LOW CAPITAL — gap to target: {money(main_gap)}")
    else:
        main_gap = Decimal(0)
        if main_equity >= high:
            lines.append(f"MAIN CAPITAL EXCESS vs target: {money(main_equity-main_target)}; manual review.")
        else:
            lines.append("MAIN WITHIN REVIEW BAND")
    accounts = rows(sub_response)
    if accounts is None:
        lines += ["", "Sub-account API unavailable — no consolidated plan."]
        return "\n".join(lines)
    seen = set()
    gaps = []
    valid = True
    for account in accounts:
        if not isinstance(account, dict):
            valid = False
            continue
        uid = str(account.get("userId") or "")
        if not uid.isdigit() or uid in seen:
            valid = False
            continue
        seen.add(uid)
        item = unique_asset(account.get("assetList"), "marginCoin")
        equity = num(item.get("accountEquity"), item.get("equity"), item.get("usdtEquity"))
        available = num(item.get("available"))
        transferable = num(item.get("maxTransferOut"))
        unrealized = pnl(item)
        locked = num(item.get("locked"))
        cross = num(item.get("crossedMargin"))
        isolated = num(item.get("isolatedMargin"))
        # Missing fields are not evidence of a flat account.
        flat_indicators = all(v == 0 for v in (unrealized, locked, cross, isolated))
        lines += ["", bitget_subaccount_label(uid), f"Equity: {money(equity)} | Available: {money(available)}",
                  f"Unrealized PnL: {money(unrealized)} | Max transfer-out: {money(transferable)}"]
        if uid not in BITGET_SUBACCOUNT_NAMES:
            valid = False
            lines.append("UNMAPPED — no rebalance target assigned; confirm account identity.")
        elif equity is None:
            valid = False
            lines.append("UNAVAILABLE — review account manually.")
        elif equity <= low:
            gap = target - equity
            gaps.append(gap)
            lines.append(f"LOW CAPITAL — gap to target: {money(gap)}")
            lines.append("Review loss history and margin risk first; no automatic top-up.")
            if not flat_indicators:
                lines.append("Open exposure or incomplete margin data — no transfer proposal.")
        elif equity >= high:
            excess = equity - target
            lines.append(f"CAPITAL EXCESS vs target: {money(excess)}")
            if flat_indicators and available is not None and transferable is not None:
                cap = max(Decimal(0), min(excess, available, transferable))
                lines.append(f"Review ceiling only: {money(cap)}; realized profit and ownership not verified.")
            else:
                lines.append("Open exposure or incomplete margin data — no withdrawal proposal.")
        else:
            lines.append("WITHIN REVIEW BAND")
    lines += ["", f"Sub-accounts returned: {len(seen)}"]
    if valid and seen == set(BITGET_SUBACCOUNT_NAMES):
        total_gap = sum(gaps, Decimal(0))
        lines.append(f"Total capital gap (low accounts): {money(total_gap)}")
        if main_gap is not None:
            combined_gap = main_gap + total_gap
            lines.append(f"All Futures capital gap (low accounts): {money(combined_gap)}")
            if budget is not None:
                lines.append(f"Unfunded Futures gap after theoretical spot headroom: {money(max(Decimal(0), combined_gap - budget))}")
        else:
            lines.append("All Futures capital gap: N/A")
    else:
        lines.append("Incomplete or unexpected account set; consolidated gap N/A.")
    lines += ["Manual review only. Verify live positions, realized PnL and transfer limits in Bitget.",
              "Risk/trading settings unchanged.",
              f"Updated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC"]
    return "\n".join(lines)


def bitget_real_balance_text(paper: bool, rebalance: bool = False) -> str:
    """Independent real-account client: no order, transfer or account-setting calls."""
    if os.getenv("EXCHANGE", "bitget").strip().lower() != "bitget":
        raise RuntimeError("Bitget is not the configured exchange")
    key = os.getenv("BITGET_API_KEY", "").strip()
    secret = os.getenv("BITGET_API_SECRET", "").strip()
    passphrase = os.getenv("BITGET_API_PASSPHRASE", "").strip()
    if not all((key, secret, passphrase)):
        raise RuntimeError("Bitget credentials not configured")
    exchange = ccxt.bitget({
        "apiKey": key, "secret": secret, "password": passphrase,
        "enableRateLimit": True, "timeout": 10000,
        "options": {"defaultType": "swap", "defaultSubType": "linear"},
    })
    try:
        # Intentionally use the real endpoint, with no demo/paptrading header.
        params = {"productType": "USDT-FUTURES"}
        main_balance = exchange.fetch_balance(params)
        try:
            subs = exchange.privateMixGetV2MixAccountSubAccountAssets(params)
        except Exception as exc:
            logger.warning("[BITGET BALANCE] sub-account read failed: %s", type(exc).__name__)
            subs = None
        try:
            spot = exchange.privateSpotGetV2SpotAccountAssets({"coin": "USDT"})
        except Exception as exc:
            logger.warning("[BITGET BALANCE] spot read failed: %s", type(exc).__name__)
            spot = None
        if rebalance:
            report = format_bitget_rebalance(main_balance, subs, spot, paper)
        else:
            try:
                overview = exchange.privateSpotGetV2AccountAllAccountBalance({})
            except Exception as exc:
                logger.warning("[BITGET BALANCE] wallet overview read failed: %s", type(exc).__name__)
                overview = None
            report = format_bitget_balance(main_balance, paper, subs, spot, overview)
        logger.info("[BITGET BALANCE] read-only report formatted successfully")
        return report
    finally:
        exchange.close()


def bitget_readonly_account_diagnostic() -> None:
    """One-shot authenticated Bitget account check. Read endpoints only; never places or edits orders."""
    if not env_bool("BITGET_READONLY_DIAGNOSTIC", False):
        return
    if not env_bool("PAPER_TRADING", True) or os.getenv("TRADING_MODE", "").lower() == "live":
        raise RuntimeError("READ-ONLY DIAGNOSTIC BLOCKED: PAPER_TRADING must remain true")
    if env_bool("BITGET_LIVE_ARMED", False):
        raise RuntimeError("READ-ONLY DIAGNOSTIC BLOCKED: BITGET_LIVE_ARMED must remain false")
    key = os.getenv("BITGET_API_KEY", "").strip()
    secret = os.getenv("BITGET_API_SECRET", "").strip()
    passphrase = os.getenv("BITGET_API_PASSPHRASE", "").strip()
    if not all((key, secret, passphrase)):
        raise RuntimeError("Bitget read-only diagnostic blocked: one or more API credential variables are missing")
    exchange = ccxt.bitget({
        "apiKey": key, "secret": secret, "password": passphrase,
        "enableRateLimit": True, "timeout": 30000,
        "options": {"defaultType": "swap", "defaultSubType": "linear"},
    })
    params = {"productType": os.getenv("BITGET_PRODUCT_TYPE", "USDT-FUTURES").upper()}
    try:
        logger.info("[BITGET READ-ONLY] Starting authenticated account check; PAPER_TRADING=true BITGET_LIVE_ARMED=false; GET endpoints only")
        balance = exchange.fetch_balance(params)
        if params["productType"] == "USDT-FUTURES":
            try:
                subs = exchange.privateMixGetV2MixAccountSubAccountAssets(params)
                count = len(subs["data"]) if isinstance(subs, dict) and str(subs.get("code")) == "00000" and isinstance(subs.get("data"), list) else None
                try:
                    spot = exchange.privateSpotGetV2SpotAccountAssets({"coin": "USDT"})
                except Exception as exc:
                    logger.warning("[BITGET TREASURY] startup spot read failed: %s", type(exc).__name__)
                    spot = None
                try:
                    overview = exchange.privateSpotGetV2AccountAllAccountBalance({})
                except Exception as exc:
                    logger.warning("[BITGET BALANCE] startup wallet overview read failed: %s", type(exc).__name__)
                    overview = None
                report = format_bitget_balance(balance, True, subs, spot, overview)
                totals = [line for line in report.splitlines() if line.startswith(("Overview:", "Spot:", "Futures:", "Margin:", "Earn:", "Funding:", "Bots:", "Spot USDT available:", "Total bot Futures"))]
                logger.info("[BITGET BALANCE] startup Spot/Futures report count=%s totals=%s", count, "; ".join(totals))
                treasury = format_bitget_rebalance(balance, subs, spot, True)
                summary = [line for line in treasury.splitlines() if line.startswith(("Main Spot available:", "Main Futures equity:", "Total capital gap", "All Futures capital gap", "Unfunded Futures gap"))]
                logger.info("[BITGET TREASURY] startup review formatted: %s", "; ".join(summary))
            except Exception as exc:
                logger.warning("[BITGET BALANCE] startup formatter check failed: %s", type(exc).__name__)
        usdt = balance.get("USDT") or {}
        logger.info(
            "[BITGET READ-ONLY] AUTH=SUCCESS productType=%s USDT_free=%s USDT_used=%s USDT_total=%s",
            params["productType"], usdt.get("free"), usdt.get("used"), usdt.get("total"),
        )
        info = balance.get("info") or {}
        if isinstance(info, list):
            data = info[0] if info and isinstance(info[0], dict) else {}
        elif isinstance(info, dict):
            data = info.get("data") or {}
            if isinstance(data, list):
                data = data[0] if data and isinstance(data[0], dict) else {}
            elif not isinstance(data, dict):
                data = {}
        else:
            data = {}
        if isinstance(data, dict):
            logger.info(
                "[BITGET READ-ONLY] ACCOUNT_FIELDS available=%s equity=%s unrealizedPnL=%s",
                data.get("available"), data.get("accountEquity") or data.get("equity"),
                data.get("unrealizedPL") or data.get("unrealizedPnl"),
            )
        else:
            logger.info("[BITGET READ-ONLY] ACCOUNT_FIELDS unavailable response_shape=%s", type(info).__name__)
        try:
            positions = exchange.fetch_positions(None, {**params, "marginCoin": "USDT"})
            active = []
            for p in positions or []:
                contracts = abs(float(p.get("contracts") or 0))
                if contracts <= 0:
                    continue
                active.append({
                    "symbol": p.get("symbol"), "side": p.get("side"),
                    "contracts": contracts, "entry": p.get("entryPrice"),
                    "mark": p.get("markPrice"), "unrealizedPnl": p.get("unrealizedPnl"),
                    "leverage": p.get("leverage"),
                })
            logger.info("[BITGET READ-ONLY] OPEN_POSITIONS count=%d details=%s", len(active), active)
        except Exception as exc:
            logger.error("[BITGET READ-ONLY] POSITIONS_READ_FAILED type=%s message=%s", type(exc).__name__, exc)
        try:
            orders = exchange.fetch_open_orders(None, None, None, params)
            logger.info("[BITGET READ-ONLY] OPEN_ORDERS count=%d", len(orders or []))
        except Exception as exc:
            logger.error("[BITGET READ-ONLY] OPEN_ORDERS_READ_FAILED type=%s message=%s", type(exc).__name__, exc)
        try:
            response = exchange.privateMixGetV2MixOrderOrdersPlanPending({
                **params, "planType": "profit_loss", "limit": "100",
            })
            data = response.get("data")
            if not isinstance(data, dict):
                raise RuntimeError("Unexpected plan response shape")
            rows = data.get("entrustedList")
            if rows is None:
                rows = []
            if not isinstance(rows, list):
                raise RuntimeError("Unexpected plan list shape")
            counts = {}
            for row in rows:
                kind = str(row.get("planType") or "unknown")
                counts[kind] = counts.get(kind, 0) + 1
            logger.info("[BITGET READ-ONLY] PROTECTION_PLANS count=%d types=%s", len(rows), counts)
        except Exception as exc:
            logger.error("[BITGET READ-ONLY] PROTECTION_PLANS_READ_FAILED type=%s", type(exc).__name__)
        logger.info("[BITGET READ-ONLY] Completed. No order creation, cancellation, leverage, or margin-setting methods were called.")
    except Exception as exc:
        logger.exception("[BITGET READ-ONLY] AUTH_OR_BALANCE_FAILED type=%s", type(exc).__name__)
        raise
    finally:
        exchange.close()


def strategy_logic_text(symbols, paper, council_active, max_positions, leverage, margin,
                        risk_usdt, starting_balance, exchange_id, quality_by_symbol=None) -> str:
    """Read-only description of the configured strategy; never makes a trade decision."""
    from trading.adaptive_trading_bot import BASE_QUALITY, LOSS_QUALITY, LOSS_PAUSE_MIN
    from trading.adaptive_hybrid_v93s import RULES as strict_rules
    from trading.adaptive_simple_v93 import BTC_PROFILE
    from trading.adaptive_sk_quality import TP1_R as sk_tp1, TP2_R as sk_tp2

    profile = v92.active_profile()
    sol, xau = SK_RULES["SOL"], SK_RULES["XAU"]
    cl_cost = rule_for("CL")["cost_r"]
    if not paper:
        sol,xau=dict(sol,cost_r=.25),dict(xau,cost_r=.25)
        cl_cost=.25
        strict_rules={**strict_rules,"CL":dict(strict_rules["CL"],cost_r=.25)}
    q = quality_by_symbol or {}
    routes = {
        "BTC": "Simple / Simple / SMC84",
        "SOL": "Special K / Strict SMC92 / SMC84",
        "XAU": "Special K / Strict SMC92 / SMC84",
        "CL": "Strict SMC92 / Strict SMC92 / SMC84",
    }
    if not paper:routes.update(BTC="Simple / Strict SMC context / SMC84 + E4/E5",CL="Trend context / Strict SMC92 / SMC84 + E4/E5")
    lines = [
        "🧠 ADAPTIVE COUNCIL — STRATEGY LOGIC",
        f"Mode: {'PAPER' if paper else 'LIVE'} | {str(exchange_id).upper()} | Council {'ACTIVE' if council_active else 'SHADOW ONLY'}",
        f"Symbols: {', '.join(symbols)}",
        "",
        "1️⃣ COUNCIL · candidate / vote / veto",
        "V9.3H-SK → V9.3S → V8.4 → E4 → E5 (LIVE priority)" if not paper else "V9.3H-SK → V9.3S → V8.4 (origin priority among candidates).",
        "LIVE M5: 3/5 votes with a fresh candidate. Strong opposing signals veto." if not paper else "Closed M5 review; entries require a fresh setup from at least one version and a matching 2/3 direction vote. Opposing candidates or clear strong conflict veto.",
        ("Stale/neutral opinions abstain. NORMAL can count duplicate model families; ELEVATED and adverse position review require independent confirmation." if paper else "V11.1 Bitget: E1 trend, E2 continuation, E3 sweep/MSS/OB, E4 Donchian squeeze + E5 rolling M5 volume profile/PA. SOL V8.4 needs strong independent confirmation, 3 independent families, 2 strong, reject extended M5 or prior level before TP, elevated requires next M5 retest and fresh setup."),
        ("Candidate owns original SL/TP, not a blended stop." if paper else "Candidate owns original SL; every new LIVE position targets 1.15–1.35R gross, closes 100%, min net RR 0.70."),
        "" if council_active else "Council is advisory only in current mode; flat entries follow V9.3H-SK routing.",
        "2️⃣ ENGINE ROUTES · H-SK / 9.3S / 8.4",
        *[f"{simple_asset(symbol)}: {routes.get(simple_asset(symbol), 'Unsupported / no configured hybrid route')}" for symbol in symbols],
        "",
        "Simple (BTC): H4 EMA20/50 + close alignment; M15 EMA9/21 pullback and previous-bar BOS, RVOL ≥1.10, displacement/no-chase; M5 shock check.",
        f"SL max({BTC_PROFILE['sl_atr_1h']:g} H1 ATR, 0.25% price), skip >3%; NetRR ≥{1.10 if paper else .70:.2f}; TP {BTC_PROFILE['tp_r'] if paper else '1.15–1.35'}R single. Context/time exits: 48h or 12h without 0.5R follow-through.",
        "",
        "H1 Special K (SOL/XAU): H4 EMA20/50 + price alignment; SK/signal direction and fresh EMA8/13 momentum or pullback/reclaim. H1 ADX>18, CHOP<55 base quality.",
        f"SOL ADX≥{sol['adx']:g} CHOP≤{sol['chop']:g}, Cost≤{sol['cost_r']:.2f}R; XAU RVOL≥{xau['rvol']:.2f}, Cost≤{xau['cost_r']:.2f}R.",
        (f"SL 1.5 H1 ATR; TP1 {sk_tp1:g}R 50% then BE; TP2 {sk_tp2:g}R." if paper else "SL 1.5 H1 ATR; TP 1.15–1.35R gross (100%)."),
        "",
        "Strict SMC92 (9.3S SOL/XAU/CL; H-SK CL): H1 WMA10/20 + RSI/SMA, M15 structure, M5 AMD and sweep/MSS + IFVG zone and micro BOS/retest.",
        f"Profile {profile.name}: Q≥{profile.quality_min:g} (SOL≥{strict_rules['SOL']['quality']:g}, also streak filter), zone≤12 bars, chase≤{profile.chase_atr:g} M5 ATR, NetRR≥{profile.min_net_rr if paper else .70:.2f}. CL Cost≤{cl_cost:.2f}R (H-SK) / {strict_rules['CL']['cost_r']:.2f}R (9.3S).",
        (f"SL structure 0.25–3% of price; TP1 {profile.tp1_r:g}R 50% → cost-aware BE lock; TP2 {profile.tp2_r:g}R. Closed-bar structure invalidation can exit." if paper else "SL structure 0.25–3% of price; TP 1.15–1.35R gross (100%). Closed-bar invalidation may exit early."),
        "",
        ("V8.4 SMC84: H1 WMA10/20 + RSI/SMA; M15 structure + EMA20/ADX; M5 liquidity sweep/MSS, IFVG, BOS and retest/rejection. RSI, MACD, ADX, Bollinger score; KDJ veto." if paper else "E3 V8.4 · sweep → displacement/MSS → fresh order block retest · premium/discount"),
        (f"SL structure 0.25–3% of price, Cost≤0.15R; TP1 1.22R 50%, runner/BE or trail, TP2 1.68R." if paper else "SL structure 0.25–3% of price, Cost≤0.20R; TP 1.15–1.35R gross (100%)."),
        (f"SMC quality base {BASE_QUALITY:g}; 2 losses in last 3 → {LOSS_QUALITY:g}; " + (f"3 losses → pause {LOSS_PAUSE_MIN}m. " if paper else "2 consecutive verified engine losses → vote only 4h. ") + "Current Q by symbol: ") + (", ".join(f"{simple_asset(symbol)} {q[symbol]:g}" for symbol in symbols if symbol in q) or "N/A"),
        "",
        "3️⃣ AEGIS V2.2 · separate guard, NOT a voter",
        "Hard veto: stale M5, scheduled event -10/+30m, critical cooldown, shock≥80, opposite shock≥60, news + shock≥40.",
        "CRITICAL: 15m cooldown then 2 stable closed M5. ELEVATED: origin + another independent family must pass extra M15/H1/M5 evidence.",
        "LIVE: SL/TP first, 3 independent opposing votes on 2 consecutive bars exit, 4/5 with adverse structure break, unanimous or confirmed critical majority exits immediately." if not paper else "Position health: hard SL/TP first; two consecutive independent 2/3 opposing reviews → reduce 50% once. Unanimous / confirmed adverse critical with independent majority / repeated opposition after reduction → EXIT.",
        "AEGIS alone does not close Council positions; legacy positions retain their own exits. /aegis shows live guard/feed status.",
        "",
        "4️⃣ PORTFOLIO",
        f"Starting balance {starting_balance:.2f} USDT; max {max_positions} positions | one per symbol | x{leverage} | margin caps {margin:.2f} USDT Simple/V8.4, {margin*.5:.2f} USDT SK/Strict SMC.",
        (f"Size risk ≤min({risk_usdt:.2f} USDT, 0.5% of cash/equity) × 1.0 or 0.5 by engine; also margin/available equity capped." if paper else f"Cross {leverage}x · {os.getenv('COUNCIL_LIVE_SIZING','fixed').upper()} sizing · margin cap ${margin:.2f} · notional cap ${margin*leverage:.2f} · estimated SL risk cap ${adaptive_risk_guard.effective_live_cap(os.getenv('COUNCIL_LIVE_MAX_LOSS_USDT','5')):.2f}; strategy SL/TP unchanged."),
        ("LIVE: 2 consecutive verified net losses across symbols pause only that engine as origin for 4h. Voting stays active. Post-close 30m. Account tiers: <5% $2/2 slots, 5–10% $1.5/1, 10–15% $1/1, 15% pause 6h then Defensive $1/1 slot, ≥20% PROTECT. BTC/SOL correlation, stale quote and external exposure checks remain." if not paper else
        "No same-side correlated BTC/SOL; daily realized/equity loss guard 2%, peak equity guard 15%; block stale quotes/external exposure. Full-close cooldown 30m."),
        "Crypto 24/7; commodities gate Sun 14:00 NY → Fri 17:00 NY. Existing positions keep their own SL/TP.",
        "",
        "/logic is read-only · no order, account, risk or stats changes.",
    ]
    return "\n".join(lines)


async def main() -> None:
    paper = env_bool("PAPER_TRADING", True) or os.getenv("TRADING_MODE", "").lower() == "paper"
    if paper and (os.getenv("TRADING_MODE","").strip().lower()=="live" or env_bool("BITGET_LIVE_ARMED",False)):
        raise RuntimeError("Conflicting PAPER and LIVE settings")
    live_enabled=not paper and env_bool("COUNCIL_LIVE_ENABLED",False)
    if not paper and (os.getenv("EXCHANGE","bitget").strip().lower()!="bitget" or env_bool("BITGET_DEMO",True) or env_bool("BITGET_READONLY_DIAGNOSTIC",False)):
        raise RuntimeError("Live Council requires Bitget real account and diagnostic disabled")
    if live_enabled and not env_bool("BITGET_LIVE_ARMED",False):
        raise RuntimeError("Council execution requested but Bitget is not armed")
    mode_text="PAPER" if paper else "LIVE" if live_enabled else "LIVE STANDBY"
    live=None
    profile=v92.active_profile()
    bitget_readonly_account_diagnostic()
    requested_aegis = os.getenv("AEGIS_MODE", "paper_active").strip().lower()
    aegis_mode = "paper_active"  # AEGIS alone never closes; Council majority reviews new PAPER positions.
    aegis_status = {}
    emergency_states = {}
    emergency_announced = {}
    emergency_position_alerted = {}
    logger.info("[AEGIS | TELEGRAM] OPEN_POSITION_ONLY | technical M5 chart | market monitoring unchanged")
    aegis_shadow = {}
    aegis_shadow_cd = {}
    aegis_shadow_seen = {}
    aegis_shadow_quality = {}
    aegis_shadow_candidate_seen = {}
    aegis_cooldowns={}
    aegis_seen={}
    aegis_market_seen={}
    _, macro_snapshot = aegis.official_snapshot()
    bls_snapshot=aegis.verified_bls_snapshot_v2()
    macro_snapshot=[e for e in macro_snapshot if e.scope!="OIL"]
    eia_snapshot=eia_calendar.snapshot()
    aegis_sources = {"BLS": "VERIFIED SNAPSHOT (through Dec 2027)", "MACRO": "SCHEDULE SNAPSHOT (through Dec 2027; dates subject to change)", "NEWS": "NOT LOADED", "EIA": "NOT LOADED", "EIA_CALENDAR": "VERIFIED SNAPSHOT (2026-12-26)", "SEC": "NOT LOADED", "CUSTOM": "NOT CONFIGURED"}
    aegis_events = {"BLS": bls_snapshot, "MACRO": macro_snapshot, "NEWS": [], "EIA": [], "EIA_CALENDAR": eia_snapshot, "SEC": [], "CUSTOM": []}
    aegis_counts = {"critical": 0, "market_risk_scans": 0, "would_exit": 0, "paper_exit": 0, "would_block": 0, "paper_block": 0, "shadow_compared": 0, "shadow_veto_only": 0, "active_veto_only": 0, "wick_watch": 0, "shadow_review_diff": 0, "emergency_transitions": 0, "emergency_candidate_wait": 0, "emergency_review": 0, "emergency_reduce": 0, "emergency_exit": 0}
    aegis_alerts = {}
    try:
        raw_schedule = os.getenv("AEGIS_CALENDAR_JSON", "[]")
        aegis_events["CUSTOM"] = aegis.parse_events(raw_schedule)
        if aegis_events["CUSTOM"]:
            aegis_sources["CUSTOM"] = "READY"
    except Exception as exc:
        aegis_sources["CUSTOM"] = f"INVALID ({type(exc).__name__})"

    # Independent workers, each with its own source state and retry schedule.
    feed_states = {
        name: aegis_v21.FeedState(name, url, interval_seconds,
            list(aegis_events[name]), "VERIFIED SNAPSHOT" if name=="BLS" else f"VERIFIED SNAPSHOT {eia_calendar.VERIFIED}" if name=="EIA_CALENDAR" else "NONE")
        for name,url,interval_seconds in (
            ("NEWS",os.getenv("AEGIS_NEWS_RSS_URL",aegis.FED_NEWS_URL),300),
            ("EIA",os.getenv("AEGIS_EIA_RSS_URL",aegis.EIA_NEWS_URL),300),
            ("EIA_CALENDAR",eia_calendar.WPSR_URL,86400),
            ("SEC",os.getenv("AEGIS_SEC_RSS_URL",aegis.SEC_NEWS_URL),300),
            ("BLS",os.getenv("AEGIS_BLS_ICS_URL",aegis.CALENDAR_URL),21600),
        )
    }
    reported_feeds={}
    def source_report():
        now=time.time()
        if not any(e.at>=now-1800 for e in aegis_events["MACRO"]):
            aegis_sources["MACRO"]="SNAPSHOT EXPIRED; update required"
        return {name:feed_states[name].status(now) if name in feed_states else status for name,status in aegis_sources.items()}

    def feed_updated(state,ok):
        # Track data receipt separately from whether any headline qualifies.
        aegis_events[state.name]=list(state.events)
        now=time.time()
        if ok and state.name in {"BLS","EIA_CALENDAR"}:
            try:
                save_json(os.path.join(market_data_dir,"aegis_bls_cache_v21.json" if state.name=="BLS" else "aegis_eia_calendar_cache.json"),
                    dict(last_success=state.last_success,method=state.method,
                         events=[dict(title=e.title,at=e.at,scope=e.scope,kind=e.kind) for e in state.events]))
            except Exception as exc:
                logger.warning("[AEGIS V2.1 | CACHE] save failed (%s); in-memory calendar retained",type(exc).__name__)
        # Suppress repeated READY lines but retain first failure/recovery and backoff transitions.
        key=(state.error,state.provenance,state.method,state.active_count(now),state.failures)
        if reported_feeds.get(state.name)!=key:
            log=logger.warning if state.error else logger.info
            log("[AEGIS V2.2 | SOURCE] %s %s%s",state.name,state.status(now),
                " | EIA calendar: "+eia_calendar.status(aegis_events["EIA_CALENDAR"],now) if state.name=="EIA" else "")
            reported_feeds[state.name]=key

    def all_aegis_events():
        return list(dict.fromkeys(event for values in aegis_events.values() for event in values))

    async def aegis_feed_worker():
        if feed_states["BLS"].url:
            cache_path=os.path.join(market_data_dir,"aegis_bls_cache_v21.json")
            cached=load_json(cache_path,{})
            if not cached:
                cached={"events":load_json(os.path.join(market_data_dir,"aegis_bls_cache_v2.json"),[])}
            try:
                restored=[aegis.Event(**v) for v in cached.get("events",[])]
                last=float(cached.get("last_success",0))
                if aegis.calendar_has_coverage(restored,time.time()) and 0<=last<=time.time():
                    st=feed_states["BLS"];st.events=restored;st.provenance="PERSISTED CALENDAR"
                    st.last_success=last;st.error="NOT REFRESHED";st.method=str(cached.get("method",""))
                    aegis_events["BLS"]=restored
            except (TypeError,ValueError,AttributeError):pass
        try:
            cached=load_json(os.path.join(market_data_dir,"aegis_eia_calendar_cache.json"),{})
            restored=[aegis.Event(**v) for v in cached.get("events",[])]
            last=float(cached.get("last_success",0))
            if (datetime.fromisoformat(eia_calendar.VERIFIED).replace(tzinfo=timezone.utc).timestamp()<=last<=time.time() and restored and
                all(e.scope=="OIL" and e.kind=="CALENDAR" and e.title in {eia_calendar.WPSR,eia_calendar.STEO} for e in restored) and
                eia_calendar.has_coverage(restored,time.time())):
                st=feed_states["EIA_CALENDAR"];st.events=restored;st.provenance="PERSISTED OFFICIAL CALENDAR"
                st.last_success=last;st.error="NOT REFRESHED";st.method=str(cached.get("method",""))
                aegis_events["EIA_CALENDAR"]=restored
        except (TypeError,ValueError,AttributeError):pass
        logger.info("[AEGIS V2.2 | EIA CALENDAR] %s | independent of EIA RSS | schedule only",eia_calendar.status(aegis_events["EIA_CALENDAR"],time.time()))
        tasks=[asyncio.create_task(aegis_v21.feed_worker(state,feed_updated)) for state in feed_states.values()]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)

    symbols = [s.strip() for s in os.getenv(
        "SYMBOLS", "XAU/USDT:USDT,SOL/USDT:USDT,XAG/USDT:USDT,XRP/USDT:USDT,HYPE/USDT:USDT,BTC/USDT:USDT"
    ).split(",") if s.strip()]
    leverage = min(20, int(os.getenv("LEVERAGE", "20")))
    margin = min(20.,float(os.getenv("ADAPTIVE_MARGIN_USDT", "20")))
    interval = max(10, int(os.getenv("INTERVAL_SECONDS", "30")))
    max_positions = max(1,min(2,int(os.getenv("MAX_POSITIONS", "2"))))
    risk_usdt = min(5.,float(os.getenv("MOM_RISK_USDT", "5.0")))
    token = first_env("TELEGRAM_BOT_TOKEN", "TELEGRAM_TOKEN", "TG_BOT_TOKEN")
    chat_id = first_env("TELEGRAM_CHAT_ID", "TG_CHAT_ID", "CHAT_ID")
    telegram_enabled = bool(token and chat_id)
    queue: asyncio.Queue = asyncio.Queue()
    update_offset = 0

    # New immutable PAPER cohort: leave old account, history, positions and
    # pending/outbox recovery state archived in the previous namespace.
    # Retain only public market-data caches; never carry forward risk history.
    market_data_dir = os.getenv("BOT_STATE_DIR", "/tmp/adaptive_momentum_v4_1")
    legacy_ledger = os.getenv("TRADE_LEDGER_FILE", os.path.join(market_data_dir, LEDGER_NAME))
    if paper:
        active, paper_account, trades, stats_meta, epoch_meta, epoch_created = prepare_paper_epoch(
            market_data_dir, legacy_ledger, symbols, paper=paper,
            starting_balance=os.getenv("PAPER_STARTING_BALANCE_USDT", "300.0"),
        )
    else:
        from trading.connectors.bitget_adapter import BitgetAdapter
        live=BitgetAdapter(paper=False,leverage=leverage,margin_mode=os.getenv("BITGET_MARGIN_MODE","crossed"),demo=False)
        available,equity=await asyncio.to_thread(live.fetch_account_snapshot)
        logger.info("[BITGET LIVE PREFLIGHT] authenticated USDT-M available=%.2f equity=%.2f | Council execution=%s",available,equity,live_enabled)
        logger.info("[LIVE SIZING] mode=%s | max estimated SL risk=$%.2f | max margin=$%.2f | notional cap=$%.2f | strategy SL/TP unchanged",os.getenv("COUNCIL_LIVE_SIZING","fixed"),adaptive_risk_guard.effective_live_cap(os.getenv("COUNCIL_LIVE_MAX_LOSS_USDT","5")),margin,margin*leverage)
        live_root=os.getenv("COUNCIL_LIVE_STATE_DIR","/data/adaptive-council-live")
        if live_enabled and not os.path.ismount("/data"):
            raise RuntimeError("LIVE execution requires Railway persistent volume at /data")
        if not os.path.abspath(live_root).startswith("/data/"):
            raise RuntimeError("LIVE state directory must be inside /data")
        import fcntl
        os.makedirs(live_root,exist_ok=True)
        live_lock=open(os.path.join(live_root,"instance.lock"),"a")
        fcntl.flock(live_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active,paper_account,trades,stats_meta,epoch_meta,epoch_created=prepare_live_epoch(live_root,equity)
        logger.info("[LIVE STATE] persistent namespace=%s volume_mounted=%s",active,os.path.ismount("/data"))
    state_dir = str(active)
    ledger_path = os.path.join(state_dir, LEDGER_NAME)
    stats_meta_path = os.path.join(state_dir, STATS_NAME)
    paper_account_path = os.path.join(state_dir, ACCOUNT_NAME)
    stats_started_at = float(stats_meta["started_at"])
    reset_at = float(epoch_meta["created_at"])
    latest_candles, prices = {}, {}
    latest_indicators: dict[str, dict] = {}
    last_position_monitor: dict[str, float] = {}
    position_monitor_interval = max(300, int(os.getenv('POSITION_MONITOR_INTERVAL_SECONDS', '300')))

    def telegram_api(method: str, fields: dict, photo: str = ""):
        url = f"https://api.telegram.org/bot{token}/{method}"
        if not photo:
            request = urllib.request.Request(
                url, data=urllib.parse.urlencode(fields).encode(), method="POST"
            )
        else:
            boundary = "----AdaptiveSMCV8" + uuid.uuid4().hex
            parts = []
            for key, value in fields.items():
                parts += [
                    f"--{boundary}\r\n".encode(),
                    f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode(),
                    str(value).encode(), b"\r\n",
                ]
            with open(photo, "rb") as handle:
                image = handle.read()
            parts += [
                f"--{boundary}\r\n".encode(),
                b'Content-Disposition: form-data; name="photo"; filename="adaptive_smc_v8.png"\r\n',
                b"Content-Type: image/png\r\n\r\n", image, b"\r\n",
                f"--{boundary}--\r\n".encode(),
            ]
            request = urllib.request.Request(
                url, data=b"".join(parts), method="POST",
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            )
        # Give Telegram long-poll requests enough time to return normally.
        socket_timeout = 25 if method == "getUpdates" else 20
        with urllib.request.urlopen(request, timeout=socket_timeout) as response:
            result = json.loads(response.read().decode())
        if not result.get("ok"):
            raise RuntimeError(result.get("description", "Telegram failed"))
        return result

    async def telegram_worker():
        while True:
            item = await queue.get()
            try:
                if item["kind"] == "aegis_chart":
                    # Render on the notification worker, not the trading loop.
                    path=f"/tmp/adaptive_aegis_{uuid.uuid4().hex[:12]}.png"
                    try:
                        rendered=await asyncio.to_thread(aegis_alert_chart.render_chart,
                            item["candles"],item["symbol"],item["levels"],item["shock"],
                            item["label"],path,paper=item["paper"])
                    except Exception:
                        logger.exception("[AEGIS | CHART] render unavailable; text fallback")
                        rendered=False
                    if rendered and len(item["caption"])<=1024:
                        item.update(kind="photo",path=path)
                    else:
                        if os.path.exists(path):os.remove(path)
                        item.update(kind="text",text=item["caption"])
                if item["kind"] == "council_watch_chart":
                    path=f"/tmp/adaptive_council_watch_{uuid.uuid4().hex[:12]}.png"
                    try:
                        rendered=await asyncio.to_thread(council_watch_chart.render_chart,item,path)
                    except Exception:
                        logger.exception("[COUNCIL WATCH | CHART] render unavailable; text fallback")
                        rendered=False
                    if rendered and len(item["caption"].encode("utf-16-le"))//2<=1024:
                        item.update(kind="photo",path=path)
                    else:
                        if os.path.exists(path):os.remove(path)
                        item.update(kind="text",text=item.get("full_caption",item["caption"]))
                if item["kind"] == "photo":
                    result = await asyncio.to_thread(
                        telegram_api, "sendPhoto",
                        {"chat_id": chat_id, "caption": item["caption"]}, item["path"],
                    )
                    logger.info("Telegram sendPhoto delivered message_id=%s", (result.get("result") or {}).get("message_id"))
                else:
                    result = await asyncio.to_thread(
                        telegram_api, "sendMessage",
                        {"chat_id": chat_id, "text": item["text"], "disable_web_page_preview": "true"},
                    )
                    logger.info("Telegram sendMessage delivered message_id=%s", (result.get("result") or {}).get("message_id"))
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.warning("Telegram failed: %s", error)
            finally:
                if item.get("kind") == "photo" and os.path.exists(item.get("path", "")):
                    try:
                        os.remove(item["path"])
                    except OSError:
                        pass
                queue.task_done()

    # Public market-data connector. It remains read-only; authenticated orders use
    # the exchange-specific adapter only when PAPER_TRADING=false.
    exchange_id = "bitget"
    logger.info("[V11.1 LIVE DATA] Bitget USDT futures only | M5 M15 H1 H4 | engine guard 2L/4h vote-only")
    connector = BinanceConnector(
        api_key="", api_secret="", paper=True,
        exchange_id=exchange_id, passphrase="", leverage=leverage,
        margin_mode=os.getenv("BITGET_MARGIN_MODE", "isolated"),
    )


    def queue_signal_entry(order_type, payload):
        image_path=f"/tmp/adaptive_signal_entry_{uuid.uuid4().hex[:10]}.png"
        caption=signal_entry_text(order_type,payload,paper)
        try:
            if chart(latest_candles.get(str(payload.get("symbol")),[]),payload,image_path) and len(caption)<=1024:
                queue.put_nowait({"kind":"photo","path":image_path,"caption":caption})
                return
        except Exception:
            logger.exception("[SIGNAL ENTRY | CHART] unavailable; text fallback")
        if os.path.exists(image_path):
            try:os.remove(image_path)
            except OSError:pass
        queue.put_nowait({"kind":"text","text":caption})

    def execute(order_type: str, payload: dict):
        if not paper and not live_enabled:raise RuntimeError("Council LIVE standby: exchange writes blocked")
        # SL amendments are operational updates, not user-facing trade events.
        if order_type == "AMEND_SL":
            if paper:
                logger.info("[PAPER] AMEND_SL %s", display_payload(payload))
                return {"paper": True, "_amended": True}
            if live is None:
                raise RuntimeError("Live adapter unavailable")
            return live.execute("AMEND_SL", payload)

        if paper:
            result = {"paper": True}
            logger.info("[PAPER] %s %s", order_type, display_payload(payload))
        else:
            if live is None:
                raise RuntimeError("Live adapter unavailable")
            adapter_type = (
                "CLOSE_FULL"
                if order_type.startswith("CLOSE_") and order_type != "CLOSE_PARTIAL"
                else order_type
            )
            if adapter_type.startswith("OPEN_"):
                owner=payload.get("council_origin")
                guards=engine_guard.status(trades,time.time())
                if owner not in guards or guards[owner][1]:
                    raise OrderNotSent("Engine not eligible to originate LIVE orders")
                if not adaptive_risk_guard.order_risk_allowed(
                    payload.get("risk_usdt"), live_guard_risk,
                    os.getenv("COUNCIL_LIVE_MAX_LOSS_USDT","5")):
                    raise OrderNotSent("Estimated risk exceeds current LIVE risk ceiling")
                # Consume the one-shot authorization before calling the adapter.
                # An uncertain or rejected attempt may NOT silently rearm it.
                now=time.time()
                available=adaptive_risk_guard.one_entry_available(paper_account,now)
                if live_entry_manual and (not available or any(b.position_open for b in bots.values())):
                    raise OrderNotSent("Manual one-entry authorization unavailable")
                if available:
                    try:
                        next_account=adaptive_risk_guard.reserve_one_entry(paper_account,now,payload.get("symbol"))
                        save_json(paper_account_path,next_account)
                        paper_account.update(next_account)
                    except Exception as exc:
                        raise OrderNotSent("Manual one-entry state could not be persisted") from exc
                    message=f"ADAPTIVE RISK GUARD | ONE ENTRY CONSUMED | {payload.get('symbol')} | automatic guard active for further entries"
                    logger.info("[%s]",message)
                    if telegram_enabled:queue.put_nowait({"kind":"text","text":message})
            result = live.execute(adapter_type, payload)
            if adapter_type in {"CLOSE_FULL", "CLOSE_PARTIAL"} and result is None:
                raise RuntimeError(f"Exchange close failed for {payload.get('symbol')}")

        # Notify only after paper acceptance / live exchange execution succeeds.
        if telegram_enabled:
            if order_type.startswith("OPEN_") and not payload.get("council_origin"):
                queue_signal_entry(order_type,payload)
        return result

    def notify_close_event(event: dict | None) -> None:
        if not telegram_enabled or not event or event.get("event") not in {"PARTIAL", "CLOSE"}:
            return
        order_type = "CLOSE_PARTIAL" if event.get("event") == "PARTIAL" else "CLOSE_FULL"
        queue.put_nowait({"kind": "text", "text": trade_text(order_type, event, paper)})

    council_active=env_bool("COUNCIL_ACTIVE_PAPER",True) if paper else True
    council_health={}
    bots = {
        symbol: (CouncilPaperBot if paper else CouncilLiveBot)(
            symbol, margin, leverage, paper,
            os.path.join(state_dir, symbol.replace("/", "_").replace(":", "_") + ".json"),
            execute, risk_usdt,
        )
        for symbol in symbols
    }

    def council_stats_report(report_trades):
        if paper:return simple_stats_text(report_trades,bots,prices,paper_account,stats_started_at)
        report=stats_text(report_trades,bots,prices,False,margin,stats_started_at)
        try:
            free,equity=live.fetch_account_snapshot()
            report=report.replace("Exchange equity: N/A (not queried by /stats)",f"Exchange equity: ${equity:.2f}").replace("Exchange available balance: N/A",f"Exchange available balance: ${free:.2f}")
        except Exception:pass
        return mode_text+"\n"+report+"\n"+engine_guard.describe(engine_guard.status(trades,time.time()))

    def record_event(event: dict | None) -> None:
        if not event:return
        pid=event.get("position_id")
        event_id=f"{pid}:{event.get('event')}:{event.get('reason','')}" if pid else uuid.uuid4().hex
        council_event=bool(event.get("council_origin"))
        duplicate=any(item.get("event_id")==event_id for item in trades)
        if duplicate and not council_event:return
        if not duplicate:
            row={**event,"event_id":event_id,"exchange":exchange_id,"mode":"PAPER" if paper else "LIVE","timestamp":event.get("paper_event_ts",time.time()),"version":BUILD_ID if event.get("entry_build")==BUILD_ID else PREVIOUS_BUILD if event.get("entry_build")==PREVIOUS_BUILD else "adaptive-simple-v9.3" if event.get("style")==SIMPLE_STYLE else "adaptive-smc-v9.2-aegis" if event.get("v92_profile") else "adaptive-smc-v9.0-accounting"}
            save_json(ledger_path,trades+[row])
            trades.append(row)
        if paper and event.get("event") in {"PARTIAL","CLOSE"}:
            if council_event:
                apply_council_account_event(paper_account,paper_account_path,event,event_id)
            else:
                paper_account["realized_pnl"] = float(paper_account.get("realized_pnl", 0.0) or 0.0) + float(event.get("pnl", 0.0) or 0.0)
                paper_account["updated_at"] = time.time()
                save_json(paper_account_path, paper_account)
        b=bots.get(event.get("symbol"))
        if b and event.get("event")=="CLOSE":
            closed_at=float(event.get("paper_event_ts",time.time()))
            b.symbol_pause_until=max(b.symbol_pause_until,closed_at+aegis.WHIPSAW_COOLDOWN_SECONDS)
            b.save_state()
            if not duplicate:logger.info("[WHIPSAW | COOLDOWN] %s remaining=%.0fs | full close only",event["symbol"],max(0,b.symbol_pause_until-time.time()))
        if b and council_event:
            b.acknowledge_event(event)
            if not duplicate and telegram_enabled and event.get("event")=="OPEN":
                queue_signal_entry("OPEN_"+event["direction"],event)

    def flush_council_events():
        # Recovery is idempotent across crashes between position, ledger and account writes.
        for b in bots.values():
            for pending in list(b.council_outbox):
                record_event(pending)
                logger.info("[COUNCIL RECOVERY] %s %s %s",pending.get("symbol"),pending.get("event"),pending.get("reason",""))
 
    # Old Regime Shadow ledger retained on disk, not executed.
    logger.info("[V9.3H-SK] HYBRID %s | configured symbols=%s",mode_text,",".join(symbols))
    for symbol in symbols:
        logger.info("[V9.3H-SK | ROUTE] %s | %s | Existing=%s",symbol,rule_for(symbol) or "NEW_ENTRY_DISABLED",bots[symbol].position.style if bots[symbol].position else "FLAT")
    logger.info("[ACCOUNT | %s] epoch=%s | starting=$%.2f | realized=$%+.2f | cash=$%.2f | closed=%d | open=%d | pending=%d | max=%d | leverage=x%d | margin cap=$%.2f | archived prior positions=%s | stats since=%s",
                "CREATED" if epoch_created else "RESTORED", epoch_meta.get("epoch",ACCOUNT_EPOCH),
                paper_account["starting_balance"], paper_account["realized_pnl"],
                paper_account["starting_balance"]+paper_account["realized_pnl"],
                len(_trade_analytics(reporting_trades(trades,stats_started_at))),
                sum(int(b.position_open) for b in bots.values()),
                sum(int(bool(b.simple_pending)) for b in bots.values()), max_positions, leverage, margin,
                ",".join(epoch_meta["archived_positions"]) or "NONE",
                datetime.fromtimestamp(stats_started_at,timezone.utc).isoformat())
    health_ledger_path = os.path.join(state_dir, "position_health_smc_v1.json")
    health_history = load_json(health_ledger_path, [])
    if not isinstance(health_history, list):
        health_history = []

    def record_position_health(symbol: str, position, mark: float, indicators: dict,
                               stage: str, event: dict | None = None) -> None:
        if position is None:
            return
        health = position_health(position, indicators or {})
        long_side = position.direction == "LONG"
        unrealized = ((mark - position.entry) if long_side else (position.entry - mark)) * position.size
        position_id = "{}:{}".format(symbol, int(position.opened_at * 1000))
        entry_record = next(
            (item for item in reversed(health_history)
             if item.get("position_id") == position_id and item.get("stage") == "ENTRY"),
            None,
        )
        entry_health_score = int(entry_record.get("health_score", health["score"])) if entry_record else int(health["score"])
        record = {
            "timestamp": time.time(),
            "position_id": position_id,
            "symbol": symbol, "stage": stage, "direction": position.direction,
            "entry_health_score": entry_health_score,
            "health_score_change_from_entry": int(health["score"]) - entry_health_score,
            "entry": float(position.entry), "mark": float(mark), "sl": float(position.sl),
            "tp1": float(position.tp1), "tp2": float(position.tp2),
            "tp1_hit": bool(position.tp1_hit), "tp2_hit": bool(position.tp2_hit),
            "unrealized_pnl": float(unrealized),
            "realized_partial_pnl": float(position.realized_pnl),
            "trade_pnl_at_snapshot": float(position.realized_pnl + unrealized),
            "health_score": int(health["score"]), "health_label": health["label"],
            "health_reasons": health["reasons"],
            "trend_bias": health["trend_bias"], "m15_structure": health["structure"],
            "m5_quality": float(health["quality"]), "m15_context": health["adx_state"],
            "opposing_choch": bool(health["opposing_choch"]),
        }
        if council_health.get(symbol,{}).get("position_id")==position_id:
            record["council"]=dict(council_health[symbol])
        if stage == "ENTRY":
            position.entry_health_score = int(health["score"])
            bots[symbol].save_state()
            for trade in reversed(trades):
                if trade.get("event") == "OPEN" and trade.get("position_id") == position_id:
                    trade["entry_health_score"] = int(health["score"])
                    save_json(ledger_path, trades[-2000:])
                    break
        if event:
            record["event"] = event.get("event")
            record["exit_reason"] = event.get("reason")
            event_pnl = float(event.get("pnl", 0.0) or 0.0)
            record["exit_pnl"] = float(position.realized_pnl) + event_pnl if event.get("event") == "CLOSE" else event_pnl
            record["exit_r"] = event.get("r_multiple")
        health_history.append(record)
        del health_history[:-5000]
        save_json(health_ledger_path, health_history)
        # MONITOR already emits the full POSITION MONITOR log; retain its ledger snapshot only.
        if stage != "MONITOR":
            logger.info(
                "%s [%s] POSITION HEALTH HISTORY stage=%s score=%s label=%s trade_pnl=$%+.2f",
                position_health_badge(health), symbol, stage, health["score"], health["label"], record["trade_pnl_at_snapshot"],
            )

    async def poll_commands():
        nonlocal update_offset, stats_started_at
        report_trades=reporting_trades(trades,stats_started_at)
        if not telegram_enabled:
            return
        try:
            # Retry transient TCP resets/timeouts without advancing update_offset.
            result = None
            for attempt in range(3):
                try:
                    result = await asyncio.to_thread(
                        telegram_api, "getUpdates",
                        {"timeout": 10, "offset": update_offset},
                    )
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as poll_error:
                    if attempt == 2:
                        raise
                    delay = (1, 2)[attempt]
                    logger.warning(
                        "Telegram polling connection failed (attempt %d/3): %s; retrying in %ss",
                        attempt + 1, poll_error, delay,
                    )
                    await asyncio.sleep(delay)
            for update in (result or {}).get("result", []):
                update_offset = max(update_offset, int(update.get("update_id", 0)) + 1)
                message = update.get("message") or {}
                if str((message.get("chat") or {}).get("id", "")) != str(chat_id):
                    continue
                command = str(message.get("text", "")).strip().lower().split()[0].split("@",1)[0] if str(message.get("text", "")).strip() else ""
                if command in {"/engines","/trades","/trade"}:
                    try:
                        answer=trade_journal.detail(report_trades,command,message["text"].split()[1:]) if not paper else "LIVE journal only"
                        if not paper and command=="/engines":
                            answer+="\nEngine Guard · "+engine_guard.describe(engine_guard.status(trades,time.time()))
                    except Exception:
                        logger.exception("[JOURNAL] report failed")
                        answer="อ่านประวัติไม่ได้ในขณะนี้"
                    queue.put_nowait({"kind":"text","text":answer})
                    continue
                if command in {"/stats93","/stats93s","/statssk","/stats93hsk","/councilstats"}:
                    queue.put_nowait({"kind":"text","text":council_stats_report(report_trades)})
                    continue
                if command == "/help":
                    help_text = "\n".join([
                        "🤖 ADAPTIVE SMC — COMMAND GUIDE",
                        "",
                        "📊 PERFORMANCE & STATUS",
                        "/balance — ยอดเงินจริง Bitget Main และ Sub-account USDT-M Futures (แยกจาก PAPER)",
                        "/rebalance — ตรวจสอบทุน Futures 200 USDT ต่อบัญชี และ Spot Reserve แบบยืดหยุ่น (แจ้งเตือนต่ำกว่า 100 USDT; ไม่โอนเงินจริง)",
                        "/livecheck — ตรวจยอด Futures/positions/pending/SL-TP plan จริง แบบอ่านอย่างเดียว",
                        "/livehistory (/bitgetledger) — ประวัติ Position ปิดจริง 7 วัน, net PnL",
                        "/livefills — Fill เข้า/ออกจริง 7 วัน + fee / order ID",
                        "/liveorders — Order history จริง 7 วัน",
                        "/stats — ภาพรวมบอท: โหมด, สถานะ Position, PnL, Win rate, TP/SL และรายการปิดล่าสุด",
                        "/logic — กลยุทธ์ 3 Engines, Council, AEGIS, Entry/SL/TP และ Risk (read-only)",
                        "/councilstats /statssk — Council stats",
                        "/engines — ผลแยก Engine · LIVE",
                        "/trades — 10 ไม้ล่าสุด · LIVE",
                        "/trade 1 — ข้อมูลเข้าและเหตุผลออก · LIVE",
                        "/perf — ผลงานรวมแบบ Round trip: Avg Win/Loss, Profit Factor, Expectancy (R), MAE/MFE และ Entry Health",
                        "Gross R:R — ตรวจโครงสร้าง SL/TP ก่อนหัก Fee; Net R:R — ผลจริงหลังหัก Entry/Exit Fee จาก Exchange เมื่อข้อมูล Fill ครบ",
                        "/symbolstats — แยกผลการเทรดตาม Symbol เช่น BTC, XAU, SOL และ CL",
                        "/exitstats — แยกผลตามประเภทการออก: TP1 partial, TP2, SL, Runner Exit และ Exchange",
                        "/excursion — ค่าเฉลี่ย MAE/MFE (หน่วย R) จากข้อมูลราคาที่บันทึกระหว่างถือ Position",
                        "/healthstats — เปรียบเทียบผลลัพธ์ตาม Entry Health: HEALTHY, CAUTION และ WEAK",
                        "/aegis (หรือ /risk) — AEGIS M5 risk และสถานะแหล่งข้อมูล",
                        "/calendar — เหตุการณ์ที่โหลดไว้ (UTC)",
                        "/aegisstats — จำนวนสัญญาณ/การบล็อกและการออก PAPER",
                        "",
                        "🧹 DATA MANAGEMENT",
                        "/restats — รีเซ็ตช่วงเริ่มของรายงาน Trade Stats เริ่มนับใหม่จากศูนย์",
                        "⚠️ /restats ไม่ปิด Position ไม่เปลี่ยนยอด PAPER และไม่ลบ Ledger หรือ Risk history",
                        "",
                        "ℹ️ ส่งคำสั่งใดคำสั่งหนึ่งในแชตนี้เพื่อเรียกดูรายงาน",
                        "คำสั่งรายงานเป็นการอ่านข้อมูล ไม่เปลี่ยน Logic หรือคำสั่งซื้อขาย",
                    ])
                    queue.put_nowait({"kind": "text", "text": help_text})
                elif command == "/logic":
                    report = strategy_logic_text(
                        symbols, paper, council_active, max_positions, leverage, margin,
                        risk_usdt, float(paper_account["starting_balance"]), exchange_id,
                        {symbol: bot._required_quality() for symbol, bot in bots.items()},
                    )
                    chunk = ""
                    for line in report.splitlines():
                        if chunk and len(chunk) + len(line) + 1 > 3500:
                            queue.put_nowait({"kind": "text", "text": chunk})
                            chunk = ""
                        chunk += ("\n" if chunk else "") + line
                    if chunk:
                        queue.put_nowait({"kind": "text", "text": chunk})
                elif command in {"/livecheck", "/livehistory", "/bitgetledger", "/livefills", "/liveorders"}:
                    if exchange_id != "bitget":
                        queue.put_nowait({"kind":"text","text":"Bitget report unavailable: configured exchange is not Bitget."})
                        continue
                    command_kind={"/livecheck":"check","/livehistory":"history","/bitgetledger":"history","/livefills":"fills","/liveorders":"orders"}[command]
                    report=await real_history.read(command_kind,allow_live_read=not paper)
                    logger.info("%s",real_history.audit_line(report))
                    for chunk in real_history.chunks(real_history.render(report,"Adaptive")):
                        queue.put_nowait({"kind":"text","text":chunk})
                elif command in {"/balance", "/rebalance"}:
                    try:
                        report = await asyncio.to_thread(bitget_real_balance_text, paper, command == "/rebalance")
                    except Exception as exc:
                        logger.warning("[BITGET BALANCE] lookup failed: %s", type(exc).__name__)
                        report = "⚠️ Bitget REAL BALANCE unavailable — API read failed. ไม่สามารถยืนยันยอดเงินจริงได้ กรุณาตรวจสอบ API หรือการเชื่อมต่อ (ไม่ใช่ยอด 0 USDT)"
                    # Telegram's text limit is 4096 characters; keep lines intact.
                    chunk = ""
                    for line in report.splitlines():
                        if chunk and len(chunk) + len(line) + 1 > 3500:
                            queue.put_nowait({"kind": "text", "text": chunk})
                            chunk = ""
                        chunk += ("\n" if chunk else "") + line
                    if chunk:
                        queue.put_nowait({"kind": "text", "text": chunk})
                elif command in {"/aegis", "/risk", "/guardian"}:
                    lines = ["🛡 AEGIS V2.2 · EMERGENCY COUNCIL | V2 HARD GATES","Critical cooldown 15m + two stable M5 · full-close cooldown 30m"]
                    lines += [f"{name}: {status}" for name,status in source_report().items()]
                    lines += [f"{symbol.split('/')[0]}: {value.status()} | shock cooldown {max(0,aegis_cooldowns.get(symbol,0)-time.time())/60:.1f}m | post-close {max(0,bots[symbol].symbol_pause_until-time.time())/60:.1f}m" + (" | STALE" if value.start and time.time()-value.start>=600 else "") for symbol,value in aegis_status.items()]
                    for symbol,value in aegis_shadow.items():
                        lines.append(f"{symbol.split('/')[0]} SHADOW: {value.shock.score}/100 | 24H={value.reason} | Wick Watch={'YES' if value.wick_watch else 'NO'}")
                    lines += [f"{symbol.split('/')[0]} EMERGENCY: {state.mode} | {state.reason} | score={state.score}/100" for symbol,state in emergency_states.items()]
                    if not aegis_status: lines.append("Waiting for closed M5 data")
                    queue.put_nowait({"kind":"text","text":"\n".join(lines)[:3900]})
                elif command == "/calendar":
                    now = time.time()
                    lines = ["📅 AEGIS CALENDAR · UTC"] + [f"{k}: {v}" for k,v in source_report().items()]
                    for event in sorted(all_aegis_events(), key=lambda e:e.at):
                        if now-1800 <= event.at <= now+14*86400 and len(lines)<25:
                            lines.append(f"{datetime.fromtimestamp(event.at,timezone.utc):%m-%d %H:%M} | {event.scope} | {event.title}")
                    if len(lines)==1+len(aegis_sources): lines.append("No loaded events in next 14 days; not proof of low risk.")
                    queue.put_nowait({"kind":"text","text":"\n".join(lines)[:3900]})
                elif command in {"/aegisstats", "/guardianstats"}:
                    rows = [r for r in _trade_analytics(report_trades) if str(r["close"].get("reason","")).startswith("AEGIS_")]
                    lines = ["🛡 AEGIS V2.2 STATS · session counters (since restart)","paper_block = actual eligible candidate vetoes, NOT market-risk scans; V2.1 comparison counts are SHADOW only"] + [f"{k}: {v}" for k,v in aegis_counts.items()]
                    if rows: lines.extend(_performance_report(rows,"AEGIS CLOSED POSITIONS · retained ledger"))
                    lines.append("No counterfactual SL avoidance or false-exit estimate inferred.")
                    queue.put_nowait({"kind":"text","text":"\n".join(lines)})
                elif command == "/stats":
                    queue.put_nowait({
                        "kind": "text",
                        "text": council_stats_report(report_trades),
                    })
                elif command == "/healthstats":
                    completed = [item for item in health_history if item.get("stage") == "EXIT"]
                    groups = {"HEALTHY": [], "CAUTION": [], "WEAK": []}
                    for item in completed:
                        score = int(item.get("entry_health_score", item.get("health_score", 0)))
                        bucket = "HEALTHY" if score >= 80 else "CAUTION" if score >= 60 else "WEAK"
                        groups[bucket].append(float(item.get("exit_pnl", 0.0) or 0.0))
                    lines = ["ADAPTIVE POSITION HEALTH STATS", "Closed positions: {}".format(len(completed))]
                    for bucket, values in groups.items():
                        wins = sum(1 for value in values if value > 0)
                        avg = sum(values) / len(values) if values else 0.0
                        lines.append("{}: {} trades | Win rate {:.1f}% | Avg PnL ${:+.2f}".format(
                            bucket, len(values), wins / len(values) * 100.0 if values else 0.0, avg
                        ))
                    lines.append("Entry health vs final exit PnL. Monitor-only; no order impact.")
                    queue.put_nowait({"kind": "text", "text": "\n".join(lines)})
                elif command == "/perf":
                    rows = _trade_analytics(report_trades)
                    report = _performance_report(rows, "📊 ADAPTIVE SMC OVERALL PERFORMANCE")
                    excursions = [row for row in rows if row.get("mae_r") is not None and row.get("mfe_r") is not None]
                    avg_mae = sum(row["mae_r"] for row in excursions) / len(excursions) if excursions else 0.0
                    avg_mfe = sum(row["mfe_r"] for row in excursions) / len(excursions) if excursions else 0.0
                    health_scores = [row["entry_health_score"] for row in rows if row.get("entry_health_score", 0) > 0]
                    avg_health = sum(health_scores) / len(health_scores) if health_scores else 0.0
                    report += ["Avg MAE: {:.3f}R · Avg MFE: {:.3f}R".format(avg_mae, avg_mfe), "Avg Entry Health: {:.1f}/100 · Samples: {}".format(avg_health, len(health_scores)), "Excursion samples: {}".format(len(excursions)), "PnL includes TP1 partials + final close; Gross R is structural/performance before fees; Net R is shown only for round trips with complete exchange entry+exit fee data."]
                    queue.put_nowait({"kind": "text", "text": "\n".join(report)})
                elif command == "/symbolstats":
                    rows = _trade_analytics(report_trades)
                    report = ["📈 PERFORMANCE BY SYMBOL"]
                    for symbol in sorted({row["symbol"] for row in rows}):
                        selected = [row for row in rows if row["symbol"] == symbol]
                        report.extend(_performance_report(selected, symbol.split("/")[0]))
                    if not rows: report.append("No completed round trips in ledger.")
                    queue.put_nowait({"kind": "text", "text": "\n".join(report)})
                elif command == "/exitstats":
                    rows = _trade_analytics(report_trades)
                    buckets = {}
                    for row in rows: buckets.setdefault(_exit_bucket(row["close"].get("reason")), []).append(row)
                    tp1_events = [{"pnl": float(item.get("pnl", 0) or 0),
                        "gross_pnl": float(item.get("gross_pnl", item.get("pnl", 0)) or 0),
                        "r": float(item.get("r_multiple", 0) or 0),
                        "gross_r": float(item.get("gross_r_multiple", item.get("r_multiple", 0)) or 0),
                        "fee_data_complete": bool(item.get("fee_data_complete", False)),
                        "net_pnl": float(item.get("pnl", 0) or 0) if item.get("fee_data_complete") else None,
                        "net_r": float(item.get("r_multiple", 0) or 0) if item.get("fee_data_complete") else None}
                        for item in report_trades if item.get("event") == "PARTIAL" and item.get("reason") == "TP1"]
                    report = ["🎯 PERFORMANCE BY EXIT TYPE"]
                    if tp1_events: report.extend(_performance_report(tp1_events, "TP1 PARTIAL EVENTS"))
                    for bucket in ("TP1", "TP2", "SL", "RUNNER EXIT", "EXCHANGE"):
                        selected = buckets.get(bucket, [])
                        if selected: report.extend(_performance_report(selected, bucket + " FINAL"))
                    for bucket in sorted(set(buckets) - {"TP1", "TP2", "SL", "RUNNER EXIT", "EXCHANGE"}):
                        report.extend(_performance_report(buckets[bucket], bucket))
                    if not rows and not tp1_events: report.append("No completed round trips in ledger.")
                    report.append("TP1 is shown as partial-exit events; other FINAL rows include all partial PnL in the round trip.")
                    queue.put_nowait({"kind": "text", "text": "\n".join(report)})
                elif command == "/excursion":
                    rows = [row for row in _trade_analytics(report_trades) if row.get("mae_r") is not None and row.get("mfe_r") is not None]
                    avg_mae = sum(row["mae_r"] for row in rows) / len(rows) if rows else 0.0
                    avg_mfe = sum(row["mfe_r"] for row in rows) / len(rows) if rows else 0.0
                    report = ["📐 MAE / MFE ANALYSIS", "Completed trades with excursion data: {}".format(len(rows)), "Average MAE: {:.4f}R".format(avg_mae), "Average MFE: {:.4f}R".format(avg_mfe), "MAE/MFE sampled from observed mark prices while positions are open.", "Legacy trades without excursion tracking are excluded."]
                    queue.put_nowait({"kind": "text", "text": "\n".join(report)})
                elif command == "/restats":
                    reset_stats_metadata(stats_meta,stats_meta_path,time.time())
                    stats_started_at=stats_meta["started_at"]
                    report_trades=reporting_trades(trades,stats_started_at)
                    logger.info("[COUNCIL STATS] MANUAL RESET | since=%s | account and positions unchanged",datetime.fromtimestamp(stats_started_at,timezone.utc).isoformat())
                    queue.put_nowait({
                        "kind": "text",
                        "text": "♻️ Adaptive Council stats reset\nTrades: 0\nWin rate: 0%\nNet PnL: $0.00\nOpen positions were NOT closed.",
                    })
        except Exception as error:
            logger.warning("Telegram polling: %s", error)

    blocked_external: set[str] = set()
    last_history_sync=0.0

    def report_v10():
        try:
            for item in list(adaptive_v10_shadow.diagnostics(trades))[-10:]:
                logger.info("[V10 VERIFIED AUDIT] %s",json.dumps(item))
        except Exception:
            logger.warning("[V10] history unavailable")
    if not paper:
        report_v10()
        try:
            logger.info("[TRADE JOURNAL] ready | %d positions | /engines /trades /trade",len(trade_journal.groups(trades)))
            trade_journal.summary(trades)
            trade_journal.detail(trades,"/trade",[])
        except Exception:logger.exception("[TRADE JOURNAL] render failed")

    async def sync_closed_history():
        nonlocal last_history_sync
        if paper or exchange_id!="bitget" or live is None or time.monotonic()-last_history_sync<60:
            return
        last_history_sync=time.monotonic()
        pending=[t for t in trades if t.get("event")=="CLOSE" and t.get("accounting_version")=="live_provisional" and not t.get("exchange_round_trip")]
        for event in pending[-4:]:
            try:
                data=await asyncio.to_thread(live.fetch_confirmed_round_trip,event["symbol"],event["direction"],event["opened_at"],event["initial_size"],event["actual_entry_price"])
                if data and not any((t.get("exchange_round_trip") or {}).get("exchange_position_id")==data["exchange_position_id"] for t in trades):
                    event["exchange_round_trip"]=data
                    event["accounting_version"]="live_verified"
                    save_json(ledger_path,trades[-2000:])
                    report_v10()
            except Exception as exc:
                logger.warning("Bitget history sync pending: %s",type(exc).__name__)

    async def reconcile_live_position(symbol: str, bot: TradingBot, live_price: float = 0.0) -> bool:
        """Reconcile local state against the selected exchange; returns True if this cycle should stop."""
        if paper or live is None:
            return False
        if bot.live_pending or bot.simple_gap or (bot.position and not bot.position.council_origin):
            blocked_external.add(symbol)
            logger.error("[%s] LIVE state requires manual reconciliation; exchange writes blocked",symbol)
            return True
        try:
            expected_direction = None  # detect both hedge sides, never ignore external opposite exposure
            if exchange_id == "bitget":
                pos = await asyncio.to_thread(live.fetch_open_position, symbol, expected_direction)
            else:
                pos = await asyncio.to_thread(live.fetch_open_position, symbol)
        except Exception as error:
            logger.error("[%s] live reconcile failed; blocking entries until exchange state is verified: %s", symbol, error)
            blocked_external.add(symbol)
            return True

        if bot.position_open:
            if pos is None:
                position_before_reconcile = bot.position
                confirmed=None
                if exchange_id=="bitget":
                    p=bot.position
                    try:
                        confirmed=await asyncio.to_thread(live.fetch_confirmed_round_trip,symbol,p.direction,p.opened_at,p.initial_size,p.actual_entry_price or p.entry)
                    except Exception as exc:
                        logger.warning("[%s] history lookup unavailable: %s",symbol,type(exc).__name__)
                    if confirmed is None or any((t.get("exchange_round_trip") or {}).get("exchange_position_id")==confirmed.get("exchange_position_id") for t in trades):
                        logger.warning("[%s] PENDING RECONCILIATION — waiting for confirmed exchange history",symbol)
                        blocked_external.add(symbol)
                        return True
                event = bot.reconcile_exchange_closed(live_price, "EXCHANGE_CLOSED", confirmed)
                record_event(event)
                record_position_health(
                    symbol, position_before_reconcile, live_price,
                    latest_indicators.get(symbol, {}), "EXIT", event,
                )
                blocked_external.discard(symbol)
                logger.warning("[%s] local position reconciled flat from exchange", symbol)
                return True
            if exchange_id != "bitget":
                return False
            # Recovery must not assume that a persisted order ID is still valid.
            try:
                side = bot.position.direction.lower()
                actual_size = abs(float(pos.get("contracts") or 0)) * abs(float(pos.get("contractSize") or 1))
                if str(pos.get("side") or "").lower() != side or abs(actual_size - bot.position.size) > max(1e-9, bot.position.size * 1e-6):
                    raise RuntimeError("position direction/size differs from trusted state")
                attached = await asyncio.to_thread(live.fetch_attached_sl_tp, symbol, side)
                if not attached or not attached.get("sl") or not attached.get("algo_id"):
                    raise RuntimeError("exchange SL not confirmed")
                if not attached.get("tp") or abs(float(attached["tp"])-bot.position.tp2)>max(1e-9,abs(bot.position.tp2)*1e-6):
                    raise RuntimeError("exchange TP2 differs from trusted state or is missing")
                if abs(float(attached["sl"]) - bot.position.sl) > max(1e-9, abs(bot.position.sl) * 1e-6):
                    raise RuntimeError("exchange SL differs from trusted state")
                p=bot.position
                actual_entry=float(pos.get("entryPrice") or 0)
                if actual_entry<=0 or not math.isclose(actual_entry,p.actual_entry_price or p.entry,rel_tol=1e-5):
                    raise RuntimeError("Exchange average entry differs from trusted fill")
                changed=p.entry!=actual_entry
                if changed:
                    p.signal_entry=p.signal_entry or p.entry
                    p.entry=p.actual_entry_price=actual_entry
                    p.initial_risk_usdt=abs(actual_entry-p.initial_sl)*p.initial_size+p.entry_fee_usdt+p.initial_sl*p.initial_size*p.paper_fee_rate
                info=pos.get("info") or {}
                def actual_num(key):
                    val=info.get(key)
                    if val in (None,""):return None
                    out=float(val)
                    return out if math.isfinite(out) else None
                snapshot={"margin_mode":info.get("marginMode"),"leverage":actual_num("leverage"),"margin":actual_num("marginSize"),"mark":actual_num("markPrice"),
                          "unrealized":actual_num("unrealizedPL"),"funding":actual_num("totalFee"),"fees":actual_num("deductedFee"),"gross_realized":actual_num("achievedProfits"),"observed_at":time.time()}
                p.exchange_snapshot=snapshot
                if not p.entry_fill_verified:
                    try:
                        fill=await asyncio.to_thread(live.match_open_fills,symbol,p.direction,p.opened_at,p.initial_size,actual_entry,p.exchange_order_id)
                        if fill:
                            p.exchange_order_id=fill["order_id"];p.entry_fill_verified=True
                            if p.size==p.initial_size:
                                p.entry_fee_usdt=p.entry_fee_remaining_usdt=p.fees_paid_usdt=float(fill["fee"])
                                p.fee_data_complete=True
                            changed=True
                    except Exception as exc:
                        logger.warning("[%s] open fill history pending: %s",symbol,type(exc).__name__)
                p.sl_algo_id=str(attached["algo_id"])
                bot.save_state()
                for row in trades:
                    if row.get("event")=="OPEN" and row.get("position_id")==bot._position_id(p):
                        correction=dict(signal_entry=p.signal_entry or row.get("signal_entry"),entry=p.entry,actual_entry_price=p.actual_entry_price,entry_fee_usdt=p.entry_fee_usdt,entry_fill_verified=p.entry_fill_verified,fee_data_complete=p.fee_data_complete,exchange_order_id=p.exchange_order_id,initial_risk_usdt=p.initial_risk_usdt)
                        if any(row.get(k)!=v for k,v in correction.items()):
                            row.update(correction);save_json(ledger_path,trades)
                        break
                if changed:
                    logger.info("[LIVE FILL RECONCILED] %s actual entry=%.8f | fee=%s | fill history verified=%s",symbol,p.entry,p.entry_fee_usdt if p.fee_data_complete else "PENDING",p.entry_fill_verified)
                if snapshot["margin_mode"]!="crossed" or snapshot["leverage"]!=20:
                    logger.warning("[LIVE LEGACY POSITION] %s margin=%s leverage=%s; unchanged until flat",symbol,snapshot["margin_mode"],snapshot["leverage"])
            except Exception as error:
                logger.error("[%s] recovery safety block: %s", symbol, error)
                blocked_external.add(symbol)
                return True
            blocked_external.discard(symbol)
            return False

        if pos is None:
            blocked_external.discard(symbol)
            return False

        # Without a trusted local journal, a stop/target alone cannot establish
        # the original risk, whether TP1 already executed, or ownership.
        # Quarantine instead of fabricating a new position or closing it.
        if symbol not in blocked_external:
            logger.error("[%s] exchange position without trusted local state; manual recovery required; new entries blocked", symbol)
        blocked_external.add(symbol)
        return True

    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(signum, stop.set)
        except NotImplementedError:
            pass

    async def history_startup_audit():
        # Bounded once; no user data values in logs, does not delay scanning.
        for kind in ("check","history","fills","orders"):
            try:
                report=await real_history.read(kind,allow_live_read=not paper)
                logger.info("%s",real_history.audit_line(report))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("[BITGET REAL REPORT] startup %s failed: %s",kind,type(exc).__name__)
    history_task=asyncio.create_task(history_startup_audit()) if exchange_id=="bitget" else None
    telegram_task = asyncio.create_task(telegram_worker()) if telegram_enabled else None
    logger.info("Adaptive V9.3H-SK | build=%s | mode=%s | symbols=%s | BTC V9.3 Simple | XAU/SOL SK Quality | CL V9.2 Strict | max=%s",BUILD_ID,mode_text,",".join(symbols),max_positions)
    if telegram_enabled:
        if epoch_created and paper:
            queue.put_nowait({"kind":"text","text":f"♻️ Adaptive Council — NEW PAPER ACCOUNT\nStarting balance: ${paper_account['starting_balance']:.2f} | Trades: 0 | Open positions: 0\nOld PAPER history and positions archived; no real order placed.\n/stats · /councilstats"})
        queue.put_nowait({"kind":"text","text":f"🤖 Adaptive {'COUNCIL ACTIVE' if council_active else 'V9.3H-SK'} — {mode_text}\nSymbols: {', '.join(symbols)}\nBTC: V9.3 Simple 4H/M15 · TP {'1.8R' if paper else '1.15–1.35R 100%'}\nSOL/XAU: H1 Special K + 4H bias · SL 1.5 ATR · {'TP1 1.5R (50%) / TP2 2.5R' if paper else 'TP 1.15–1.35R 100%'} (new entries)\nSOL ADX≥22 CHOP≤50 · Cost≤{0.20 if paper else 0.25}R · XAU RVOL≥1.10 · Cost≤{0.22 if paper else 0.25}R\nCL: V9.2 Strict · {'TP1 1.35R / TP2 2.10R' if paper else 'TP 1.15–1.35R 100% | Min Net RR 0.70 all engines'} · Cost≤{0.18 if paper else 0.25}R\n{('Margin caps Simple/V8.4 '+str(margin)+'; SK/strict '+str(margin*.5)) if paper else ('Cross '+str(leverage)+'x | target ${}'.format(margin*leverage)+' | margin cap ${}'.format(margin)+' | SL risk cap ${}'.format(adaptive_risk_guard.effective_live_cap(os.getenv('COUNCIL_LIVE_MAX_LOSS_USDT','5'))))} · Max {max_positions} · existing active positions retain SL/TP\nAEGIS V2.2 Emergency Council · NORMAL / ELEVATED / CRITICAL · critical 15m + stable recovery · post-close 30m · AEGIS separate\n/stats · /councilstats · /logic · /help"})

    # First live reconciliation before any scanner is allowed to open a trade.
    if not paper:
        for symbol, bot in bots.items():
            await reconcile_live_position(symbol, bot, 0.0)

    last_5m_bar: dict[str, object] = {}
    last_signal_sent: dict[str, float] = {}
    last_signal_signature: dict[str, str] = {}
    signal_alert_cooldown = max(300, int(os.getenv("TG_SIGNAL_MIN_INTERVAL_SECONDS", "900")))
    # Routine Railway View Logs status is throttled; strategy checks run once per closed M5 candle.
    last_status_log: dict[str, float] = {}
    status_log_interval = max(60, int(os.getenv("STATUS_LOG_INTERVAL_SECONDS", "300")))

    def log_status(symbol: str, message: str, *args) -> None:
        now = time.monotonic()
        if now - last_status_log.get(symbol, 0.0) >= status_log_interval:
            logger.info(message, *args)
            last_status_log[symbol] = now

    disabled: set[str] = set()
    tf_cache: dict[tuple[str, str], list] = {}
    tf_bucket: dict[tuple[str, str], int] = {}

    async def get_closed_cached(symbol: str, tf: str, limit: int, bucket_seconds: int):
        key = (symbol, tf)
        bucket = int(time.time() // bucket_seconds)
        cached = tf_cache.get(key)
        if cached is not None and tf_bucket.get(key) == bucket:
            return cached
        raw = await connector.fetch_ohlcv(symbol, tf, limit)
        if len(raw) < 3:
            return cached or []
        closed = list(raw[:-1])
        if not closed:
            return cached or []
        old_last = timestamp(cached[-1]) if cached else None
        new_last = timestamp(closed[-1])
        tf_cache[key] = closed
        if cached is None or new_last != old_last:
            tf_bucket[key] = bucket
        return closed

    from trading.adaptive_v10_live import Gate
    v10_gate=Gate()
    if not paper:logger.info("[LIVE RISK TIERS] NORMAL=$2.00 CAUTION=$1.50 DEFENSIVE=$1.00 ONE_ENTRY=$1.00 PROTECT=BLOCK | existing positions unchanged")
    if not paper:logger.info("[V11.1 LIVE] 3/5 independent, 2 strong | E4 Breakout + E5 Auction | SOL V8.4 strong confirmation")
    if not paper:logger.info("[V10 LIVE] independent families >=2 | extension and prior level veto | elevated M5 retest")
    live_guard_risk = 0.
    live_entry_manual = False
    manual_status_logged = False
    def evaluate_account_guard(equity):
        nonlocal live_guard_risk, manual_status_logged
        now=time.time()
        peak=max(float(paper_account.get("v92_peak_equity",equity)),equity)
        old=paper_account.get("adaptive_risk_guard_v2",{})
        decision=adaptive_risk_guard.evaluate(equity,peak,now,old)
        if old!=decision.state or peak!=paper_account.get("v92_peak_equity"):
            updated=dict(paper_account,v92_peak_equity=peak,adaptive_risk_guard_v2=decision.state)
            save_json(paper_account_path,updated)
            paper_account.update(updated)
        live_guard_risk=decision.risk
        if old!=decision.state or not getattr(evaluate_account_guard,"reported",False):
            evaluate_account_guard.reported=True
            message=(f"ADAPTIVE RISK GUARD V2 | {decision.mode} | equity=${equity:.2f} peak=${peak:.2f} "
                     f"DD={decision.drawdown:.2%} | risk=${decision.risk:.2f} | max positions={decision.max_positions} "
                     f"| {decision.reason}")
            logger.info("[%s]",message)
            if telegram_enabled:queue.put_nowait({"kind":"text","text":message})
        if not manual_status_logged and adaptive_risk_guard.one_entry_available(paper_account,now):
            manual_status_logged=True
            message=("ADAPTIVE RISK GUARD | ONE ENTRY AUTHORIZED | next eligible setup only | "
                     "max one attempt, risk <= $1 | expires 2026-12-31 15:32 KST | base guard unchanged")
            logger.info("[%s]",message)
            if telegram_enabled:queue.put_nowait({"kind":"text","text":message})
        return decision

    def portfolio_snapshot(symbol, side, aegis_block, now_utc, fresh):
        nonlocal live_entry_manual,live_guard_risk
        live_entry_manual=False
        cash=float(paper_account.get("starting_balance",1000.))+float(paper_account.get("realized_pnl",0.))
        equity=cash;used=0.
        for ss,bb in bots.items():
            pp=bb.position
            if not pp:continue
            mark=float(prices.get(ss,pp.entry));sg=1 if pp.direction=="LONG" else -1
            equity+=sg*(mark-(pp.actual_entry_price or pp.entry))*pp.size-pp.entry_fee_remaining_usdt-mark*pp.size*(pp.paper_fee_rate+pp.paper_slippage)
            if bb.is_simple or pp.entry_build in {BUILD_ID,PREVIOUS_BUILD}:equity+=pp.funding_total
            used+=pp.entry*pp.size/max(1,leverage)
        if not paper:
            if not live_enabled:return 0.,0.,0.,"LIVE_STANDBY"
            if any(b.live_pending or b.simple_gap for b in bots.values()) or blocked_external:
                return 0.,0.,0.,"LIVE_RECONCILIATION_REQUIRED"
            try:
                available,equity=live.fetch_account_snapshot()
                live.verify_account_positions({ss:(bb.position.direction,bb.position.size) for ss,bb in bots.items() if bb.position})
                # Free collateral already excludes reserved position margin.
                cash=available;used=0.
            except Exception:
                logger.exception("[LIVE] account snapshot failed; entry blocked")
                return 0.,0.,0.,"LIVE_BALANCE_UNAVAILABLE"
        slot_limit=max_positions
        if paper:
            peak=max(float(paper_account.get("v92_peak_equity",equity)),equity)
            if peak>float(paper_account.get("v92_peak_equity",0.)):
                paper_account["v92_peak_equity"]=peak;save_json(paper_account_path,paper_account)
        else:
            try:
                decision=evaluate_account_guard(equity)
                decision,live_entry_manual=adaptive_risk_guard.one_entry_decision(
                    decision,paper_account,time.time(),sum(int(b.position_open) for b in bots.values()),
                    adaptive_risk_guard.effective_live_cap(os.getenv("COUNCIL_LIVE_MAX_LOSS_USDT","5")))
                live_guard_risk=decision.risk
                slot_limit=min(max_positions,decision.max_positions)
            except Exception:
                logger.exception("[LIVE] risk guard state unavailable; entry blocked")
                return 0.,0.,0.,"LIVE_RISK_GUARD_UNAVAILABLE"
        day=int(time.time()//86400)*86400
        daily=sum(float(r.get("pnl",0)) for r in trades if r.get("event") in {"PARTIAL","CLOSE"} and float(r.get("timestamp",0))>=day)
        daybase=(cash if paper else equity)-daily
        if paper:
            loss_reason="PASS" if daybase>0 and daily>-.02*daybase and equity>.98*daybase and equity>.85*peak else "LOSS_GUARD"
        else:
            loss_reason=decision.reason
        base=simple_asset(symbol)
        correlated=base in {"BTC","SOL"} and side and any(bb.position and simple_asset(ss) in {"BTC","SOL"} and ss!=symbol and bb.position.direction==side for ss,bb in bots.items())
        fx_ok=base not in {"XAU","XAG","CL","WTI","BRENT"} or fx_open(now_utc)
        checks=[(fresh,"STALE"),(fx_ok,"MARKET_CLOSED"),(loss_reason=="PASS",loss_reason),(bots[symbol].position_open or time.time()>=bots[symbol].symbol_pause_until,"POST_EXIT_COOLDOWN"),(not aegis_block,"AEGIS"),(symbol not in blocked_external,"EXTERNAL_POSITION"),(not correlated,"CORRELATED_CRYPTO"),(sum(int(bb.position_open) for bb in bots.values())<slot_limit,"MAX_POSITIONS")]
        why=next((name for ok,name in checks if not ok),"PASS")
        return cash,equity,used,why

    def candidate_shield(symbol,engine,side,bar,stage,shock,events,base_why,eligible):
        now=time.time()
        if shock.fresh and not 0<=now-(shock.start+aegis.BAR)<aegis.BAR:
            from dataclasses import replace
            shock=replace(shock,fresh=False,reason="STALE_M5_AT_DECISION")
        # Re-read calendars and headlines at actual candidate decision time, not before awaits.
        events=aegis.active_events(all_aegis_events(),symbol,now)
        decision=aegis.directional_shield(shock,events,side,now,aegis_cooldowns.get(symbol,0))
        preview=aegis_shadow.get(symbol)
        if eligible and side in {"LONG","SHORT"} and base_why=="PASS" and preview and preview.available and 0<=now-(preview.shock.start+aegis.BAR)<aegis.BAR:
            key=(symbol,engine,stage); signature=(int(bar),side)
            if aegis_shadow_candidate_seen.get(key)!=signature:
                aegis_shadow_candidate_seen[key]=signature
                candidate=aegis_v21.adaptive_shield(preview,events,side,now,aegis_shadow_cd.get(symbol,0))
                aegis_counts["shadow_compared"]+=1
                if candidate.blocked!=decision.blocked:
                    aegis_counts["shadow_veto_only" if candidate.blocked else "active_veto_only"]+=1
                    logger.info("[AEGIS V2.1 | SHADOW VOTE] %s %s %s active=%s shadow=%s wick=%s | NO ORDER CHANGE",symbol,engine,side,decision.reason,candidate.reason,preview.wick_watch)
        if eligible and side in {"LONG","SHORT"} and decision.blocked and base_why=="PASS":
            key=(symbol,engine,stage)
            signature=(int(bar),side)
            if aegis_seen.get(key)!=signature:
                aegis_seen[key]=signature;aegis_counts["would_block"]+=1;aegis_counts["paper_block"]+=1
                logger.info("[AEGIS V2 | CANDIDATE_VETO] %s %s %s %s | %s | %s | cooldown %.1fm",symbol,engine,stage,side,decision.reason,shock.status(),max(0,decision.cooldown_until-time.time())/60)
        return decision.blocked,decision.reason

    sk_history=SKHistory(connector,market_data_dir)
    async def sk_history_worker():
        while not stop.is_set():
            boundary=int(time.time()//3600)*3600
            for symbol in symbols:
                if simple_asset(symbol) not in SK_RULES:continue
                try:
                    rows=sk_history.snapshot(symbol)
                    gap=any(b[0]-a[0]!=3600000 and (symbol.startswith("SOL/") or (b[0]-a[0]<=7200000 and b[0]>=1000*(boundary-86400))) for a,b in zip(rows,rows[1:]))
                    if len(rows)>=924 and rows[-1][0]//1000+3600==boundary and not gap:continue
                    rows=await sk_history.refresh(symbol,boundary)
                    logger.info("[V9.3H-SK | HISTORY] %s H1 closed=%s last=%s gaps=%s",symbol,len(rows),rows[-1][0] if rows else "-",sum(b[0]-a[0]!=3600000 for a,b in zip(rows,rows[1:])))
                except asyncio.CancelledError:raise
                except Exception as exc:logger.warning("[V9.3H-SK | HISTORY] %s WAIT %s",symbol,type(exc).__name__)
            await asyncio.sleep(60)
    # Candidate opinions are shared. Shadow is advisory; the serial PAPER runner alone may execute.
    def emergency_alert(symbol,state,opinions,checks,decision,position,candles,shock,mark,guard=""):
        # Market state and logging are independent of notification eligibility.
        old=emergency_announced.get(symbol,"NORMAL")
        has_position=bool(position and position.size>0)
        side=position.direction if has_position else getattr(decision,"side","NEUTRAL")
        label="RECOVERED" if state.mode=="NORMAL" else state.mode
        def vote_text(o):
            confirmed=o.fresh and checks.get(o.side,{}).get(o.family,False)
            if not state.elevated:return "NORMAL"
            if not confirmed:return "WAIT"
            if has_position and side in {"LONG","SHORT"}:return "HOLD" if o.side==side else "OPPOSE"
            return "CONFIRMED"
        detail=" | ".join(f"{o.version}={o.side if o.fresh else 'STALE'}:{vote_text(o)}" for o in opinions)
        if old!=state.mode and (has_position or simple_asset(symbol) not in {"XAU","XAG","CL","WTI","BRENT"} or fx_open(datetime.now(timezone.utc))):
            emergency_announced[symbol]=state.mode
            aegis_counts["emergency_transitions"]+=1
            logger.info("[AEGIS V2.2 | EMERGENCY] %s %s -> %s | %s %d/100 | %s | %s %s | guard=%s",symbol,old,label,state.reason,state.score,detail,decision.action if decision else "HOLD",decision.reason if decision else "NO_FRESH_REVIEW",guard)
        pid=bots[symbol]._position_id(position) if has_position else None
        send,next_state=aegis_alert_chart.alert_transition(emergency_position_alerted.get(symbol),pid,state.mode)
        if next_state is None:emergency_position_alerted.pop(symbol,None)
        else:emergency_position_alerted[symbol]=next_state
        if telegram_enabled and old!=state.mode and emergency_announced.get(symbol)==state.mode and not has_position:
            logger.info("[AEGIS | TELEGRAM] %s %s suppressed: no open position",symbol,label)
        if telegram_enabled and send and has_position:
            action=f"{decision.action} {decision.support}/{len(opinions)} | opposing={decision.opposing} | independent={decision.independent} | {decision.reason}" if decision else "HOLD / WAIT — no fresh review"
            text=f"🚨 AEGIS V2.2 {label} — {symbol.split('/')[0]} {side} ({'PAPER' if paper else 'LIVE'})\n{state.reason} · {state.score}/100 · {state.direction}\n"+detail.replace(" | ","\n")+f"\nCouncil: {action}\nGuard: {guard or 'native protection active'}\nCouncil decision is not a fill; AEGIS is not a voter. SL/TP remains active."
            item=aegis_alert_chart.make_message(symbol,position,mark,candles,shock,label,text,paper=paper)
            if item:
                queue.put_nowait(item)
                logger.info("[AEGIS | TELEGRAM] %s %s position-only chart queued",symbol,label)
    council_shadow=CouncilShadow()
    council_enabled=env_bool("COUNCIL_SHADOW_ENABLED",True)
    council_tasks={};council_seen={};council_alerted={}
    council_lock=asyncio.Semaphore(1)
    async def council_opinions(symbol,all5,base_close,price,*,live_entry=False):
        all15=await get_closed_cached(symbol,"15m",421,900)
        all1=await get_closed_cached(symbol,"1h",421,3600)
        all4=await get_closed_cached(symbol,"4h",421,14400) if simple_asset(symbol)=="BTC" else []
        sk_rows=sk_history.snapshot(symbol) if simple_asset(symbol) in SK_RULES else []
        if simple_asset(symbol) in SK_RULES and int(base_close)%3600==0:
            # Let the existing H1 refresh complete; don't fetch an extra copy.
            for _ in range(5):
                if sk_rows and int(sk_rows[-1][0])//1000+3600==int(base_close):break
                await asyncio.sleep(2)
                sk_rows=sk_history.snapshot(symbol)
        fee=float(os.getenv("PAPER_FEE_RATE","0.0006"));slip=float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001"))
        return await asyncio.to_thread(council_shadow.opinions,symbol,all5,all15,all1,all4,sk_rows,int(base_close),price,fee,slip,live_entry=live_entry)
    def queue_candidate_watch(symbol,base_close,ops,plans,vote,shock,fallback,*,emergency=None,checks=None,guard="N/A",shadow=False,engine_status=None):
        # Candidate/watch alerts are separate from actual entry fills and from
        # position-only AEGIS alerts. The caller owns existing alert dedup.
        item=council_watch_chart.make_message(symbol,tf_cache.get((symbol,"15m"),[]),int(base_close),
            ops,plans,vote,shock,emergency=emergency,checks=checks,guard=guard,
            shadow=shadow,fallback=fallback,engine_status=engine_status)
        queue.put_nowait(item)

    async def council_scan(symbol,all5,base_close,price,shock,events,cooldown_until):
        try:
            async with council_lock:
                if not 0<=time.time()-base_close<300:return
                ops=await council_opinions(symbol,all5,base_close,price)
                if not 0<=time.time()-base_close<300:return
                pos=bots[symbol].position
                pid=bots[symbol]._position_id(pos) if pos else None
                vote,independent,review=council_shadow.decisions(symbol,ops,int(base_close),shock,events,cooldown_until,pid,pos.direction if pos else None)
                opinions=" | ".join(f"{o.version}={o.side if o.fresh else 'STALE'}{'*' if o.candidate else '~' if not o.strong and o.side in ('LONG','SHORT') else ''}" for o in ops)
                if review:
                    council_health[symbol]=dict(position_id=pid,mode="SHADOW",action=review.action,support=review.support,oppose=review.opposing,independent=review.independent,votes=opinions,aegis=shock.score,aegis_direction=shock.direction,bar=int(base_close),reason=review.reason)
                    logger.info("[COUNCIL SHADOW | REVIEW] %s %s | %s | %s support=%d oppose=%d independent=%d | AEGIS=%s | %s | NO ORDER",symbol,pos.direction,opinions,review.action,review.support,review.opposing,review.independent,shock.status(),review.reason)
                    action=review.action
                    reason=review.reason
                    key=(symbol,pid,action,reason)
                    message=f"🛡 COUNCIL SHADOW | {symbol} {pos.direction}\n{opinions}\nReview: {action} ({review.opposing}/3 oppose) | {reason}\nAEGIS: {shock.score}/100 {shock.direction}\nAdvisory only: no order changed."
                    alert=action in ("REDUCE","EXIT")
                else:
                    logger.info("[COUNCIL SHADOW | SCAN] %s | %s | %s %s %d/3 independent=%d | %s | independent mode=%s | AEGIS=%s | NO ORDER",symbol,opinions,vote.action,vote.side,vote.support,vote.independent,vote.reason,independent.action,shock.status())
                    action=vote.action;reason=vote.reason
                    key=(symbol,vote.side,action,reason)
                    message=f"📡 COUNCIL SHADOW | {symbol} {vote.side}\n{opinions}\nCandidate: {vote.origin or 'MULTIPLE'} | {action} {vote.support}/3 | independent={vote.independent}\n{reason} | AEGIS {shock.score}/100\nAdvisory only: no order placed by Council."
                    alert=any(o.candidate for o in ops) and action in ("PASS","WATCH","VETO")
                ts=time.time()
                if telegram_enabled and alert and ts-council_alerted.get(key,0)>=1800:
                    council_alerted[key]=ts
                    # bounded deduplication; nothing is persisted to the account ledger.
                    if len(council_alerted)>256:
                        for k,v in list(council_alerted.items()):
                            if ts-v>1800:council_alerted.pop(k,None)
                    if review:
                        queue.put_nowait({"kind":"text","text":message})
                    else:
                        queue_candidate_watch(symbol,base_close,ops,council_shadow.plans.get(symbol,{}),vote,shock,message,
                            guard="NOT EVALUATED (shadow)",shadow=True)
        except asyncio.CancelledError:raise
        except Exception as exc:
            logger.warning("[COUNCIL SHADOW | UNAVAILABLE] %s %s",symbol,type(exc).__name__)
    if not paper:logger.info("[LOSS GUARD LIVE] 2 verified losses per engine / 4h origin pause | DD15 pause 6h then Defensive; DD20 protect")
    if not paper:logger.info("[COST LIVE] new entries single TP=1.15–1.35R gross close=100% | V8.4=0.20R SK/CL=0.25R all NetRR>=0.70")
    logger.info("[COUNCIL MODE] %s | %d entry sources | AEGIS separate (not a vote) | legacy positions unchanged", "ACTIVE "+mode_text if council_active else "SHADOW ONLY",3 if paper else 5)
    logger.info("[COUNCIL SHADOW] %s | legacy positions only when active | closed M5", "ENABLED" if council_enabled else "DISABLED")
    sk_task=asyncio.create_task(sk_history_worker())
    aegis_task = asyncio.create_task(aegis_feed_worker()) if aegis_mode != "off" else None
    telemetry_task = asyncio.create_task(heartbeat_loop(
        lambda: {"openPositions": sum(1 for item in bots.values() if item.position_open)}
    ))

    last_system_status_bucket = None
    last_risk_guard_bucket = None
    try:
        while not stop.is_set():
            try:
                flush_council_events()
            except Exception:
                logger.exception("[COUNCIL RECOVERY] ledger unavailable; pausing execution")
                await asyncio.sleep(5);continue
            await poll_commands()
            await sync_closed_history()
            now_utc = datetime.now(timezone.utc)
            # Observe account DD even if every position slot is occupied; entries
            # still require a fresh verified snapshot immediately before sizing.
            risk_bucket=int(time.time())//300
            if not paper and live_enabled and last_risk_guard_bucket!=risk_bucket:
                last_risk_guard_bucket=risk_bucket
                try:
                    _,risk_equity=await asyncio.to_thread(live.fetch_account_snapshot)
                    evaluate_account_guard(risk_equity)
                except Exception:
                    logger.exception("[LIVE] periodic risk guard observation unavailable")
            # Presentation only: existing closed-M5 scan and position monitor unchanged.
            bucket = int(time.time())//1800
            if last_system_status_bucket != bucket:
                last_system_status_bucket = bucket
                logger.info("[ADAPTIVE | SYSTEM STATUS 30M] %s | Council=%s | Open=%d | Symbols=%d | Scan=M5 | Position monitor=%ss | reconcile/SL/TP checks unchanged",
                            mode_text,"ACTIVE" if council_active else "SHADOW",sum(1 for item in bots.values() if item.position_open),len(symbols),position_monitor_interval)

            for symbol in symbols:
                if symbol in disabled:
                    continue
                try:
                    flush_council_events()
                    # M5 is the only execution/entry timeframe. No 1M candles are fetched.
                    try:
                        raw_5m = await connector.fetch_ohlcv(symbol, "5m", 421 if paper else 578)
                    except (ccxt.NetworkError, ccxt.BadRequest, asyncio.TimeoutError):
                        raw_5m = await connector.fetch_ohlcv(symbol, "5m", 180)
                    if len(raw_5m) < 80:
                        logger.debug("[%s] M5 warmup %d/80", symbol, len(raw_5m))
                        continue
                    quote_received=time.monotonic()
                    all5 = list(raw_5m[:-1])
                    closed_5m = all5[-179:]
                    if not closed_5m:
                        continue
                    latest_candles[symbol] = closed_5m
                    bar_ts = timestamp(closed_5m[-1])
                    live_price = field(raw_5m[-1], "close", 4) or 0.
                    prices[symbol] = live_price
                    bot = bots[symbol]
                    quote_current=0<=time.time()-aegis.epoch(timestamp(raw_5m[-1]))<300 and math.isfinite(live_price) and live_price>0
                    if (council_active or (bot.position and bot.position.council_origin)) and not quote_current and (not bot.position or bot.position.council_origin):
                        log_status(symbol,"[COUNCIL %s] %s WAIT STALE QUOTE",mode_text,symbol)
                        continue

                    # Reconcile and manage existing positions on every poll, not only on a new M5 close.
                    reconciled = await reconcile_live_position(symbol, bot, live_price)
                    if reconciled or (not paper and not live_enabled and bot.position_open):
                        continue
                    managed_event = None
                    bot.accrue_funding(live_price,time.time())
                    if bot.position_open and live_price:
                        position_before_check = bot.position
                        event = bot.check_price(live_price,latest_indicators.get(symbol,{})) if bot.position.council_origin else bot.check_price(live_price)
                        managed_event = event
                        if event:
                            record_event(event)
                            notify_close_event(event)
                            stage = "EXIT" if event.get("event") == "CLOSE" else "TP1_PARTIAL"
                            record_position_health(
                                symbol, position_before_check, live_price,
                                latest_indicators.get(symbol, {}), stage, event,
                            )
                            if event.get("event")=="PARTIAL" and (bot.is_sk or (bot.position and bot.position.council_origin)):
                                later=bot.check_price(live_price)
                                if later:
                                    record_event(later);notify_close_event(later)
                                    record_position_health(symbol,position_before_check,live_price,latest_indicators.get(symbol,{}),"EXIT",later)
                                    managed_event=later

                    # Read-only position health/status snapshot; never changes orders or strategy decisions.
                    if bot.position_open and live_price:
                        now_mono = time.monotonic()
                        if now_mono - last_position_monitor.get(symbol, 0.0) >= position_monitor_interval:
                            monitor_indicators = latest_indicators.get(symbol, {})
                            ch=council_health.get(symbol,{})
                            suffix=(" | COUNCIL "+ch["mode"]+" "+ch["action"]+" | "+ch["votes"]+" | AEGIS="+str(ch["aegis"])+"/100") if ch.get("position_id")==bot._position_id(bot.position) and time.time()-ch.get("bar",0)<600 else " | COUNCIL WAIT REVIEW"
                            logger.info("%s%s", position_monitor_text(symbol, bot.position, live_price, monitor_indicators),suffix)
                            if not (council_active and getattr(bot.position,"council_origin","")):
                                record_position_health(symbol,bot.position,live_price,monitor_indicators,"MONITOR")
                            last_position_monitor[symbol] = now_mono

                    # Entry and structure decisions are made once per newly closed M5 candle.
                    if bar_ts == last_5m_bar.get(symbol):
                        retry_close=int(aegis.epoch(bar_ts)+300)
                        if not ((council_active and (not bot.position_open and council_seen.get(symbol)!=retry_close or bot.position_open and bot.position.council_origin and bot.position.council_last_review<retry_close) and 0<=time.time()-retry_close<300) or (not council_active and bot.sk_route and not bot.position_open and retry_close%3600==0 and 0<=time.time()-retry_close<300 and bot.sk_last!=retry_close)):
                            continue
                    last_5m_bar[symbol] = bar_ts

                    # AEGIS uses exactly the newly closed M5 bar; no additional market-data call.
                    # It runs only after existing TP/SL checks, and never changes LIVE orders.
                    aegis_now=time.time()
                    shock=aegis.inspect_m5(closed_5m,aegis_now)
                    aegis_status[symbol]=shock
                    if aegis_shadow_seen.get(symbol)!=bar_ts:
                        aegis_shadow_seen[symbol]=bar_ts
                        preview=aegis_v21.inspect_adaptive(all5,aegis_now)
                        aegis_shadow[symbol]=preview
                        aegis_shadow_cd[symbol]=aegis_v21.adaptive_cooldown(all5,aegis_now)
                        if preview.wick_watch:
                            aegis_counts["wick_watch"]+=1
                        if preview.wick_watch or preview.available and (shock.score>=80)!=(preview.shock.score>=80):
                            logger.info("[AEGIS V2.1 | ADAPTIVE SHADOW] %s | V2=%d V2.1=%d | 2H TR=%.7g 24H TR=%.7g floor=%.7g | Wick=%s | NO ORDER CHANGE",symbol,shock.score,preview.shock.score,preview.short_tr,preview.day_tr,preview.floor_tr,preview.wick_watch)
                        if aegis_shadow_quality.get(symbol)!=preview.reason:
                            aegis_shadow_quality[symbol]=preview.reason
                            logger.info("[AEGIS V2.1 | SHADOW DATA] %s %s | closed M5=%d | V2 remains active",symbol,preview.reason,len(all5))
                    events=aegis.active_events(all_aegis_events(),symbol,aegis_now)
                    cooldown=aegis.shock_cooldown(closed_5m,aegis_now)
                    aegis_cooldowns[symbol]=max(cooldown,aegis_cooldowns.get(symbol,0))
                    market_key=(shock.start,shock.reason)
                    if aegis_market_seen.get(symbol)!=market_key:
                        aegis_market_seen[symbol]=market_key
                        if shock.critical:aegis_counts["critical"]+=1
                        if shock.block or cooldown or events:
                            aegis_counts["market_risk_scans"]+=1
                            logger.info("[AEGIS V2 | MARKET_RISK] %s | %s | critical cooldown %.1fm | events=%s",symbol,shock.status(),max(0,aegis_cooldowns[symbol]-aegis_now)/60,", ".join(e.title for e in events) or "-")
                    # Exit alerts only; original position SL/TP/runner management stays in control.
                    if not managed_event and not (council_active and bot.position and bot.position.council_origin) and aegis.should_exit(shock,bot.position,live_price):
                        key=(symbol,shock.start)
                        if aegis_alerts.get(symbol)!=key:
                            aegis_alerts[symbol]=key;aegis_counts["would_exit"]+=1
                            logger.info("[AEGIS V2 | SHADOW_EXIT] %s | %s | NO ORDER",symbol,shock.status())
                            if telegram_enabled:
                                item=aegis_alert_chart.make_message(symbol,bot.position,live_price,all5,shock,"ADVERSE CRITICAL SHOCK",
                                    f"🟠 AEGIS V2 SHADOW | {symbol} {bot.position.direction} | ADVERSE CRITICAL SHOCK — no exit order\nOriginal SL/TP remains active.",paper=paper)
                                if item:queue.put_nowait(item)

                    # Route existing positions by original style; flat BTC uses Simple, flat XAU/SOL/CL use SMC.
                    base_close=aegis.epoch(timestamp(closed_5m[-1]))+300
                    fresh5=0<=time.time()-base_close<300 and entry_after_reset(base_close,reset_at)
                    council_owned=bool(bot.position and getattr(bot.position,"council_origin",""))
                    if council_owned or (council_active and not bot.position_open):
                        if not fresh5:
                            log_status(symbol,"[COUNCIL %s] %s WAIT STALE M5",mode_text,symbol)
                            continue
                        try:
                            async with council_lock:
                                ops=await council_opinions(symbol,all5,base_close,live_price,live_entry=not paper and not bot.position_open)
                            if not 0<=time.time()-base_close<300:continue
                            quote_fresh=quote_current and time.monotonic()-quote_received<=30
                            inds=council_shadow.indicators.get(symbol,{})
                            plans=council_shadow.plans.get(symbol,{})
                            use_v11=not paper and (not bot.position_open or any(
                                x.get("event")=="OPEN" and x.get("position_id")==bot._position_id()
                                and (x.get("decision_context") or {}).get("policy") in ("V11","V11.1") for x in reversed(trades)))
                            if use_v11:
                                ops=adaptive_v11.extend(symbol,ops,plans,inds,all5,int(base_close),live_price,
                                    float(os.getenv("PAPER_FEE_RATE","0.0006")),float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001")))
                                if len(ops)!=5:raise ValueError("V11 requires five opinions")
                            regime="LEGACY"
                            if use_v11 and not bot.position_open:
                                ops,regime=regime_live.prepare(symbol,ops,plans,inds,all5,int(base_close),live_price,
                                    float(os.getenv("PAPER_FEE_RATE","0.0006")),float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001")))
                            if not bot.position_open:
                                ops=bot.eligible_opinions(ops,plans,inds)
                                if use_v11:
                                    guard_state=engine_guard.status(trades,time.time())
                                    ops=regime_live.prioritize(engine_guard.apply(ops,plans,guard_state),regime)
                            emergency=aegis_v22.detect(all5,time.time(),preview=aegis_shadow.get(symbol))
                            emergency_states[symbol]=emergency
                            checks=aegis_v22.evidence(all5,int(base_close)) if emergency.elevated else {}
                            if use_v11 and emergency.elevated:
                                for side,extra in checks.items():
                                    for family in ("BREAKOUT","AUCTION","TREND"):
                                        extra[family]=bool(extra.get("SMC84") and extra.get("SIMPLE"))
                            opinions=" | ".join(f"{o.version}={o.side if o.fresh else 'STALE'}{'*' if o.candidate else '~' if not o.strong and o.side in ('LONG','SHORT') else ''}" for o in ops)
                            if use_v11 and not bot.position_open:
                                opinions+=" | "+regime+" | "+engine_guard.describe(guard_state)
                            if emergency.elevated:
                                opinions+=" | Extra="+",".join(f"{o.version}:{'PASS' if o.fresh and checks.get(o.side,{}).get(o.family,False) else 'WAIT'}" for o in ops)
                            if bot.position_open:
                                before=bot.position
                                source="SIMPLE" if bot.is_simple else "SK" if bot.is_sk else "V8.4" if before.council_origin=="V8.4" else "V9.2"
                                ft=inds.get(source) or {}
                                if source=="SIMPLE" and ft.get("bar_id")!=int(base_close):ft=dict(ft,ema8_13_flip=0)
                                if ft:latest_indicators[symbol]=ft
                                event=bot.native_council_manage(ft,live_price) if quote_fresh and not managed_event else None
                                if event:
                                    record_event(event);notify_close_event(event)
                                    record_position_health(symbol,before,live_price,ft,"EXIT" if event.get("event")=="CLOSE" else "TP1_PARTIAL",event)
                                if not bot.position_open:continue
                                if council_active and quote_fresh and not managed_event and not event:
                                    adverse=shock.fresh and shock.critical and shock.direction in ("LONG","SHORT") and shock.direction!=bot.position.direction and shock.start>=bot.position.opened_at
                                    preview=aegis_shadow.get(symbol)
                                    if preview and preview.available:
                                        adaptive_adverse=aegis_v21.confirmed_adverse(preview,bot.position,live_price)
                                        if adaptive_adverse!=adverse:
                                            aegis_counts["shadow_review_diff"]+=1
                                            logger.info("[AEGIS V2.1 | HEALTH SHADOW] %s active_adverse=%s adaptive_confirmed=%s | NO ORDER CHANGE",symbol,adverse,adaptive_adverse)
                                    health_ops=aegis_v22.review_opinions(ops,emergency,checks)
                                    if emergency.elevated:
                                        adverse=bool(adverse and aegis_v21.confirmed_adverse(preview,bot.position,live_price)) if preview and checks else False
                                        aegis_counts["emergency_review"]+=1
                                    structure_exit=bool(use_v11 and shock.fresh and shock.structure_break and shock.direction in ("LONG","SHORT") and shock.direction!=bot.position.direction and shock.start>=bot.position.opened_at)
                                    review,ev=bot.apply_council_review(health_ops,int(base_close),live_price,adverse,structure_exit=structure_exit,audit_inputs=None if paper else (shock,emergency,inds,all5))
                                    if emergency.elevated and review and review.action in ("REDUCE","EXIT") and ev:
                                        aegis_counts["emergency_"+review.action.lower()]+=1
                                else:
                                    review=None;ev=None
                                emergency_alert(symbol,emergency,ops,checks,review,bot.position,all5,shock,live_price)
                                if review:
                                    p=before
                                    council_health[symbol]=dict(position_id=bot._position_id(p),mode=mode_text,action=review.action,support=review.support,oppose=review.opposing,independent=review.independent,votes=opinions,aegis=shock.score,aegis_direction=shock.direction,bar=int(base_close),reason=review.reason)
                                    logger.info("[POSITION HEALTH | COUNCIL %s] %s %s | %s | %s support=%d oppose=%d independent=%d | AEGIS=%s | Emergency=%s | %s",mode_text,symbol,p.direction,opinions,review.action,review.support,review.opposing,review.independent,shock.status(),emergency.mode,review.reason)
                                    if ev:
                                        record_event(ev);notify_close_event(ev)
                                        record_position_health(symbol,p,live_price,ft,"EXIT" if ev.get("event")=="CLOSE" else "COUNCIL_REDUCE",ev)
                                    else:
                                        record_position_health(symbol,p,live_price,ft,"MONITOR")
                                continue
                            if council_seen.get(symbol)==base_close or bot.council_entry_bar>=base_close:continue
                            vote=council_policy.entry(ops,require_independent=False)
                            if vote.side in ("LONG","SHORT"):
                                cash,equity,used,why=portfolio_snapshot(symbol,vote.side,False,now_utc,fresh5)
                                veto,reason=candidate_shield(symbol,"COUNCIL",vote.side,base_close,"ENTRY",shock,events,why,vote.action=="PASS" and not managed_event)
                                if veto:vote=council_policy.entry(ops,aegis_block=True,require_independent=False)
                                else:
                                    vote=aegis_v22.entry(ops,emergency,checks)
                                    if vote.reason.startswith("EMERGENCY_") and vote.action!="PASS" and why=="PASS" and quote_fresh and not managed_event and council_seen.get(symbol)!=base_close:
                                        aegis_counts["emergency_candidate_wait"]+=1
                            else:cash,equity,used,why=portfolio_snapshot(symbol,None,False,now_utc,fresh5)
                            retry=any(not o.fresh for o in ops) or not quote_fresh
                            if not retry:council_seen[symbol]=base_close
                            plan=plans.get(vote.origin) if vote.origin else None
                            if not paper:
                                vote=v10_gate.check(symbol,int(base_close),ops,emergency,all5,plan,vote)
                                if plan and vote.action=="PASS":
                                    plan=dict(plan,decision_context=dict(trade_journal.snapshot(base_close,ops,vote,shock,emergency,inds,all5,live_guard_risk),policy="V11.1",regime=regime,source="BITGET",reward_r=plan["regime_rr"]))
                            event=bot.council_open(vote.origin,plan,vote,live_price,int(base_close),cash,equity,used,risk_usdt,margin,why=="PASS" and not managed_event and quote_fresh,live_risk_cap=None if paper else live_guard_risk) if plan else None
                            if event:
                                council_seen[symbol]=base_close
                                source="SIMPLE" if bot.is_simple else "SK" if bot.is_sk else "V8.4" if bot.position.council_origin=="V8.4" else "V9.2"
                                ft=inds.get(source,{})
                                latest_indicators[symbol]=ft
                                council_health[symbol]=dict(position_id=bot._position_id(),mode=mode_text,action="ENTRY_APPROVED",support=vote.support,oppose=vote.opposing,independent=vote.independent,votes=opinions,aegis=shock.score,aegis_direction=shock.direction,bar=int(base_close),reason=vote.reason)
                                record_event(event);record_position_health(symbol,bot.position,live_price,ft,"ENTRY",event)
                            if not quote_fresh:why="STALE_QUOTE"
                            elif plan and vote.action=="PASS" and not event and why=="PASS":why=bot.last_signal if bot.last_signal in {"FIXED_SIZE_RISK_CAP","INSUFFICIENT_MARGIN","INVALID_LIVE_SIZE","INVALID_LIVE_SIZING_MODE"} else "LOCAL_RISK_OR_REARM"
                            emergency_alert(symbol,emergency,ops,checks,vote,bot.position,all5,shock,live_price,why)
                            logger.info("[COUNCIL %s | SCAN] %s | %s | %s %s %d/%d independent=%d origin=%s | %s | AEGIS=%s | Emergency=%s | guard=%s | %s",mode_text,symbol,opinions,vote.action,vote.side,vote.support,len(ops),vote.independent,vote.origin,vote.reason,shock.status(),emergency.mode,why+("/ONE_ENTRY_AUTHORIZED" if live_entry_manual and why=="PASS" else ""),"OPEN" if event else "NO ENTRY")
                            if telegram_enabled and any(o.candidate for o in ops) and not event:
                                key=(symbol,vote.side,vote.action,vote.reason);ts=time.time()
                                if ts-council_alerted.get(key,0)>=1800:
                                    council_alerted[key]=ts
                                    message=f"📡 COUNCIL {mode_text} | {symbol} {vote.side}\n{opinions}\n{vote.action} {vote.support}/{len(ops)} | {vote.reason}\nAEGIS {shock.score}/100 (separate) | Guard {why}\nNo order placed."
                                    queue_candidate_watch(symbol,base_close,ops,plans,vote,shock,message,
                                        emergency=emergency,checks=checks,guard=why,
                                        engine_status=guard_state if use_v11 else None)
                            continue
                        except Exception as exc:
                            logger.exception("[COUNCIL %s | BLOCK] %s — no fallback entry; native protection retained",mode_text,symbol)
                            continue
                    if council_enabled and fresh5 and council_seen.get(symbol)!=base_close:
                        task=council_tasks.get(symbol)
                        if task is None or task.done():
                            council_seen[symbol]=base_close
                            council_tasks[symbol]=asyncio.create_task(council_scan(symbol,tuple(all5),base_close,live_price,shock,tuple(events),aegis_cooldowns.get(symbol,0)))
                    if bot.sk_route:
                        # SK uses only a newly finished H1, once during the first M5 window.
                        if fresh5 and int(base_close)%3600==0:
                            try:
                                rows=sk_history.snapshot(symbol)
                                if len(rows)<924 or rows[-1][0]//1000+3600!=int(base_close) or (symbol.startswith("SOL/") and any(b[0]-a[0]!=3600000 for a,b in zip(rows,rows[1:]))):
                                    rows=await sk_history.refresh(symbol,int(base_close))
                                diag=sk_diagnose(symbol,rows,int(base_close),live_price,float(os.getenv("PAPER_FEE_RATE","0.0006")),float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001")))
                            except (ValueError,ccxt.NetworkError,asyncio.TimeoutError) as exc:
                                diag={"status":"WAIT","reason":"HISTORY_UNAVAILABLE","bar_id":int(base_close)}
                                logger.warning("[V9.3H-SK] %s history unavailable %s",symbol,type(exc).__name__)
                            latest_indicators[symbol]=diag
                            cash,equity,used,why=portfolio_snapshot(symbol,diag.get("side"),False,now_utc,fresh5)
                            veto,reason=candidate_shield(symbol,"SK",diag.get("side"),base_close,"ENTRY",shock,events,why,diag.get("status")=="CANDIDATE" and not bot.position_open and not managed_event)
                            if veto and why=="PASS":why="AEGIS_"+reason
                            event=bot.sk_bar(diag,live_price,int(base_close),why=="PASS" and not managed_event,cash,equity,used,risk_usdt,margin) if not bot.position_open else None
                            if event:
                                record_event(event)
                                record_position_health(symbol,bot.position,live_price,diag,"ENTRY",event)
                            logger.info("[V9.3H-SK | H1 SCAN] %s | %s %s | 4H=%s SK=%s Signal=%s | ADX=%s CHOP=%s RVOL=%s CostR=%s | Bars=%s | Guard=%s | Position=%s",
                                symbol,diag.get("status"),diag.get("reason"),diag.get("macro","-"),diag.get("sk","-"),diag.get("sk_signal","-"),diag.get("adx","-"),diag.get("chop","-"),diag.get("rvol","-"),diag.get("cost_r","-"),diag.get("bars","-"),why,"OPEN" if bot.position_open else "FLAT")
                        else:
                            log_status(symbol,"[V9.3H-SK | H1] %s %s",symbol,"MANAGE SK" if bot.is_sk else "WAIT_NEXT_H1_CLOSE")
                        continue
                    if bot.simple_route:
                        if simple_asset(symbol)!="BTC":bot.simple_pending=None
                        f93=[aegis.candle(r) for r in all5]
                        diag93=None
                        if fresh5 and (int(base_close)%900==0 or bot.simple_last is None):
                            try:
                                all15=await get_closed_cached(symbol,"15m",421,900)
                                all1=await get_closed_cached(symbol,"1h",421,3600)
                                all4=await get_closed_cached(symbol,"4h",421,14400)
                                ref=aegis.epoch(timestamp(all15[-1]))+900
                                diag93=simple_diagnose(symbol,all5,all15,all1,all4,ref)
                                if ref!=base_close and diag93.get("status")=="CANDIDATE":
                                    diag93=dict(diag93,status="WAIT",reason="WAIT_NEXT_FRESH_15M")
                            except Exception:
                                logger.exception("[V9.3H-SK] %s MTF unavailable; risk management continues",symbol)
                                diag93={"status":"WAIT","reason":"MTF_UNAVAILABLE","bar_id":base_close}
                            if diag93.get("status")=="CANDIDATE":
                                _,_,_,arm_guard=portfolio_snapshot(symbol,diag93.get("side"),False,now_utc,fresh5)
                                veto,reason=candidate_shield(symbol,"BTC_SIMPLE",diag93.get("side"),base_close,"ARM",shock,events,arm_guard,not bot.position_open and not managed_event and simple_asset(symbol)=="BTC")
                                if veto:diag93=dict(diag93,status="WAIT",reason="AEGIS_"+reason)
                            logger.info("[ADAPTIVE V9.3H-SK | SIMPLE M15 SCAN] %s | %s %s | 4H=%s | EMA9/21=%s/%s | RVOL=%s | ADX1H=%s | ATR1H=%s | shock=%s | %s",
                                symbol,diag93.get("status"),diag93.get("side","-"),diag93.get("bias_4h","-"),
                                diag93.get("ema9","-"),diag93.get("ema21","-"),diag93.get("rvol","-"),
                                diag93.get("adx_1h","-"),diag93.get("atr_1h","-"),diag93.get("shock","-"),diag93.get("reason"))
                        last=bot.simple_last
                        todo=f93[-1:] if last is None else [r for r in f93 if r[0]>last]
                        for row in todo:
                            current=row==f93[-1] and fresh5
                            pending=bot.simple_pending
                            side=(pending or diag93 or {}).get("side")
                            cash,equity,used,why=portfolio_snapshot(symbol,side,False,now_utc,current)
                            veto,reason=candidate_shield(symbol,"BTC_SIMPLE",side,row[0],"FILL" if pending else "ARM",shock,events,why,bool(pending and int(pending.get("bar_id",-1))==int(row[0]) and current and not bot.position_open and not managed_event))
                            if veto and why=="PASS":why="AEGIS_"+reason
                            allowed=why=="PASS" and simple_asset(symbol)=="BTC" and not managed_event
                            before=bot.position
                            evs=bot.simple_bar(row,diag93 if current else None,equity=equity,cash=cash,margin=min(margin,.95*max(0,min(cash,equity)-used)),allowed=allowed)
                            latest_indicators[symbol]=bot.simple_context
                            for ev in evs:
                                record_event(ev);notify_close_event(ev)
                                logger.info("[ADAPTIVE V9.3H-SK | SIMPLE %s] %s %s %s",ev["event"],symbol,ev.get("reason",""),display_payload(ev))
                                if ev["event"]=="OPEN" and bot.position_open:
                                    record_position_health(symbol,bot.position,live_price,bot.simple_context,"ENTRY",ev)
                                elif ev["event"]=="CLOSE" and before:
                                    record_position_health(symbol,before,live_price,bot.simple_context,"EXIT",ev)
                        if bot.simple_gap:
                            log_status(symbol,"[V9.3H-SK] %s PAUSED DATA_GAP; position retained",symbol)
                        elif not fresh5:
                            log_status(symbol,"[V9.3H-SK] %s WAIT STALE_M5 / MARKET_CLOSED",symbol)
                        continue
                    # V9.2 SMC strict engine or existing legacy SMC management.
                    closed_15m = (await get_closed_cached(symbol,"15m",140,900))[-139:]
                    closed_1h = (await get_closed_cached(symbol,"1h",90,3600))[-89:]
                    try:
                        end15=aegis.epoch(timestamp(closed_15m[-1]))+900
                        end1h=aegis.epoch(timestamp(closed_1h[-1]))+3600
                        fresh=fresh5 and 0<=base_close-end15<900 and 0<=base_close-end1h<3600
                    except (ValueError,TypeError,IndexError):fresh=False
                    if not fresh:
                        log_status(symbol,"[V9.3H-SK | SMC] %s WAIT STALE_MTF",symbol)
                        continue
                    indicators = compute(closed_5m, closed_15m, closed_1h)
                    if indicators:
                        latest_indicators[symbol] = indicators
                    if not indicators:
                        log_status(
                            symbol, "[%s] WAIT MTF warmup | M5=%d M15=%d H1=%d",
                            symbol, len(closed_5m), len(closed_15m), len(closed_1h),
                        )
                        continue

                    position_before_bar = bot.position
                    if position_before_bar:
                        event = bot.on_bar(indicators, price=live_price)
                    else:
                        direction="LONG" if indicators.get("long_signal") else "SHORT" if indicators.get("short_signal") else None
                        cash,equity,used,why=portfolio_snapshot(symbol,direction,False,now_utc,fresh)
                        plan,_reason,_cost=smc_preflight(symbol,indicators,live_price,float(os.getenv("PAPER_FEE_RATE","0.0006")),float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001"))) if direction else (None,"WAIT",None)
                        eligible=bool(plan and plan["quality_score"]>=bot._required_quality() and not managed_event)
                        veto,reason=candidate_shield(symbol,"CL_SMC",direction,base_close,"ENTRY",shock,events,why,eligible)
                        if veto and why=="PASS":why="AEGIS_"+reason
                        event=bot.smc_bar(indicators,live_price,int(base_close),why=="PASS" and not managed_event,cash,equity,used,risk_usdt,margin)
                        if why!="PASS":bot.last_signal+=f" | {why}"
                        scan_risk,scan_margin=budgets(symbol,cash,equity,used,risk_usdt,margin)
                        logger.info("[V9.3H-SK | SMC M5 SCAN] %s | %s | MarginCap=%.2f RiskCap=%.2f",symbol,bot.last_signal,scan_margin,scan_risk)
                    if event:
                        record_event(event)
                        if event.get("event") in {"PARTIAL", "CLOSE"}:
                            notify_close_event(event)
                        if event.get("event") == "OPEN" and bot.position_open:
                            record_position_health(
                                symbol, bot.position, live_price, indicators, "ENTRY", event
                            )
                            last_position_monitor[symbol] = time.monotonic()
                        elif event.get("event") == "CLOSE" and position_before_bar is not None:
                            record_position_health(
                                symbol, position_before_bar, live_price, indicators, "EXIT", event
                            )
                        logger.info("[%s] %s", symbol, display_payload(event))
                    elif position_before_bar:
                        log_status(symbol, "[%s] %s", symbol, bot.last_signal)

                except ccxt.BadSymbol as error:
                    disabled.add(symbol)
                    logger.error("[%s] unsupported: %s", symbol, error)
                except (ccxt.NetworkError, asyncio.TimeoutError) as error:
                    logger.warning("[%s] network: %s", symbol, error)
                except Exception as error:
                    logger.exception("[%s] tick failed", symbol)
                    if telegram_enabled:
                        queue.put_nowait({
                            "kind": "text",
                            "text": f"❌ Adaptive V9.3H-SK error\nSymbol: {symbol}\n{type(error).__name__}: {error}",
                        })

            try:
                await asyncio.wait_for(stop.wait(), timeout=interval)
            except asyncio.TimeoutError:
                pass
    finally:
        if history_task:
            history_task.cancel()
            await asyncio.gather(history_task,return_exceptions=True)
        for task in council_tasks.values():task.cancel()
        if council_tasks:await asyncio.gather(*council_tasks.values(),return_exceptions=True)
        sk_task.cancel()
        try:await sk_task
        except asyncio.CancelledError:pass
        if aegis_task:
            aegis_task.cancel()
            try:
                await aegis_task
            except asyncio.CancelledError:
                pass
        telemetry_task.cancel()
        try:
            await telemetry_task
        except asyncio.CancelledError:
            pass
        if telegram_enabled:
            queue.put_nowait({"kind": "text", "text": "⏹ Adaptive V9.3H-SK stopped"})
            try:
                await asyncio.wait_for(queue.join(), timeout=5)
            except asyncio.TimeoutError:
                pass
        if telegram_task:
            telegram_task.cancel()
            try:
                await telegram_task
            except asyncio.CancelledError:
                pass
        exchange = getattr(connector, "_exchange", None)
        if exchange is not None:
            try:
                await exchange.close()
                logger.info("Closed market-data exchange session")
            except Exception as error:
                logger.warning("Exchange close failed: %s", error)
        if live is not None:
            try:
                await live.close()
            except Exception:
                pass


if __name__ == "__main__":
    asyncio.run(main())

