"""Read-only PAPER reporting, using one closed-round-trip ledger.

Unaudited legacy values are explicitly identified; audited repair retains originals.
All performance sections use the same time window and signed net PnL.
"""
import asyncio
import math
import time
from datetime import datetime, timezone

from .signal_state import PAPER_START_BALANCE, PAPER_LEVERAGE, PAPER_TAKER_FEE
from . import sentinel_v51_config as v51cfg


def number(value, default=None):
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def metrics(rows):
    pnl = [number(x.get("pnl_usd"), 0) for x in rows]
    rr = [number(x.get("pnl_r")) for x in rows]
    wins = sum(x > 0 for x in pnl)
    losses = sum(x < 0 for x in pnl)
    n = len(rows)
    positive = sum(x for x in pnl if x > 0)
    negative = -sum(x for x in pnl if x < 0)
    def average(items):
        return sum(items) / len(items) if items else None
    known_r = [r for r in rr if r is not None]
    streak = 0
    label = "—"
    if pnl:
        sign = (pnl[-1] > 0) - (pnl[-1] < 0)
        for x in reversed(pnl):
            if ((x > 0) - (x < 0)) != sign:
                break
            streak += 1
        label = {1: "W", -1: "L", 0: "BE"}[sign] + str(streak)
    return dict(trades=n, wins=wins, losses=losses, breakeven=n-wins-losses,
                win_rate=100*wins/n if n else None, net_pnl=sum(pnl),
                total_r=sum(known_r) if known_r else None, avg_r=average(known_r),
                avg_win_r=average([r for r,p in zip(rr,pnl) if r is not None and p > 0]),
                avg_loss_r=average([r for r,p in zip(rr,pnl) if r is not None and p < 0]),
                profit_factor=positive/negative if negative else ("∞" if positive else None),
                streak_label=label)


def group(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    return {k: metrics(v) for k,v in sorted(groups.items())}


def symbol_name(row):
    return str(row.get("symbol") or "UNKNOWN").split("/")[0].split("-")[0].upper()


ACTIVE_MODULES = ("BB_TRENDLINE", "OB_STRUCTURE_VWAP", "FIB_TRENDLINE_PROFILE")
MODULES = ("MEAN_REVERSION", "VOLATILITY_EXPANSION", "TREND", "RANGE", "BREAKOUT", "SMC_ICT") + ACTIVE_MODULES + (*v51cfg.TRI_MODULES,v51cfg.LEGACY_FIXED_MODULE)
MODULE_LABELS = dict(zip(ACTIVE_MODULES, ("BB + Trendline", "OB + Structure + VWAP", "Fib + Trendline + VP")))

MODULE_LABELS[v51cfg.MODULE]="Donchian Momentum / RVOL or ADX"
MODULE_LABELS[v51cfg.FIB_MODULE]="EMA 10/50/200 + Fibonacci 0.618–0.786"
MODULE_LABELS[v51cfg.HUNTER_MODULE]="SMC Reversal Hunter V1.2 / M5"
MODULE_LABELS[v51cfg.HYBRID_MODULE]="Hybrid Regime V1.1 / M15"
MODULE_LABELS[v51cfg.LEGACY_FIXED_MODULE]="Legacy EMA Structure (exit only)"

def module_name(row):
    for value in (row.get("module"), row.get("setup_engine"), (row.get("engine_context") or {}).get("setup_engine")):
        if value in MODULES:
            return value
    return "UNKNOWN"


def is_v51_trade(row):
    """Entry identity, not whichever runtime happened to close this position."""
    return row.get("quant_version") == v51cfg.VERSION and module_name(row) == v51cfg.MODULE


def is_v52_trade(row):
    return row.get("quant_version")==v51cfg.ACTIVE_VERSION and module_name(row) in v51cfg.RUNNER_MODULES

def is_v53_trade(row):
    return row.get("quant_version")==v51cfg.TRI_VERSION and module_name(row) in v51cfg.TRI_MODULES

def entry_version_label(row):
    version = row.get("quant_version")
    if is_v53_trade(row):
        return "V5.3 TRI-STRATEGY"
    if is_v52_trade(row):
        return "V5.2 Dual Engine"
    if is_v51_trade(row):
        return "V5.1 Momentum"
    if version == v51cfg.VERSION:
        return "Unattributed V5.1 module"
    if version is None or not str(version).strip():
        return "Unattributed entry version"
    value = str(version)
    for prefix, family in (("STRUCTURE", "Structure"), ("MOMENTUM", "Momentum"), ("QUANT", "Quant")):
        if value.startswith(prefix):
            return f"V{value.removeprefix(prefix)} {family}"
    return value


def exit_kind(row):
    reason = str(row.get("reason") or "").lower()
    if "reconcile" in reason or "exchange_sl_tp" in reason:
        return "reconcile"
    if "quant_time_exit" in reason or "quant_no_follow_through_exit" in reason:
        return "quant_time"
    if "adaptive_position_exit" in reason:
        return "adaptive"
    if "runner" in reason:
        return "runner"
    if "tp2" in reason:
        return "tp2"
    if any(x in reason for x in ("break_even", "break-even", "be+", "locked", "trail")):
        return "locked_sl"
    if any(x in reason for x in ("stop_loss", "stop loss", "hard_sl")):
        entry, sl = number(row.get("entry")), number(row.get("sl"))
        if row.get("tp1_hit") is True and entry is not None and sl is not None:
            if (row.get("side") in ("long","buy") and sl >= entry) or (row.get("side") in ("short","sell") and sl <= entry):
                return "locked_sl"
        return "sl"
    if any(x in reason for x in ("take_profit", "take profit", "hard_tp")):
        return "tp2" if row.get("tp1_hit") is True and row.get("tp") is not None else "target"
    return "other"


def apply_paper_stats_window(snapshot, reset_at=None):
    epoch = snapshot.get("stats_epoch") or {}
    reset_at = max(float(reset_at or 0), float(epoch.get("reset_at", 0))/1000)
    cut = reset_at * 1000
    all_rows = snapshot["_ledger"]
    rows = sorted((r for r in all_rows if number(r.get("ts"),0) > cut
                   and not r.get("virtual") and r.get("paper_mode") is not False),
                  key=lambda r: number(r.get("ts"),0))
    signals = [r for r in snapshot["_fired"] if number(r.get("ts"),0) > cut]
    out = dict(snapshot)
    out.update(metrics(rows))
    out["quant_only"] = metrics([r for r in rows if module_name(r) in MODULES[:2]])
    out["quant_v21"] = metrics([r for r in rows if r.get("quant_version")=="QUANT2.1"])
    out["quant_v22"] = metrics([r for r in rows if r.get("quant_version")=="QUANT2.2"])
    v3 = [r for r in rows if r.get("quant_version") in ("STRUCTURE3.0", "STRUCTURE3.1", "STRUCTURE3.2") and module_name(r) in ACTIVE_MODULES]
    out["structure_v3"] = metrics(v3)
    out["structure_v3_view"] = {
        **metrics(v3),
        "by_strategy": group(v3, lambda r: str(r.get("strategy") or "UNKNOWN")),
        "by_module": {**{m: metrics([]) for m in ACTIVE_MODULES}, **group(v3, module_name)},
        "per_symbol": group(v3, symbol_name),
        "last5": list(reversed(v3[-5:])),
        "tp1": sum(r.get("tp1_hit") is True for r in v3),
        "tp1_unknown": sum(r.get("tp1_hit") is None for r in v3),
        "exit_counts": {k: sum(exit_kind(r) == k for r in v3)
                        for k in ("tp2", "target", "sl", "locked_sl", "runner", "adaptive", "quant_time", "reconcile", "other")},
    }
    v51 = [r for r in rows if is_v51_trade(r)]
    v52 = [r for r in rows if is_v52_trade(r)]
    v53 = [r for r in rows if is_v53_trade(r)]
    active53=snapshot.get("active_version")==v51cfg.TRI_VERSION
    active52=snapshot.get("active_version")==v51cfg.ACTIVE_VERSION
    prior = [r for r in rows if not (is_v53_trade(r) if active53 else is_v52_trade(r) if active52 else is_v51_trade(r))]
    # This is a strict partition of the same filtered PAPER round trips.
    # Prior strategies and unattributed records are never re-labelled V5.1.
    out["prior_strategy_view"] = {
        **metrics(prior),
        "by_version": group(prior, entry_version_label),
        "last5": list(reversed(prior[-5:])),
    }
    out["momentum_v51_view"] = {
        **metrics(v51),
        "by_strategy": group(v51, lambda r: str(r.get("strategy") or "UNKNOWN")),
        "by_module": {v51cfg.MODULE:metrics([]), **group(v51,module_name)},
        "per_symbol": group(v51,symbol_name),
        "last5":list(reversed(v51[-5:])),
        "tp1":sum(r.get("tp1_hit") is True for r in v51),
        "tp1_unknown":sum(r.get("tp1_hit") is None for r in v51),
        "exit_counts":{k:sum(exit_kind(r)==k for r in v51) for k in ("tp2","target","sl","locked_sl","runner","adaptive","quant_time","reconcile","other")},
    }
    out["momentum_v52_view"] = {
        **metrics(v52),
        "by_strategy": group(v52, lambda r: str(r.get("strategy") or "UNKNOWN")),
        "by_module": {**{m:metrics([]) for m in v51cfg.RUNNER_MODULES}, **group(v52,module_name)},
        "per_symbol":group(v52,symbol_name),"last5":list(reversed(v52[-5:])),
        "tp1":sum(r.get("tp1_hit") is True for r in v52),"tp1_unknown":sum(r.get("tp1_hit") is None for r in v52),
        "exit_counts":{k:sum(exit_kind(r)==k for r in v52) for k in ("tp2","target","sl","locked_sl","runner","adaptive","quant_time","reconcile","other")},
    }
    out["momentum_v53_view"] = {
        **metrics(v53),
        "by_strategy": group(v53, lambda r: str(r.get("strategy") or "UNKNOWN")),
        "by_module": {**{m:metrics([]) for m in v51cfg.TRI_MODULES}, **group(v53,module_name)},
        "per_symbol":group(v53,symbol_name),"last5":list(reversed(v53[-5:])),
        "tp1":sum(r.get("tp1_hit") is True for r in v53),"tp1_unknown":sum(r.get("tp1_hit") is None for r in v53),
        "exit_counts":{k:sum(exit_kind(r)==k for r in v53) for k in ("tp2","target","sl","locked_sl","runner","adaptive","quant_time","reconcile","other")},
    }
    out.update(
        since=reset_at or (min((r["ts"] for r in rows+signals), default=None) or 0)/1000,
        by_strategy=group(rows, lambda r: str(r.get("strategy") or "UNKNOWN")),
        by_module={**{m:metrics([]) for m in MODULES}, **group(rows,module_name)},
        per_symbol=group(rows, symbol_name), last5=list(reversed(rows[-5:])),
        signals_fired=len(signals), legacy=sum(r.get("ledger_version") != 2 for r in rows),
        tp1=sum(r.get("tp1_hit") is True for r in rows),
        tp1_unknown=sum(r.get("tp1_hit") is None for r in rows),
        exit_counts={k: sum(exit_kind(r)==k for r in rows)
                     for k in ("tp2", "target", "sl", "locked_sl", "runner", "adaptive", "quant_time", "reconcile", "other")},
    )
    return out


async def build_paper_snapshot(bot):
    if not bot.connector.paper:
        raise ValueError("Paper stats require paper connector")
    sig = bot._sig
    symbols = {p["symbol"] for p in bot.risk.get_positions()}
    async def price(sym):
        try:
            ticker = await asyncio.wait_for(bot.connector.fetch_ticker(sym), timeout=5)
            for field in ("mark", "markPrice", "last"):
                mark = number(ticker.get(field))
                if mark is not None and mark > 0:
                    return sym, mark
        except Exception:
            pass
        return sym, None
    marks = dict(await asyncio.gather(*(price(s) for s in symbols)))
    positions = []
    for p in bot.risk.get_positions():
        sym, strategy = p["symbol"], p.get("strategy") or ""
        pp = sig._paper_positions.get(sig._paper_key(sym, strategy))
        legacy = not pp or pp.get("ledger_version") != 2
        entry = number(p.get("entry"))
        actual = number(p.get("amount"))
        # Account valuation uses ledger quantity, not an invented legacy correction.
        amount = number(pp.get("amount")) if pp else None
        lev = number(pp.get("leverage")) if pp else None
        if not lev and pp:
            lev = PAPER_LEVERAGE if getattr(bot.connector, "_futures", False) else 1
        mark = marks.get(sym)
        side = str(p.get("side") or "").lower()
        sl = number(p.get("stop_loss"))
        pnl = margin = None
        if entry and amount is not None and lev and lev > 0:
            margin = entry*amount/lev
            if mark is not None and side in ("long","short","buy","sell"):
                pnl = ((mark-entry) if side in ("long","buy") else (entry-mark))*amount
                pnl -= (entry+mark)*amount*(pp.get("paper_fee_rate") or PAPER_TAKER_FEE)
        locked = bool(sl and entry and (sl >= entry if side in ("long","buy") else sl <= entry))
        positions.append(dict(symbol=sym, strategy=strategy, side=side,
                              entry=entry, amount=actual, ledger_amount=amount,
                              mark=mark, upnl=pnl, margin=margin, sl=sl, locked=locked,
                              tp1=pp.get("tp1") if pp else None,
                              tp1_hit=pp.get("tp1_hit") if pp and not legacy else None,
                              tp2=p.get("take_profit"), legacy=legacy,
                              tp1_close_pct=pp.get("tp1_close_pct") if pp else None,
                              target_tier=pp.get("target_tier") if pp else None,
                              quant_version=pp.get("quant_version") if pp else None,
                              initial_risk=number(pp.get("risk_price")) if pp else None,
                              module=module_name(pp) if pp else "UNKNOWN",
                              ts=pp.get("ts") if pp else None))
    def complete_sum(key):
        return sum(p[key] for p in positions) if all(p[key] is not None for p in positions) else None
    floating, margin = complete_sum("upnl"), complete_sum("margin")
    cash = sig.paper_balance
    baseline = sig.stats_start_balance
    equity = cash+floating if floating is not None else None
    snap = dict(source="paper_ledger_v2", mode="PAPER", active_version=getattr(bot,"_structure_log_version",None), starting_balance=baseline,
                stats_epoch=dict(sig._stats_epoch),
                balance=cash, realized_pnl=cash-baseline, equity=equity,
                available=equity-margin if equity is not None and margin is not None else None,
                used_margin=margin, unrealized_pnl=floating,
                return_pct=(equity/baseline-1)*100 if equity is not None and baseline else None,
                position_list=positions, open_positions=len(positions), pending=len(sig._pending),
                _ledger=[dict(r) for r in sig._outcomes], _fired=[dict(r) for r in sig._fired])
    return apply_paper_stats_window(snap)


def render_paper_stats(s):
    line = "――――――――――――――"
    v53=s.get("active_version")==v51cfg.TRI_VERSION
    v52=s.get("active_version")==v51cfg.ACTIVE_VERSION
    v51=s.get("active_version") in v51cfg.MOMENTUM_VERSIONS
    vers="V5.3" if v53 else "V5.2" if v52 else "V5.1"
    perf = s["momentum_v53_view" if v53 else "momentum_v52_view" if v52 else "momentum_v51_view" if v51 else "structure_v3_view"]
    def fmt(v, spec=".2f"):
        return "N/A" if v is None else format(v,spec)
    def pct(v):
        return "N/A" if v is None else f"{v:.1f}%"
    def rfmt(v):
        return "N/A" if v is None else f"{v:+.2f}R"
    def usd(v, signed=False):
        if v is None:
            return "N/A"
        return (("-" if v < 0 else "+" if signed else "") + "$" + format(abs(v),",.2f"))
    def dt(ts):
        return datetime.fromtimestamp(ts,timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if ts else "No retained records"
    lines = [f"📊 SENTINEL {vers} — PAPER" if v51 else "📊 SENTINEL STRUCTURE V3.2 — PAPER", f"Account since: {dt(s['since'])}",
             f"Performance: {vers} only | Account: full PAPER ledger" if v51 else "Performance: V3 series | Account: full PAPER ledger"]
    if v51:
        lines.append(f"Post-close symbol cooldown: {v51cfg.POST_CLOSE_COOLDOWN_MINUTES}m (new engine candle close required)")
    lines += ["", f"📌 OPEN POSITIONS ({s['open_positions']})", line]
    for p in s["position_list"]:
        icon = "🟢" if p["side"] in ("buy","long") else "🔴"
        hit = "N/A" if p["tp1"] is None else "✅" if p["tp1_hit"] is True else "WAIT" if p["tp1_hit"] is False else "N/A"
        held = "N/A" if not p["ts"] else f"{max(0,(time.time()-p['ts']/1000)/3600):.1f}h"
        pname=str(p['strategy']).replace("SentinelV9(","SentinelV5.3(" if is_v53_trade(p) else "SentinelV5.2(" if is_v52_trade(p) else "SentinelV5.1(") if (is_v51_trade(p) or is_v52_trade(p) or is_v53_trade(p)) else p['strategy']
        lines += [f"{icon} {p['symbol']} {p['side'].upper()}", f"Strategy: {pname}",
                  f"Module: {MODULE_LABELS.get(p['module'], p['module'])}", f"Entry : {fmt(p['entry'],',.6g')} | Now : {fmt(p['mark'],',.6g')}",
                  f"Size  : {fmt(p['amount'],'.8g')} | PnL : {usd(p['upnl'],True)}",
                  f"SL    : {fmt(p['sl'],',.8g')}" + (" (LOCK)" if p["locked"] else ""),
                  "TP1   : N/A (single TP)" if p["module"] in v51cfg.FIXED_MODULES else f"TP1   : {fmt(number(p['tp1']),',.8g')} {hit}",
                  f"Runner: Chandelier 22/3 | Held: {held}" if p["module"] in v51cfg.RUNNER_MODULES else f"TP    : {fmt(number(p['tp2']),',.8g')} | Held: {held}" if p["module"] in v51cfg.FIXED_MODULES else f"TP2   : {fmt(number(p['tp2']),',.8g')} | Held: {held}"]
        if v51:
            scope = "active" if (is_v53_trade(p) if v53 else is_v52_trade(p) if v52 else is_v51_trade(p)) else f"legacy / excluded from {vers}"
            lines.append(f"Entry version: {entry_version_label(p)} ({scope})")
        if p["module"]==v51cfg.HYBRID_MODULE:
            lines.append("Exit: fixed TP 1.50R / 100%; hard SL, 24h time exit")
        elif p["module"]==v51cfg.HUNTER_MODULE:
            lines.append("Exit: fixed TP 1.35R / 100%; hard SL, no runner")
        elif p["module"] in v51cfg.RUNNER_MODULES:
            lines.append("Exit: TP1 1.50R / 50% | BE+0.15R | Chandelier runner (no fixed TP2)")
        elif p["module"] in ("VOLATILITY_EXPANSION","BB_TRENDLINE","OB_STRUCTURE_VWAP","FIB_TRENDLINE_PROFILE",v51cfg.LEGACY_FIXED_MODULE):
            trim = number(p.get("tp1_close_pct"),.30)
            risk = p.get("initial_risk")
            tp2_r = abs(p["tp2"]-p["entry"])/risk if risk and p["tp2"] and p["entry"] else None
            tp1_r=abs(float(p["tp1"])-p["entry"])/risk if risk and p["tp1"] and p["entry"] else None
            lines.append(f"Exit: TP1 {fmt(tp1_r,'.2f') if p['module']==v51cfg.LEGACY_FIXED_MODULE else '1.5'}R / {trim:.0%} | TP2 {fmt(tp2_r,'.2f')}R / {1-trim:.0%} | {p.get('target_tier') or 'V2.0 LEGACY'}")
        if p["legacy"]:
            lines.append(f"Legacy ledger size: {fmt(p['ledger_amount'],'.8g')} (estimated PnL/margin)")
        lines.append("")
    if not s["position_list"]:
        lines.append("None")
    lines += ["💰 ACCOUNT BALANCE — PAPER", line,
              f"Starting Balance : {usd(s['starting_balance'])}",
              f"Current Equity   : {usd(s['equity'])}",
              f"Available Balance: {usd(s['available'])}",
              f"Used Margin      : {usd(s['used_margin'])}",
              f"Realized PnL (all): {usd(s['realized_pnl'],True)}" if v51 else f"Realized PnL     : {usd(s['realized_pnl'],True)}",
              f"Unrealized PnL   : {usd(s['unrealized_pnl'],True)} (est. net)",
              f"ROI              : {fmt(s['return_pct'],'+.2f')}%",
              "", f"📈 {vers} — CLOSED ROUND TRIPS" if v51 else "📈 V3 — CLOSED ROUND TRIPS", line,
              f"Trades: {perf['trades']} ({perf['wins']}W / {perf['losses']}L / {perf['breakeven']}BE)",
              f"Win Rate: {pct(perf['win_rate'])}",
              f"Net PnL: {usd(perf['net_pnl'],True)}",
              f"Total R: {rfmt(perf['total_r'])} | Avg R: {rfmt(perf['avg_r'])}",
              f"Avg Win/Loss: {rfmt(perf['avg_win_r'])} / {rfmt(perf['avg_loss_r'])}",
              f"Profit Factor: {perf['profit_factor'] if isinstance(perf['profit_factor'],str) else fmt(perf['profit_factor'])} | Streak: {perf['streak_label']}",
              f"TP1 hit: {perf['tp1']} (unknown: {perf['tp1_unknown']})",
              f"TP2: {perf['exit_counts']['tp2']} | Other target: {perf['exit_counts']['target']}",
              f"SL: {perf['exit_counts']['sl']} | Locked SL: {perf['exit_counts']['locked_sl']}",
              f"Runner exits: {perf['exit_counts']['runner']} | Reconciles: {perf['exit_counts']['reconcile']} | Other: {perf['exit_counts']['other']}",
              f"Adaptive early exits: {perf['exit_counts'].get('adaptive', 0)}",
              f"Time exits: {perf['exit_counts'].get('quant_time',0)}",
              f"Account signals: {s['signals_fired']} | Pending: {s['pending']}",
              "Account realized includes open partials since stats baseline.",
              ""]
    for title, key in (("🎯 BY STRATEGY","by_strategy"),("🌐 BY SYMBOL","per_symbol"),("🧩 BY MODULE","by_module")):
        lines += [title,line]
        for name,d in perf[key].items():
            if key == "by_module":
                lines.append(MODULE_LABELS.get(name,name))
            else:
                lines.append(name.replace("SentinelV9(",f"Sentinel{vers}(") if v51 and key=="by_strategy" else name)
            wr = f"{d['win_rate']:.1f}%" if d['win_rate'] is not None else "N/A"
            rr = f"{d['total_r']:+.2f}R" if d['total_r'] is not None else "N/A"
            lines.append(f"{d['trades']} closes | WR {wr} | {usd(d['net_pnl'],True)} | {rr}")
        if not perf[key]:
            lines.append("None")
        lines.append("")
    lines += [f"📝 {vers} — LAST 5 CLOSES" if v51 else "📝 LAST 5 CLOSES",line]
    for i,r in enumerate(perf["last5"],1):
        pnl = number(r.get("pnl_usd"),0)
        icon = "✅" if pnl>0 else "❌" if pnl<0 else "➖"
        lines.append(f"{i}. {icon} {symbol_name(r)} {str(r.get('side','')).upper()} {usd(pnl,True)} | {fmt(number(r.get('pnl_r')),'+.2f')}R — {r.get('reason','')}")
    if not perf["last5"]:
        lines.append("None")
    if v51:
        prior = s["prior_strategy_view"]
        lines += ["", "📚 LEGACY / PRIOR STRATEGY CLOSES", line,
                  f"Separate from {vers} performance (same stats window).",
                  f"Trades: {prior['trades']} ({prior['wins']}W / {prior['losses']}L / {prior['breakeven']}BE)",
                  f"Net PnL: {usd(prior['net_pnl'],True)} | Total R: {rfmt(prior['total_r'])}",
                  f"All closed round trips: {s['trades']} | Net {usd(s['net_pnl'],True)}"]
        for name, d in prior["by_version"].items():
            lines.append(f"{name}: {d['trades']} closes | {usd(d['net_pnl'],True)}")
        if prior["last5"]:
            lines.append("Last 5 legacy / prior closes:")
        for i, r in enumerate(prior["last5"],1):
            pnl = number(r.get("pnl_usd"),0)
            icon = "✅" if pnl>0 else "❌" if pnl<0 else "➖"
            lines.append(f"{i}. {icon} {symbol_name(r)} {str(r.get('side','')).upper()} "
                         f"{usd(pnl,True)} | {rfmt(number(r.get('pnl_r')))}")
            lines.append(f"{entry_version_label(r)} · {MODULE_LABELS.get(module_name(r),module_name(r))}"
                         f" — {r.get('reason','')}")
    lines += ["", f"⏱ Updated: {dt(time.time())}"]
    return "\n".join(lines)


def telegram_chunks(message, limit=3900):
    """Telegram counts UTF-16 units; preserve line boundaries where possible."""
    current = ""
    for line in message.splitlines():
        for char in line+"\n":
            if len(current.encode("utf-16-le"))//2 + (2 if ord(char)>0xffff else 1) > limit:
                idx = current.rfind("\n")
                if idx > 0:
                    yield current[:idx]
                    current = current[idx+1:]
                else:
                    yield current
                    current = ""
            current += char
    if current.strip():
        yield current.rstrip()
