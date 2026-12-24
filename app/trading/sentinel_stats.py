"""Read-only PAPER reporting, using one closed-round-trip ledger.

Unaudited legacy values are explicitly identified; audited repair retains originals.
All performance sections use the same time window and signed net PnL.
"""
import asyncio
import math
import time
from datetime import datetime, timezone

from .signal_state import PAPER_START_BALANCE, PAPER_LEVERAGE, PAPER_TAKER_FEE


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


MODULES = ("MEAN_REVERSION", "VOLATILITY_EXPANSION", "TREND", "RANGE", "BREAKOUT", "SMC_ICT", "BB_TRENDLINE", "OB_STRUCTURE_VWAP", "FIB_TRENDLINE_PROFILE")

def module_name(row):
    for value in (row.get("module"), row.get("setup_engine"), (row.get("engine_context") or {}).get("setup_engine")):
        if value in MODULES:
            return value
    return "UNKNOWN"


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
    out["structure_v3"] = metrics([r for r in rows if r.get("quant_version")=="STRUCTURE3.0"])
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
    snap = dict(source="paper_ledger_v2", mode="PAPER", starting_balance=baseline,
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
    def fmt(v, spec=".2f"):
        return "N/A" if v is None else format(v,spec)
    def usd(v, signed=False):
        if v is None:
            return "N/A"
        return (("-" if v < 0 else "+" if signed else "") + "$" + format(abs(v),",.2f"))
    def dt(ts):
        return datetime.fromtimestamp(ts,timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if ts else "No retained records"
    lines = ["📊 SENTINEL STRUCTURE V3.0 — PAPER", f"Stats since: {dt(s['since'])}",
             "Window: Quant V2 ledger (retained since reset)" if s.get("stats_epoch") else "Window: retained ledger / last reset", "", f"📌 OPEN POSITIONS ({s['open_positions']})", line]
    for p in s["position_list"]:
        icon = "🟢" if p["side"] in ("buy","long") else "🔴"
        hit = "N/A" if p["tp1"] is None else "✅" if p["tp1_hit"] is True else "WAIT" if p["tp1_hit"] is False else "N/A"
        held = "N/A" if not p["ts"] else f"{max(0,(time.time()-p['ts']/1000)/3600):.1f}h"
        lines += [f"{icon} {p['symbol']} {p['side'].upper()}", f"Strategy: {p['strategy']}",
                  f"Module: {p['module']}", f"Entry : {fmt(p['entry'],',.6g')} | Now : {fmt(p['mark'],',.6g')}",
                  f"Size  : {fmt(p['amount'],'.8g')} | PnL : {usd(p['upnl'],True)}",
                  f"SL    : {fmt(p['sl'],',.8g')}" + (" (LOCK)" if p["locked"] else ""),
                  f"TP1   : {fmt(number(p['tp1']),',.8g')} {hit}",
                  f"TP2   : {fmt(number(p['tp2']),',.8g')} | Held: {held}"]
        if p["module"] in ("VOLATILITY_EXPANSION","BB_TRENDLINE","OB_STRUCTURE_VWAP","FIB_TRENDLINE_PROFILE"):
            trim = number(p.get("tp1_close_pct"),.30)
            risk = p.get("initial_risk")
            tp2_r = abs(p["tp2"]-p["entry"])/risk if risk and p["tp2"] and p["entry"] else None
            lines.append(f"Exit: TP1 1.5R / {trim:.0%} | TP2 {fmt(tp2_r,'.2f')}R / {1-trim:.0%} | {p.get('target_tier') or 'V2.0 LEGACY'}")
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
              f"Realized PnL     : {usd(s['realized_pnl'],True)}",
              f"Unrealized PnL   : {usd(s['unrealized_pnl'],True)} (est. net)",
              f"ROI              : {fmt(s['return_pct'],'+.2f')}%",
              "", "📈 OVERALL — CLOSED ROUND TRIPS", line,
              f"Trades: {s['trades']} ({s['wins']}W / {s['losses']}L / {s['breakeven']}BE)",
              f"Win Rate: {fmt(s['win_rate'],'.1f')}%",
              f"Net PnL: {usd(s['net_pnl'],True)}",
              f"Total R: {fmt(s['total_r'],'+.2f')}R | Avg R: {fmt(s['avg_r'],'+.2f')}R",
              f"Avg Win/Loss: {fmt(s['avg_win_r'],'+.2f')}R / {fmt(s['avg_loss_r'],'+.2f')}R",
              f"Profit Factor: {s['profit_factor'] if isinstance(s['profit_factor'],str) else fmt(s['profit_factor'])} | Streak: {s['streak_label']}",
              f"TP1 hit: {s['tp1']} (unknown: {s['tp1_unknown']})",
              f"TP2: {s['exit_counts']['tp2']} | Other target: {s['exit_counts']['target']}",
              f"SL: {s['exit_counts']['sl']} | Locked SL: {s['exit_counts']['locked_sl']}",
              f"Runner exits: {s['exit_counts']['runner']} | Reconciles: {s['exit_counts']['reconcile']} | Other: {s['exit_counts']['other']}",
              f"Adaptive early exits: {s['exit_counts'].get('adaptive', 0)}",
              f"Quant time exits: {s['exit_counts'].get('quant_time',0)}",
              f"Signals: {s['signals_fired']} | Pending: {s['pending']}",
              f"Legacy closes: {s['legacy']} (historical sizing/R may be estimated)",
              "Account realized includes open partials since stats baseline.",
              ""]
    v3=s.get("structure_v3",{})
    lines += ["📊 STRUCTURE V3 ONLY",line,
              f"Trades: {v3.get('trades',0)} | WR: {fmt(v3.get('win_rate'),'.1f')}% | Net: {usd(v3.get('net_pnl'),True)}", ""]
    q=s.get("quant_only",{})
    lines += ["📊 QUANT V2 ONLY (excludes MS1.3 history)",line,
              f"Trades: {q.get('trades',0)} | WR: {fmt(q.get('win_rate'),'.1f')}% | Net: {usd(q.get('net_pnl'),True)}",
              f"PF: {q.get('profit_factor','N/A')} | Avg R: {fmt(q.get('avg_r'),'+.2f')}R", ""]
    q21=s.get("quant_v21",{})
    lines += ["📊 V2.1 ONLY",line,
              f"Trades: {q21.get('trades',0)} | WR: {fmt(q21.get('win_rate'),'.1f')}% | Net: {usd(q21.get('net_pnl'),True)}", ""]
    q22=s.get("quant_v22",{})
    lines += ["📊 V2.2 ONLY",line,
              f"Trades: {q22.get('trades',0)} | WR: {fmt(q22.get('win_rate'),'.1f')}% | Net: {usd(q22.get('net_pnl'),True)}", ""]
    for title, key in (("🎯 BY STRATEGY","by_strategy"),("🌐 BY SYMBOL","per_symbol"),("🧩 BY MODULE","by_module")):
        lines += [title,line]
        for name,d in s[key].items():
            lines.append(f"{name}: {d['trades']} closes | {fmt(d['win_rate'],'.1f')}% WR | {usd(d['net_pnl'],True)} | {fmt(d['total_r'],'+.2f')}R")
        if not s[key]:
            lines.append("None")
        lines.append("")
    lines += ["📝 LAST 5 CLOSES",line]
    for i,r in enumerate(s["last5"],1):
        pnl = number(r.get("pnl_usd"),0)
        icon = "✅" if pnl>0 else "❌" if pnl<0 else "➖"
        lines.append(f"{i}. {icon} {symbol_name(r)} {str(r.get('side','')).upper()} {usd(pnl,True)} | {fmt(number(r.get('pnl_r')),'+.2f')}R — {r.get('reason','')}")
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
