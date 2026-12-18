"""Adaptive /stats — built from OKX positions-history so the numbers match the
OKX app exactly.

Source-of-truth rules (see the product spec):
  * Trades / Win-rate / PnL come from OKX positions-history rows. ONE row = one
    round-trip position (open -> fully closed; any T1/T2 partials are already
    collapsed by OKX). We use OKX's own `realized_pnl` (= pnl - fees - funding)
    verbatim — never recompute PnL.
  * TP1/TP2/SL breakdown needs a target concept OKX doesn't have, so it comes
    from the bot's LOCAL journal (signal_state outcomes). IRON RULE: the
    denominator is the OKX trade count, not the journal count — trades with no
    journal match are reported as "Untracked", never silently dropped.
  * OVERALL resets monthly (current UTC month); BY SYMBOL is all-time since the
    configured start date.

Rendered as PLAIN TEXT (no Markdown/parse_mode) with emoji + "――――――" rules,
because Telegram would otherwise show raw * and _ characters.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

RULE = "――――――――――――――"


def _sym_short(symbol: str) -> str:
    return (symbol or "").split("/")[0].split("-")[0].upper()


def since_ts_for(date_str: str = "2026-07-16") -> int:
    dt = datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def _month_bounds(now_ms: int):
    """Return (cur_start_ms, cur_label, prev_start_ms, prev_label) in UTC."""
    now = datetime.fromtimestamp(now_ms / 1000, tz=timezone.utc)
    cur_start = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
    if now.month == 1:
        prev_start = datetime(now.year - 1, 12, 1, tzinfo=timezone.utc)
    else:
        prev_start = datetime(now.year, now.month - 1, 1, tzinfo=timezone.utc)
    return (int(cur_start.timestamp() * 1000), cur_start.strftime("%B %Y"),
            int(prev_start.timestamp() * 1000), prev_start.strftime("%B %Y"))


def _age_str(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 3600:
        return f"{seconds // 60}m ago"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}h ago"
    return f"{seconds / 86400:.1f}d ago"


def _classify(outcome: dict) -> str:
    """Map a journal outcome to TP1 / TP2 / SL for the breakdown. Best-effort:
    a losing close is SL; a winner that ran well past the first target is TP2,
    a smaller winner is TP1."""
    reason = (outcome.get("reason") or "").lower()
    won = bool(outcome.get("won"))
    pnl_r = outcome.get("pnl_r") or 0.0
    if not won or "stop_loss" in reason or "hard_sl" in reason:
        return "sl"
    if "tp2" in reason or "take_profit" in reason or "hard_tp" in reason or pnl_r >= 1.2:
        return "tp2"
    return "tp1"  # any smaller win / trailed-BE / 0.8R lock / early trend-exit in profit


def _match_journal(okx_trade: dict, journal: list[dict], used: set) -> dict | None:
    """Find the journal outcome for an OKX position by symbol + close time
    proximity (OKX close_ts vs journal ts, within 15 min)."""
    short = _sym_short(okx_trade["symbol"])
    ct = okx_trade["close_ts"]
    best, best_dt = None, 15 * 60_000 + 1
    for i, o in enumerate(journal):
        if i in used or _sym_short(o.get("symbol", "")) != short:
            continue
        dt = abs(int(o.get("ts", 0)) - ct)
        if dt < best_dt:
            best, best_dt, best_i = o, dt, i
    if best is not None:
        used.add(best_i)
    return best


def build_adaptive_stats(okx_positions: list[dict], journal_outcomes: list[dict],
                         open_positions_detail: list[dict] | None,
                         balance: float | None, since_ms: int,
                         now_ms: int | None = None) -> dict:
    now_ms = now_ms or int(time.time() * 1000)
    cur_start, cur_label, prev_start, prev_label = _month_bounds(now_ms)

    trades = [t for t in okx_positions if t.get("close_ts", 0) >= since_ms]
    trades.sort(key=lambda t: t.get("close_ts", 0))

    # ── OVERALL (current month) ───────────────────────────────────────────
    month = [t for t in trades if t["close_ts"] >= cur_start]
    n = len(month)
    wins = sum(1 for t in month if t["realized_pnl"] > 0)
    losses = n - wins
    net = round(sum(t["realized_pnl"] for t in month), 2)
    prev_net = round(sum(t["realized_pnl"] for t in trades
                         if prev_start <= t["close_ts"] < cur_start), 2)

    # TP1/TP2/SL from journal, denominator = OKX month trade count
    used: set = set()
    tp1 = tp2 = sl = tracked = 0
    for t in month:
        o = _match_journal(t, journal_outcomes, used)
        if o is None:
            continue
        tracked += 1
        cat = _classify(o)
        tp1 += cat == "tp1"; tp2 += cat == "tp2"; sl += cat == "sl"
    untracked = n - tracked

    # ── BY SYMBOL (all-time since since_ms) ───────────────────────────────
    per: dict[str, dict] = {}
    for t in trades:
        d = per.setdefault(_sym_short(t["symbol"]), {"trades": 0, "wins": 0, "net": 0.0})
        d["trades"] += 1
        d["wins"] += 1 if t["realized_pnl"] > 0 else 0
        d["net"] += t["realized_pnl"]
    total_n = len(trades)
    total_wins = sum(1 for t in trades if t["realized_pnl"] > 0)
    total_net = round(sum(t["realized_pnl"] for t in trades), 2)

    # ── LAST 5 (by close time, across symbols) ────────────────────────────
    last5 = [{
        "short": _sym_short(t["symbol"]), "side": t.get("side", ""),
        "net": round(t["realized_pnl"], 2), "won": t["realized_pnl"] > 0,
        "age_s": max(0, int((now_ms - t["close_ts"]) / 1000)),
    } for t in reversed(trades[-5:])]

    open_list = []
    for p in (open_positions_detail or []):
        entry = p.get("entry_price") or 0.0
        mark = p.get("mark_price") or entry
        amt = p.get("amount") or 0.0
        upnl = p.get("unrealized_pnl")
        if upnl is None and entry:
            sign = 1 if p.get("side") == "long" else -1
            upnl = sign * (mark - entry) * amt
        open_list.append({
            "short": _sym_short(p.get("symbol", "")), "side": p.get("side", ""),
            "amount": amt, "entry": entry,
            "notional": round(p.get("notional") or (amt * mark), 2),
            "upnl": round(upnl, 2) if upnl is not None else None,
        })

    return {
        "source": "okx",
        "balance": balance,
        "month_label": cur_label, "prev_month_label": prev_label,
        "trades": n, "wins": wins, "losses": losses,
        "win_rate": round(wins / n * 100) if n else 0,
        "net_pnl": net, "prev_month_pnl": prev_net,
        "tp1": tp1, "tp2": tp2, "sl": sl, "untracked": untracked,
        "per_symbol": {k: {"trades": v["trades"],
                           "win_rate": round(v["wins"] / v["trades"] * 100) if v["trades"] else 0,
                           "net": round(v["net"], 2)} for k, v in per.items()},
        "total": {"trades": total_n,
                  "win_rate": round(total_wins / total_n * 100) if total_n else 0,
                  "net": total_net},
        "open_list": open_list,
        "last5": last5,
    }


def _money(v: float) -> str:
    return f"{'+' if v >= 0 else '-'}${abs(v):,.2f}"


def render_adaptive_stats(s: dict) -> str:
    """Render source-separated stats with explicit measurement windows."""
    if s.get("source") != "okx":
        bal = s.get("balance")
        return "\\n".join([
            "📊 TRADING PERFORMANCE — LOCAL JOURNAL",
            RULE,
            f"💰 Exchange balance: {_money(bal)}" if bal is not None else "💰 Exchange balance: —",
            "⚠️ OKX closed-position history unavailable; no exchange P&L is inferred.",
            f"Journal closed trades: {s.get('trades', 0)}",
            f"Win rate: {s.get('win_rate', 0)}%",
            f"Journal net P&L: {_money(s.get('total_pnl_usd', 0.0) or 0.0)}",
            f"Journal model balance: {_money(s.get('paper_balance', 0.0) or 0.0)}",
        ])

    lines = [
        "📊 TRADING PERFORMANCE",
        RULE,
        "SOURCE: OKX positions history (realized P&L, post fees/funding)",
        f"💰 Account balance: {_money(s['balance'])}" if s.get("balance") is not None else "💰 Account balance: —",
        f"📌 Open positions: {len(s.get('open_list', []))}",
        "",
        RULE,
        f"📈 CLOSED PERFORMANCE — {s.get('month_label', 'Current month')} (UTC)",
        RULE,
        f"Closed trades : {s.get('trades', 0)}  |  {s.get('wins', 0)}W / {s.get('losses', 0)}L",
        f"Win rate      : {s.get('win_rate', 0):.1f}%",
        f"Net realized  : {_money(s.get('net_pnl', 0.0))}",
        f"TP1 / TP2 / SL: {s.get('tp1', 0)} / {s.get('tp2', 0)} / {s.get('sl', 0)}",
    ]
    if s.get("untracked", 0):
        lines.append(f"Untracked     : {s['untracked']} (no matching local exit record)")
    lines.append(f"Previous month: {_money(s.get('prev_month_pnl', 0.0))} ({s.get('prev_month_label', 'previous month')})")

    journal = s.get("journal_model") or {}
    if journal:
        lines += [
            "",
            RULE,
            "🧪 LOCAL PAPER JOURNAL MODEL — NOT OKX P&L",
            RULE,
            f"Model balance : {_money(journal.get('balance', 0.0) or 0.0)}",
            f"Start balance : {_money(journal.get('start_balance', 0.0) or 0.0)}",
            f"Model net P&L : {_money(journal.get('net_pnl', 0.0) or 0.0)}",
            f"Model return  : {float(journal.get('return_pct', 0.0) or 0.0):+.2f}%",
            f"Journal closes: {journal.get('trades', 0)}",
        ]

    open_list = s.get("open_list", [])
    if open_list:
        lines += ["", RULE, "📍 OPEN POSITIONS — LIVE SNAPSHOT", RULE]
        for p in open_list:
            icon = "🟢" if p.get("side") == "long" else "🔴"
            upnl = "—" if p.get("upnl") is None else _money(p["upnl"])
            lines.append(
                f"{icon} {p.get('short')} {str(p.get('side', '')).upper()} | "
                f"Qty {p.get('amount', 0):g} | Entry {_price if False else format(p.get('entry', 0), ',.4f')} | "
                f"Notional {_money(p.get('notional', 0))} | uPnL {upnl}")

    strategies = s.get("strategy_breakdown_7d") or {}
    if strategies:
        lines += ["", RULE, "🧭 BY STRATEGY — LAST 7 DAYS (LOCAL JOURNAL)", RULE]
        for name, d in sorted(strategies.items(), key=lambda kv: kv[1].get("net_pnl", 0)):
            closed = d.get("closed", d.get("wins", 0) + d.get("losses", 0))
            wr = "—" if d.get("win_rate") is None else f"{d['win_rate']:.1f}%"
            pf = "—" if d.get("profit_factor") is None else f"{d['profit_factor']:.2f}"
            lines.append(
                f"{name}: {d.get('signals', 0)} signals | {closed} closed "
                f"({d.get('wins', 0)}W/{d.get('losses', 0)}L) | WR {wr}")
            lines.append(
                f"   Journal P&L {_money(d.get('net_pnl', 0))} | "
                f"R {d.get('total_r', 0):+.2f} | Avg {d.get('avg_r', 0) if d.get('avg_r') is not None else 0:+.2f}R | PF {pf}")

    per = s.get("per_symbol", {})
    if per:
        lines += ["", RULE, "🌐 BY SYMBOL — ALL HISTORY SINCE CONFIGURED START DATE", RULE]
        for sym, d in sorted(per.items(), key=lambda kv: -kv[1]["net"]):
            lines.append(
                f"{sym}: {d['trades']} closed | WR {d['win_rate']:.1f}% | Net {_money(d['net'])}")
        total = s.get("total", {})
        lines.append(
            f"TOTAL: {total.get('trades', 0)} closed | WR {total.get('win_rate', 0):.1f}% | "
            f"Net {_money(total.get('net', 0.0))}")

    last = s.get("last5", [])
    if last:
        lines += ["", RULE, "🕒 LAST 5 CLOSED TRADES — OKX", RULE]
        for i, t in enumerate(last, 1):
            icon = "✅" if t.get("won") else "❌"
            lines.append(
                f"{i}. {icon} {t.get('short')} {str(t.get('side', '')).upper()} "
                f"{_money(t.get('net', 0.0))} | {_age_str(t.get('age_s', 0))}")

    lines += ["", RULE, "Definitions: WR = winning closed positions / all closed positions.",
              "OKX P&L and local journal model are separate accounting records."]
    return "\\n".join(lines)
