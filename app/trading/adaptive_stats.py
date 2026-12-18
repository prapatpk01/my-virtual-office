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
    """Render one consistent /stats report. PAPER uses the local journal;
    LIVE uses OKX realized positions history. Never mix their balances/PnL."""
    paper = s.get("mode", "PAPER" if s.get("source") == "internal" else "LIVE") == "PAPER"
    mode = "PAPER" if paper else "LIVE"
    balance = s.get("balance")
    money = lambda v: f"{'+' if float(v or 0) >= 0 else '-'}${abs(float(v or 0)):,.2f}"
    pct = lambda v: f"{float(v):+.2f}%" if v is not None else "N/A"
    val = lambda v, suffix="": f"{v}{suffix}" if v is not None else "N/A"
    sep = RULE
    lines = [
        f"📊 TRADING STATS — {'📄 PAPER' if paper else '💰 LIVE'}",
        sep,
        "💰 ACCOUNT OVERVIEW",
        f"Account Balance : {money(balance) if balance is not None else 'N/A'}",
        f"Open Positions : {s.get('open_positions', len(s.get('open_list', [])))}",
        f"Unrealized PnL : {money(s.get('unrealized_pnl')) if s.get('unrealized_pnl') is not None else 'N/A'}",
        "",
        sep,
        "📈 PERFORMANCE",
        sep,
        f"Closed Trades : {s.get('trades', 0)}",
        f"Wins / Losses : {s.get('wins', 0)}W / {s.get('losses', 0)}L",
        f"Win Rate : {val(s.get('win_rate'), '%')}",
        f"Net PnL : {money(s.get('net_pnl', s.get('total_pnl_usd', 0)))}",
        f"Return : {pct(s.get('return_pct'))}",
        f"Total R : {val(s.get('total_r'), 'R')}",
        f"Avg R / Trade : {val(s.get('avg_r'), 'R')}",
        f"Avg Win / Loss : {val(s.get('avg_win_r'), 'R')} / {val(s.get('avg_loss_r'), 'R')}",
        f"Profit Factor : {val(s.get('profit_factor'))}",
        f"Current Streak : {s.get('streak_label', '—')}",
        "",
        sep,
        "⚡ ACTIVITY",
        sep,
        f"Signals Fired : {s.get('signals_fired', s.get('signals_7d', 0))}",
        f"Signals / Day : {val(s.get('signals_per_day'))}",
        f"Pending Signals : {s.get('pending', 0)}",
    ]

    # Detailed open positions are shown independently from the position count.
    open_positions = s.get("position_list") or s.get("open_list") or []
    if open_positions:
        lines += ["", sep, "📌 OPEN POSITIONS", sep]
        for i, p in enumerate(open_positions, 1):
            symbol = p.get("symbol") or p.get("short") or "N/A"
            raw_side = str(p.get("side") or "").strip().lower()
            if raw_side in ("long", "buy"):
                side = "🟢 LONG"
            elif raw_side in ("short", "sell"):
                side = "🔴 SHORT"
            else:
                side = f"⚪ {raw_side.upper() or 'N/A'}"
            strategy = p.get("strategy") or "UNASSIGNED"
            entry = p.get("entry", p.get("entry_price"))
            amount = p.get("amount")
            sl = p.get("stop_loss", p.get("sl"))
            tp = p.get("take_profit", p.get("tp"))
            mark = p.get("mark", p.get("mark_price"))
            upnl = p.get("upnl", p.get("unrealized_pnl"))
            price = lambda x: f"{float(x):,.6f}".rstrip("0").rstrip(".") if x is not None else "N/A"
            lines += [
                f"{i}. {symbol} | {side}",
                f"   Strategy : {strategy}",
                f"   Entry : {price(entry)} | Amount : {val(amount)}",
                f"   Mark : {price(mark)}",
                f"   SL : {price(sl)} | TP : {price(tp)}",
                f"   Unrealized PnL : {money(upnl) if upnl is not None else 'N/A'}",
            ]
    else:
        lines += ["", sep, "📌 OPEN POSITIONS", sep, "No open positions"]

    strategies = s.get("strategy_breakdown_7d") or {}
    if strategies:
        lines += ["", sep, "🎯 BY STRATEGY — 7D", sep]
        for name, d in sorted(strategies.items()):
            wr = val(d.get("win_rate"), "%")
            lines += [
                str(name).upper(),
                f"Signals : {d.get('signals', 0)}",
                f"Closed Trades : {d.get('closed', d.get('wins', 0) + d.get('losses', 0))}",
                f"Win Rate : {wr}",
                f"Net PnL : {money(d.get('net_pnl', 0))}",
                f"Total R : {val(d.get('total_r'), 'R')}",
            ]

    per = s.get("per_symbol") or {}
    if per:
        lines += ["", sep, "🌐 BY SYMBOL", sep]
        for sym, d in sorted(per.items(), key=lambda kv: -float(kv[1].get("net", 0) or 0)):
            wr = val(d.get("win_rate"), "%")
            lines.append(
                f"{sym} | {d.get('trades', 0)} trades | {wr} WR | "
                f"{money(d.get('net', 0))} | {val(d.get('total_r'), 'R')}")

    last = s.get("last5") or s.get("last_trades") or []
    if last:
        lines += ["", sep, "📝 LAST 5 CLOSED TRADES", sep]
        for i, t in enumerate(last[:5], 1):
            net = t.get("net", t.get("pnl_usd", 0))
            side = str(t.get("side", "")).upper()
            symbol = t.get("short") or _sym_short(t.get("symbol", ""))
            r_value = t.get("pnl_r")
            r_text = f" | {float(r_value):+.2f}R" if r_value is not None else ""
            age = f" | {_age_str(t.get('age_s', 0))}" if t.get("age_s") is not None else ""
            icon = "✅" if float(net or 0) > 0 else "❌"
            lines.append(f"{i}. {icon} {symbol} {side} {money(net)}{r_text}{age}")

    if strategies:
        lines += ["", sep, "🧩 MULTI-STRATEGY — BY MODULE", sep]
        for name, d in sorted(strategies.items()):
            closed = d.get("closed", d.get("wins", 0) + d.get("losses", 0))
            lines.append(
                f"{str(name).upper()} | {closed} trades | {val(d.get('win_rate'), '%')} WR | "
                f"{money(d.get('net_pnl', 0))} | {val(d.get('total_r'), 'R')}")

    lines += ["", sep, f"⏱️ Updated : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
              f"📡 Mode : {mode}"]
    return "\n".join(lines)
