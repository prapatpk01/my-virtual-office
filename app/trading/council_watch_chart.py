"""Presentation-only Council candidate alerts: closed M15 and directional opinions.

The scenario arrows live in a separate, non-price panel. They are descriptive
votes, not projected prices, probabilities, targets, fills or order instructions.
"""
from __future__ import annotations

from datetime import datetime, timezone
import logging
import math
import os

from . import aegis, adaptive_council as council
from .aegis_alert_chart import price_text

logger = logging.getLogger("adaptive_v9_3h_sk")
PERIOD = 900
DIRECTIONS = {"LONG", "SHORT"}
ENGINE_NAMES = ("Momentum", "SMC", "Reversal", "Breakout", "Auction")
SIDE_COLORS = {"LONG": "#4ade80", "SHORT": "#f87171", "NEUTRAL": "#cbd5e1", "STALE": "#94a3b8"}
SIDE_MARKS = {"LONG": "▲", "SHORT": "▼", "NEUTRAL": "●", "STALE": "×"}
TELEGRAM_MARKS = {"LONG": "🟢 ▲", "SHORT": "🔴 ▼", "NEUTRAL": "⚪ ●", "STALE": "⚫ ×"}


def _closed_rows(candles, asof):
    """Copy only already-closed M15 candles; reject invalid or stale history."""
    if not math.isfinite(asof):
        return ()
    rows = []
    for item in candles[-145:]:
        r = aegis.candle(item)
        if r[0] + PERIOD > asof:
            continue
        if (not all(math.isfinite(v) for v in r) or r[0] % PERIOD or
                not 0 < r[3] <= min(r[1], r[4]) <= max(r[1], r[4]) <= r[2] or r[5] < 0):
            return ()
        if rows and rows[-1][0] >= r[0]:
            return ()
        rows.append(r)
    if not rows or asof - (rows[-1][0] + PERIOD) >= PERIOD:
        return ()
    return tuple(rows)


def _plan_levels(plan, side):
    """A plan must be actual engine output, directional, and internally valid."""
    if side not in DIRECTIONS or not isinstance(plan, dict) or plan.get("side") != side:
        return None
    try:
        entry, sl, tp1, tp2 = (float(plan[k]) for k in ("entry", "sl", "tp1", "tp2"))
        if not all(math.isfinite(v) and v > 0 for v in (entry, sl, tp1, tp2)):
            return None
        sign = 1 if side == "LONG" else -1
        if sign * (entry - sl) <= 0 or sign * (tp1 - entry) <= 0 or sign * (tp2 - tp1) < 0:
            return None
        if tp1 == tp2:
            levels = dict(entry=entry, sl=sl, tp=tp2)
        else:
            levels = dict(entry=entry, sl=sl, tp1=tp1, tp2=tp2)
        return tuple(levels.items())
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def _opinions(opinions, plans, emergency, checks, origin=None, engine_status=None):
    """Preserve factual opinion status (STALE / NEUTRAL never shows an arrow)."""
    rows = []
    elevated = bool(emergency and emergency.elevated)
    for i, o in enumerate(council.validated(opinions)):
        side = o.side if o.fresh and o.side in DIRECTIONS else "NEUTRAL" if o.fresh else "STALE"
        candidate = bool(o.fresh and o.candidate and side in DIRECTIONS)
        strength = "candidate" if candidate else "strong bias" if side in DIRECTIONS and o.strong else "weak bias" if side in DIRECTIONS else "abstain"
        extra = ("PASS" if checks.get(side, {}).get(o.family, False) else "WAIT") if elevated and side in DIRECTIONS else "N/A"
        plan = _plan_levels(plans.get(o.version), side) if candidate else None
        remaining = max(0, int((engine_status or {}).get(o.version, (0, 0))[1]))
        rows.append(dict(version=o.version, family=o.family, side=side, strength=strength,
                         candidate=candidate, extra=extra, plan=plan,
                         label=f"E{i+1}", name=ENGINE_NAMES[i] if len(opinions)==5 else o.family,
                         strong=bool(o.strong and side in DIRECTIONS), origin=o.version==origin,
                         pause_minutes=math.ceil(remaining/60)))
    return tuple(rows)


def _plan_text(levels):
    names = {"entry": "E", "sl": "SL", "tp": "TP", "tp1": "T1", "tp2": "T2"}
    return " · ".join(f"{names[k]} {price_text(v)}" for k, v in levels)


def _roles(o, telegram=False):
    parts = []
    if o["side"] in DIRECTIONS:
        parts.append("★ STRONG" if o["strong"] else "◇ WEAK")
    else:
        parts.append("ABSTAIN")
    if o["candidate"]:
        parts.append("SETUP")
    if o["origin"]:
        parts.append("👑 ORIGIN" if telegram else "ORIGIN")
    if o["pause_minutes"]:
        parts.append(("⏸ " if telegram else "II ") + f"VOTE ONLY {o['pause_minutes']}m")
    return " · ".join(parts)


def make_message(symbol, candles, bar_close, opinions, plans, vote, shock, *,
                 emergency=None, checks=None, guard="N/A", shadow=False, fallback="", engine_status=None):
    """Snapshot a no-fill Council alert. Failure always preserves the text alert."""
    try:
        ops = _opinions(opinions, plans, emergency, checks or {}, vote.origin, engine_status)
        mode = "SHADOW" if shadow else "LIVE" if len(ops)==5 else "PAPER"
        risk = (f"{shock.score}/100 {shock.direction}" if shock and shock.fresh else "M5 unavailable/stale")
        emergency_mode = emergency.mode if emergency else "N/A (shadow)"
        emergency_reason = emergency.reason if emergency else ""
        stamp = datetime.fromtimestamp(bar_close, timezone.utc).strftime("%m-%d %H:%M UTC")
        lines = [
            f"📡 CANDIDATE / WATCH — {mode} | {symbol}",
            "NO ORDER PLACED · not a fill",
            f"{TELEGRAM_MARKS.get(vote.side, '⚪')} {vote.action} {vote.side} · {vote.support}/{len(ops)} · opp {vote.opposing} · independent {vote.independent}",
            f"Origin: {vote.origin or 'none'} | {vote.reason}",
            f"Guard: {guard} | AEGIS {risk} (separate)",
            f"Emergency: {emergency_mode} {emergency_reason}".strip(),
        ]
        for o in ops:
            extra = f" | extra {o['extra']}" if emergency and emergency.elevated else ""
            lines.append(f"{TELEGRAM_MARKS[o['side']]} {o['label']} {o['name']} | {o['side']} · {_roles(o, telegram=True)}{extra}")
        vote_lines = list(lines)
        for o in ops:
            if o["plan"]:
                lines.append(f"Plan only {o['version']}: {_plan_text(o['plan'])}")
        lines.extend([f"As of {stamp} · M15 closed bars", "Direction markers = votes only, not price forecasts."])
        caption = "\n".join(lines)
        # Telegram captions are limited to 1024 UTF-16 units. Keep every vote
        # visible; plans remain on the chart and in the full text fallback.
        compact = "\n".join(vote_lines+[f"As of {stamp} · M15 closed", "Plan levels on chart · NO ORDER"])
        photo_caption = caption if len(caption.encode("utf-16-le"))//2<=1024 else compact
        # Snapshot all values before async render. Missing M15 is text only.
        try:
            rows = _closed_rows(candles, float(bar_close))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError):
            rows = ()
        if len(rows) < 25:
            return {"kind": "text", "text": caption + "\nM15 chart unavailable/stale."}
        return dict(kind="council_watch_chart", symbol=str(symbol), candles=rows,
                    opinions=ops, decision=dict(action=vote.action, side=vote.side,
                        reason=vote.reason, origin=vote.origin, support=vote.support,
                        opposing=vote.opposing, independent=vote.independent),
                    risk=risk, emergency=emergency_mode, emergency_reason=emergency_reason,
                    guard=str(guard), mode=mode, stamp=stamp, caption=photo_caption, full_caption=caption)
    except Exception:
        logger.exception("[COUNCIL WATCH | CHART] snapshot unavailable; text fallback")
        return {"kind": "text", "text": fallback or f"📡 CANDIDATE / WATCH | {symbol}\nNO ORDER PLACED."}


def _swing_levels(rows, wing=3):
    """Most recent confirmed swing high/low; only closed historical bars."""
    support = resistance = None
    for i in range(len(rows)-wing-1, max(wing, len(rows)-60)-1, -1):
        window = rows[i-wing:i+wing+1]
        if support is None and rows[i][3] == min(r[3] for r in window):
            support = rows[i][3]
        if resistance is None and rows[i][2] == max(r[2] for r in window):
            resistance = rows[i][2]
        if support is not None and resistance is not None:
            break
    return support, resistance


def render_chart(item, path):
    """Render closed M15 price panel + separate normalized vote arrows."""
    if len(item["candles"]) < 25:
        return False
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle, FancyArrowPatch, FancyBboxPatch
    from matplotlib.ticker import FuncFormatter
    import pandas as pd

    rows = item["candles"]
    visible = rows[-64:] if len(item["opinions"])==5 else rows[-80:]
    offset = len(rows)-len(visible)
    fig = None
    try:
        bg, fg, muted = "#101826", "#f8fafc", "#94a3b8"
        mobile = len(item["opinions"])==5
        fig = Figure(figsize=(9, 12.5) if mobile else (13.5, 8.2), facecolor=bg)
        FigureCanvasAgg(fig)
        ax = fig.add_axes([.12,.59,.83,.32] if mobile else [.07,.31,.57,.58])
        vol = fig.add_axes([.12,.52,.83,.055] if mobile else [.07,.13,.57,.14], sharex=ax)
        panel = fig.add_axes([.055,.055,.89,.405] if mobile else [.68,.12,.30,.78])
        panel.set_axis_off()
        for p in (ax,vol):
            p.set_facecolor(bg)
            p.tick_params(colors="#cbd5e1",labelsize=9)
            p.yaxis.label.set_color("#cbd5e1")
            p.grid(alpha=.18,color="#64748b",linestyle=":")
            for spine in p.spines.values():spine.set_color("#475569")
        for i,(_,o,h,l,c,v) in enumerate(visible):
            color="#16c784" if c>=o else "#ef5350"
            ax.vlines(i,l,h,color=color,linewidth=.8)
            ax.add_patch(Rectangle((i-.32,min(o,c)),.64,max(abs(c-o),c*1e-7),color=color,linewidth=.5))
            vol.bar(i,v,width=.68,color=color)
        closes = pd.Series([r[4] for r in rows])
        for n,color in ((9,"#fbbf24"),(21,"#60a5fa"),(50,"#c084fc")):
            vals=closes.ewm(span=n,adjust=False,min_periods=n).mean().iloc[offset:]
            ax.plot(range(len(visible)), vals, color=color, linewidth=1.1, label=f"M15 EMA{n} (visual)")
        for value,title,color in zip(_swing_levels(rows),("Swing support","Swing resistance"),("#94a3b8","#94a3b8")):
            if value is not None:
                ax.axhline(value,color=color,linestyle=":",linewidth=1,label=f"{title} {price_text(value)}")
        # Plot only one actual plan: Council origin (if available), otherwise the
        # sole candidate plan. Multiple unresolved plans remain explicit in the panel.
        planned = [o for o in item["opinions"] if o["plan"]]
        chosen = next((o for o in planned if o["version"]==item["decision"]["origin"]),None)
        if chosen is None and len(planned)==1:chosen=planned[0]
        if chosen:
            colors={"entry":"#e2e8f0","sl":"#ef5350","tp":"#4ade80","tp1":"#4ade80","tp2":"#a3e635"}
            for level,value in chosen["plan"]:
                ax.axhline(value,color=colors[level],linestyle="--",linewidth=1.15,
                           label=f"PLAN {level.upper()} {price_text(value)}")
        ax.autoscale_view()
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:price_text(value)))
        ax.set_ylabel("Price");vol.set_ylabel("Volume");vol.set_ylim(bottom=0)
        ax.set_xlim(-1,len(visible))
        ax.legend(loc="upper left",ncol=2,fontsize=8.5 if mobile else 7.5,facecolor=bg,labelcolor=fg,framealpha=.85)
        ticks=list(range(0,len(visible),12))
        vol.set_xticks(ticks,[datetime.fromtimestamp(visible[i][0]+PERIOD,timezone.utc).strftime("%m-%d %H:%M") for i in ticks],rotation=20,ha="right")
        ax.tick_params(labelbottom=False)
        last=datetime.fromtimestamp(visible[-1][0]+PERIOD,timezone.utc).strftime("%H:%M UTC")
        ax.set_title("Closed M15 | latest close " + last + (f" | plotted plan {chosen['version']}" if chosen else ""),color=fg,fontsize=10)
        d=item["decision"]
        def write(x,y,value,*,size=10,color=fg,weight="normal"):
            panel.text(x,y,value,transform=panel.transAxes,va="top",ha="left",color=color,fontsize=size,fontweight=weight)
        if mobile:
            side=d["side"]
            write(.015,1,"ENGINE COUNCIL",size=15,weight="bold")
            write(.015,.941,f"{SIDE_MARKS.get(side,'●')} {d['action']} {side}   {d['support']}/5",size=18,
                  color=SIDE_COLORS.get(side,muted),weight="bold")
            write(.55,.93,f"Independent {d['independent']}  |  Oppose {d['opposing']}",size=11,color=muted)
            write(.015,.878,d["reason"],size=10,color="#fbbf24")
            for i,o in enumerate(item["opinions"]):
                y=.83-i*.126
                color=SIDE_COLORS[o["side"]]
                panel.add_patch(FancyBboxPatch((0,y-.111),1,.111,boxstyle="round,pad=0.002,rounding_size=.012",
                    transform=panel.transAxes,facecolor="#1b2638",edgecolor="#304056",linewidth=.85))
                panel.add_patch(Rectangle((0,y-.105),.008,.100,transform=panel.transAxes,color=color,linewidth=0))
                write(.022,y-.014,f"{o['label']}  {o['name']}",size=13,weight="bold")
                write(.43,y-.014,f"{SIDE_MARKS[o['side']]} {o['side']}",size=14,color=color,weight="bold")
                strength="STRONG" if o["strong"] else "WEAK" if o["side"] in DIRECTIONS else "ABSTAIN"
                write(.76,y-.017,("★ " if strength=="STRONG" else "◇ " if strength=="WEAK" else "")+strength,
                      size=11,color="#fbbf24" if strength=="WEAK" else color,weight="bold")
                tags=[]
                if o["origin"]:tags.append("ORIGIN")
                if o["candidate"]:tags.append("SETUP")
                if o["pause_minutes"]:tags.append(f"II VOTE ONLY {o['pause_minutes']}m")
                if o["extra"]!="N/A":tags.append("Extra "+o["extra"])
                write(.022,y-.060," · ".join(tags) or o["version"],size=10,
                      color="#fbbf24" if o["pause_minutes"] or o["origin"] else muted)
                if o["plan"]:
                    write(.43,y-.060,_plan_text(o["plan"]),size=9.4,color=fg)
            write(.015,.185,f"AEGIS {item['risk']}  |  {item['emergency']}",size=12,color="#fbbf24",weight="bold")
            write(.015,.133,"Account guard: "+item["guard"],size=11,color=fg)
            write(.015,.078,"WATCH ONLY · NO ORDER PLACED",size=14,color="#fbbf24",weight="bold")
            fig.suptitle(f"{item['symbol'].split(':')[0]}  •  CANDIDATE / WATCH",fontsize=21,fontweight="bold",color=fg,y=.975)
            fig.text(.12,.936,f"{item['mode']}  |  {item['stamp']}  |  CLOSED M15",color=muted,fontsize=11)
            fig.text(.055,.023,"Direction markers show engine votes only. Plan lines are reference levels, not fills.",color=muted,fontsize=9)
            fig.savefig(path,dpi=160,facecolor=bg)
            return os.path.isfile(path) and os.path.getsize(path)>0
        write(0,1,"COUNCIL DIRECTIONAL SCENARIOS",size=13,weight="bold")
        write(0,.955,f"{d['action']} {d['side']}  |  support {d['support']}/{len(item['opinions'])}",size=11,weight="bold")
        write(0,.915,f"Opposing {d['opposing']} · independent {d['independent']} · origin {d['origin'] or 'none'}",size=8.5,color=muted)
        write(0,.875,d["reason"],size=9,color="#fbbf24")
        for i,o in enumerate(item["opinions"]):
            y=.815-i*.195
            side=o["side"]
            color="#4ade80" if side=="LONG" else "#f87171" if side=="SHORT" else muted
            write(.0,y,f"{o['version']}  |  {side}",size=11,color=color,weight="bold")
            if side in DIRECTIONS:
                dy=.027 if side=="LONG" else -.027
                # Normalized axis coordinates only: these arrows express side,
                # not any price coordinate, duration, probability or target.
                arrow=FancyArrowPatch((.02,y-.069),(.19,y-.069+dy),
                    transform=panel.transAxes,arrowstyle="-|>",mutation_scale=16,
                    color=color,linewidth=1.9,linestyle="--")
                panel.add_patch(arrow)
                write(.23,y-.047,f"{o['strength']} · {o['family']}",size=9,color=muted)
            else:
                write(.0,y-.047,"Abstain · no direction",size=9,color=muted)
            write(.0,y-.094,"Extra confirmation: "+o["extra"],size=8.8,color=muted)
            if o["plan"]:
                write(.0,y-.128,"PLAN ONLY: "+_plan_text(o["plan"]),size=8,color=fg)
        write(0,.205,"AEGIS (SEPARATE GUARD)",size=10,weight="bold")
        write(0,.165,item["risk"]+"  |  "+item["emergency"],size=9,color="#fbbf24")
        write(0,.125,item["emergency_reason"] or "Emergency confirmation not requested",size=8.5,color=muted)
        write(0,.085,"Portfolio guard: "+item["guard"],size=9)
        write(0,.04,"NO ORDER PLACED",size=11,color="#fbbf24",weight="bold")
        fig.suptitle(f"CANDIDATE / WATCH — {item['mode']} | {item['symbol']} | NOT A FILL",fontsize=16,fontweight="bold",color=fg,y=.965)
        fig.text(.07,.04,f"As of {item['stamp']} · dashed arrows represent directional opinions only, not price forecasts, targets or certainty.",color=muted,fontsize=10)
        fig.savefig(path,dpi=140,bbox_inches="tight")
        return os.path.isfile(path) and os.path.getsize(path)>0
    finally:
        if fig is not None:fig.clear()
