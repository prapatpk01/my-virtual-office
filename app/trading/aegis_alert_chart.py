"""Presentation-only position alerts. No order, network or strategy decisions."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import os
import logging
from . import aegis

logger = logging.getLogger("adaptive_v9_3h_sk")


def alert_transition(previous, position_id, mode):
    """Deduplicate by position and mode; never send on a flat symbol."""
    if not position_id:
        return False, None
    prior_mode = previous[1] if previous and previous[0] == position_id else "NORMAL"
    return prior_mode != mode, (position_id, mode)


def price_text(value):
    try:
        n = float(value)
        if not math.isfinite(n) or n <= 0:
            return "N/A"
        decimals = 2 if n >= 1000 else 4 if n >= 1 else max(4, 3-math.floor(math.log10(n)))
        return f"{n:,.{decimals}f}".rstrip("0").rstrip(".")
    except (ValueError, TypeError, OverflowError):
        return "N/A"


def position_levels(position, mark):
    """Snapshot the actual open position, including its current moved stop."""
    if position is None or getattr(position, "size", 0) <= 0:
        return None
    levels = {
        "direction": position.direction,
        "entry": position.actual_entry_price or position.entry,
        "mark": mark,
        "sl": position.sl,
        "opened_at": position.opened_at,
        "size": position.size,
        "origin": position.council_origin or position.style,
    }
    if position.style == "SIMPLE_PULLBACK_V93" or getattr(position,"single_tp",False):
        levels["tp"] = position.tp
    else:
        levels.update(tp1=position.tp1, tp2=position.tp2, tp1_hit=position.tp1_hit)
    return levels


def levels_text(levels):
    target = f"TP {price_text(levels['tp'])}" if "tp" in levels else (
        f"TP1 {price_text(levels['tp1'])}{' (HIT)' if levels.get('tp1_hit') else ''} | TP2 {price_text(levels['tp2'])}"
    )
    return f"Entry {price_text(levels['entry'])} | Now {price_text(levels['mark'])}\nSL {price_text(levels['sl'])} | {target}"


def metrics_text(shock):
    if not shock or not shock.fresh:
        return "M5 metrics: unavailable"
    return (f"M5 score {shock.score}/100 | TR {shock.range_ratio:.2f}x | RVOL {shock.volume_ratio:.2f}x\n"
            f"Displacement {shock.displacement_ratio:.2f}x | Structure break {'YES' if shock.structure_break else 'NO'}")


def make_message(symbol, position, mark, candles, shock, label, text, *, paper=True):
    """Immutable market/position snapshots; safe to render in the notifier worker."""
    levels = position_levels(position, mark)
    if levels is None:
        return None
    caption = text + "\n" + levels_text(levels) + "\n" + metrics_text(shock)
    return dict(kind="aegis_chart", symbol=symbol, levels=levels, candles=tuple(candles[-145:]),
                shock=shock, label=label, paper=paper, caption=caption)


def render_chart(candles, symbol, levels, shock, label, path, *, paper=True):
    """Closed M5 candles, visual EMA9/21, live position levels and causal V2 scores."""
    if len(candles) < 25:
        return False
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import FuncFormatter
    from matplotlib.patches import Rectangle
    import pandas as pd
    rows = [aegis.candle(c) for c in candles]
    if any(not all(math.isfinite(value) for value in row) or
           not 0 < row[3] <= min(row[1],row[4]) <= max(row[1],row[4]) <= row[2] or row[5]<0 for row in rows):
        return False
    if any(b[0]<=a[0] for a,b in zip(rows,rows[1:])):
        return False
    visible = rows[-100:]
    offset = len(rows)-len(visible)
    fig = None
    try:
        fig=Figure(figsize=(11,8),facecolor="#101826")
        FigureCanvasAgg(fig)
        ax,vol,scoreax=fig.subplots(3,1,sharex=True,gridspec_kw={"height_ratios":[5,1.3,1.6]})
        for panel in (ax,vol,scoreax):
            panel.set_facecolor("#101826")
            panel.tick_params(colors="#cbd5e1",labelsize=9)
            panel.yaxis.label.set_color("#cbd5e1")
            panel.grid(alpha=.20,color="#64748b",linestyle=":")
            for spine in panel.spines.values():spine.set_color("#475569")
        for i,(_,o,h,l,c,v) in enumerate(visible):
            color="#22c55e" if c>=o else "#ef4444"
            ax.vlines(i,l,h,color=color,linewidth=.9)
            ax.add_patch(Rectangle((i-.32,min(o,c)),.64,max(abs(c-o),c*1e-7),color=color,linewidth=.6))
            vol.bar(i,v,width=.68,color=color)
        closes=pd.Series([r[4] for r in rows])
        for n,color in ((9,"#fbbf24"),(21,"#60a5fa")):
            vals=closes.ewm(span=n,adjust=False,min_periods=n).mean().iloc[offset:]
            ax.plot(range(len(visible)),vals,color=color,lw=1.25,label=f"M5 EMA{n} (visual)")
        colors={"entry":"#e2e8f0","mark":"#38bdf8","sl":"#f87171","tp":"#4ade80","tp1":"#4ade80","tp2":"#a3e635"}
        for name,color in colors.items():
            value=levels.get(name)
            if value is not None and math.isfinite(float(value)) and float(value)>0:
                title=("TP1 (hit)" if name=="tp1" and levels.get("tp1_hit") else "Now (quote)" if name=="mark" else name.upper())
                ax.axhline(float(value),ls="--",color=color,lw=1.1,label=f"{title}: {price_text(value)}")
        # Show the review candle, not a fabricated entry or initial shock marker.
        if shock and shock.fresh and shock.start==visible[-1][0]:
            ax.scatter(len(visible)-1,visible[-1][4],marker="D",s=36,color="#f8fafc",edgecolor="#101826",zorder=6,label="Reviewed M5 close")
        # Only use candles available at each historical point; score threshold alone is not a critical decision.
        scores=[]
        for j in range(offset,len(rows)):
            ss=aegis.inspect_m5(rows[max(0,j-24):j+1],rows[j][0]+aegis.BAR)
            scores.append(ss.score if ss.fresh else float("nan"))
        scoreax.plot(range(len(visible)),scores,color="#c084fc",lw=1.5,label="AEGIS V2 score")
        scoreax.axhline(60,color="#fbbf24",ls=":",lw=1)
        scoreax.axhline(80,color="#ef4444",ls=":",lw=1)
        scoreax.set_ylim(0,105); scoreax.set_yticks([0,60,80,100])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,_:price_text(value)))
        ax.set_ylabel("Price");vol.set_ylabel("Volume");scoreax.set_ylabel("AEGIS /100")
        vol.set_ylim(bottom=0)
        ax.legend(loc="upper left",ncol=2,fontsize=8,facecolor="#101826",labelcolor="#e2e8f0",framealpha=.85)
        scoreax.legend(loc="upper left",fontsize=8,facecolor="#101826",labelcolor="#e2e8f0")
        ticks=list(range(0,len(visible),12))
        scoreax.set_xticks(ticks,[datetime.fromtimestamp(visible[i][0],timezone.utc).strftime("%m-%d %H:%M") for i in ticks],rotation=20,ha="right")
        ax.set_xlim(-1,len(visible))
        fig.suptitle(f"AEGIS | {symbol.split('/')[0]} {levels['direction']} | {label} | {'PAPER' if paper else 'LIVE'}",
                     color="#f8fafc",fontweight="bold",fontsize=15)
        ax.set_title("Closed M5 | "+metrics_text(shock).replace("\n"," | "),color="#cbd5e1",fontsize=9,pad=8)
        fig.tight_layout(rect=(0,0,1,.95))
        fig.savefig(path,dpi=140,bbox_inches="tight")
        return os.path.isfile(path) and os.path.getsize(path)>0
    finally:
        if fig is not None:fig.clear()
