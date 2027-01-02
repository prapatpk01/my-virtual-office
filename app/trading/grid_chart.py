"""Render an immutable signal snapshot without a display or network access."""
from datetime import datetime, timezone
from threading import Lock

_render_lock = Lock()


def render(path, rows, v, s, mode, key, step):
    with _render_lock:
        _draw(path, rows, v, s, mode, key, step)


def _draw(path, rows, v, s, mode, key, step):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle
    from .smart_grid import ema, rsi4
    bg, panel, ink, muted = "#081321","#101f32","#f1f6ff","#9eafc9"
    up,down,blue = "#36e5b1","#ff7486","#62caff"
    fig=Figure(figsize=(10,10),dpi=120,facecolor=bg)
    FigureCanvasAgg(fig)
    def label(x,y,t,size,color=ink):
        fig.text(x,y,t,fontsize=size,color=color,weight="bold")
    side=v["side"].upper()
    label(.05,.947,"SENTINEL   /   E2 EMA GRID" if v.get("entry_model") else "SENTINEL   /   SMART GRID",16,blue)
    label(.73,.947,"BITGET   "+mode,14,muted)
    period_ms=s.get("bar_ms",300000)
    entry_tf,context_tf=("M15","M30") if period_ms==900000 else ("M5","M15")
    label(.05,.875,"BTCUSDT   "+entry_tf,29)
    label(.55,.875,side+"   /   GRID "+key[-1],23,up if side=="LONG" else down)
    label(.05,.827,"     ".join(tf+"  "+s[k] for tf,k in (("H1","hour"),(context_tf,"quarter"),(entry_tf,"micro"))),14)
    label(.65,.827,s["trigger"].replace("_"," "),10 if len(s["trigger"])>18 else 13,muted)
    ax=fig.add_axes([.05,.315,.72,.443],facecolor=panel)
    rs=fig.add_axes([.05,.108,.72,.135],facecolor=panel)
    n=48
    data=rows[-n:]
    c=[r[4] for r in rows]
    start=len(c)-n
    for a in (ax,rs):
        a.set_xlim(-1,n+2)
        a.set_yticks([])
        a.tick_params(colors=muted,length=0,labelsize=12,pad=8)
        for spine in a.spines.values():
            spine.set_visible(False)
    for i,(_,o,h,l,z,*_) in enumerate(data):
        color=up if z>=o else down
        ax.vlines(i,l,h,color=color,lw=1.3)
        ax.add_patch(Rectangle((i-.32,min(o,z)),.64,abs(z-o),color=color))
    for i,(period,color) in enumerate(((9,"#ffd066"),(21,blue),(55,"#bb99ff"))):
        ax.plot([ema(c[:j+1],period) for j in range(start,len(c))],color=color,lw=1.7)
        label(.05+i*.158,.777,"EMA "+str(period),12,color)
    label(.55,.777,f"ATR14  {s['atr']:.1f}    STEP  {step:.1f}",12,muted)
    levels=[("TP",v["tp"],up),("ENTRY",v["entry"],blue),("SL",v["sl"],down)]
    lo=min([r[3] for r in data]+[p for _,p,_ in levels]+v.get("grid_levels",[]))
    hi=max([r[2] for r in data]+[p for _,p,_ in levels]+v.get("grid_levels",[]))
    pad=(hi-lo)*.12
    ax.set_ylim(lo-pad,hi+pad)
    cap=v.get("max_legs",5)
    for price in v.get("grid_levels") or [v["level"]+i*step for i in range(-cap,cap+1)]:
        if lo<=price<=hi:
            ax.axhline(price,color="#48627e",ls=":",lw=1,zorder=0)
    for i,(title,p,color) in enumerate(sorted(levels,key=lambda r:r[1])):
        ax.axhline(p,color=color,lw=1.5,ls="--")
        y=(p-lo+pad)/(hi-lo+2*pad)
        ax.annotate(f"{title}\n{p:,.1f}",xy=(1,y),xytext=(1.055,.15+i*.35),
                    xycoords="axes fraction",textcoords="axes fraction",va="center",
                    fontsize=15,weight="bold",color=color,arrowprops=dict(arrowstyle="-",color=color))
    ax.set_xticks([])
    if "wt" in s:
        from .basket_grid_wt import wave
        first,second=zip(*list(wave(rows))[start:])
        rs.plot(first,color=blue,lw=2)
        rs.plot(second,color="#ffbf66",lw=2)
        for y in (-53,53):
            rs.axhline(y,color=muted,ls="--",lw=1)
        label(.05,.258,f"WT1 {first[-1]:.1f}",13,blue)
        label(.26,.258,f"WT2 {second[-1]:.1f}",13,"#ffbf66")
        if s.get("vwap") is not None:
            label(.48,.258,f"VWAP {s['vwap']:,.1f}",13,ink)
            ax.axhline(s["vwap"],color=muted,ls=":",lw=1.5)
    elif "macd" in s:
        from .basket_grid_v35 import macd
        line,signal,hist=zip(*list(macd(c))[start:])
        rs.bar(range(n),hist,color=[up if x>=0 else down for x in hist])
        rs.plot(line,color=blue,lw=2)
        rs.plot(signal,color="#ffbf66",lw=2)
        label(.05,.258,f"MACD 12/26/9   {line[-1]:.2f}",13,blue)
        label(.44,.258,f"Signal  {signal[-1]:.2f}",13,"#ffbf66")
        if s.get("vwap") is not None:
            ax.axhline(s["vwap"],color=muted,ls=":",lw=1.5)
            label(.66,.258,f"VWAP {s['vwap']:,.1f}",11,muted)
    else:
        changes=[b-a for a,b in zip(c,c[1:])]
        values=[rsi4(changes[:j]) for j in range(start,len(c))]
        rs.plot(values,color="#c7aeff",lw=2)
        rs.set_ylim(0,100)
        for threshold,color in ((30,up),(70,down)):
            rs.axhline(threshold,color=color,ls="--",lw=1)
            rs.text(n+3,threshold,str(threshold),color=color,va="center",fontsize=12)
        label(.05,.258,f"RSI 4    {values[-1]:.1f}",14,"#c7aeff")
    ticks=[1,12,24,36,47]
    rs.set_xticks(ticks,[datetime.fromtimestamp(data[i][0]/1000,timezone.utc).strftime("%H:%M") for i in ticks])
    stamp=datetime.fromtimestamp((data[-1][0]+period_ms)/1000,timezone.utc)
    label(.05,.025,f"{entry_tf} CLOSE   {stamp:%d %b %Y   %H:%M} UTC",12,muted)
    label(.63,.025,f"SIZE   {v['qty']} BTC",12)
    fig.savefig(path,format="png")
    fig.clear()
