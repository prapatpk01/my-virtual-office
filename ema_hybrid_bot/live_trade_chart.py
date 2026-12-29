"""Non-trading presentation of confirmed exchange fills, from cached closed bars."""
from __future__ import annotations
import io
import math
import pandas as pd

def number(value):
    try:
        x=float(value)
        return x if math.isfinite(x) else None
    except (TypeError,ValueError,OverflowError):return None

def fmt(value):
    x=number(value)
    return f"{x:,.4f}".rstrip('0').rstrip('.') if x is not None else "N/A"

def entry_evidence(pos):
    """Reporting only: prefer verified fill VWAP and explicitly label fallback."""
    from decimal import Decimal
    meta=pos.get('entry_fill_metadata') or {}
    try:
        v=Decimal(str(meta.get('fill_vwap')))
        q=Decimal(str(meta.get('fill_qty')))
        initial=Decimal(str(pos.get('initial_qty',pos.get('qty'))))
        if meta.get('entry_source')=='BITGET_FILL_HISTORY' and all(x.is_finite() and x>0 for x in (v,q,initial)) and q==initial:
            return str(v),'BITGET FILL HISTORY',True
    except (ValueError,TypeError,ArithmeticError):
        pass
    pending=meta.get('entry_source')=='ORDER_DETAIL_PENDING_HISTORY'
    return pos.get('entry'),'ORDER DETAIL - HISTORY PENDING' if pending else 'ORDER DETAIL / LEGACY',False

def caption(symbol, pos, event, tf, exit_price=None):
    entry,source,verified=entry_evidence(pos)
    if pos.get('vote_text') and event in ('CANDIDATE VOTE','ENTRY FILL'):
        from vote_alert import caption as vote_caption
        return vote_caption(symbol,pos,event,tf,entry,source,fmt)
    fields=[f"EMA HYBRID | {event} | {symbol} {str(pos.get('side','?')).upper()}",
            f"Engine: {pos.get('engine','N/A')} | Qty: {fmt(pos.get('initial_qty',pos.get('qty')))}",
            f"Entry: {fmt(entry)} ({source}) | SL (planned): {fmt(pos.get('sl'))}",
            f"TP1 (planned): {fmt(pos.get('tp1') if not pos.get('single_tp') else None)} | TP2 (planned): {fmt(pos.get('tp2'))}",
            f"Risk estimated: {fmt(pos.get('planned_risk_usdt'))} → {fmt(pos.get('fill_risk_usdt'))} USDT",
            f"Closed {tf} candles • EMA 10/50/200 • RSI14 • volume"]
    if exit_price is not None:fields.append(f"Exit fill: {fmt(exit_price)} | Net PnL: pending history")
    if event=='ENTRY FILL':fields.append(("Fill history verified" if verified else "Fill history not verified") + " • SL verification pending")
    elif event=='EMERGENCY EXIT':fields.append("Exit confirmed • no new entries")
    return '\n'.join(fields)

def render(frame,symbol,pos,event,tf,exit_price=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle
    if frame is None or not len(frame):raise ValueError("NO_CLOSED_BARS")
    df=frame.copy()
    df.columns=[str(k).lower() for k in df.columns]
    for col in ('open','high','low','close'):df[col]=pd.to_numeric(df[col],errors='coerce')
    df=df.dropna(subset=['open','high','low','close'])
    if len(df)<20:raise ValueError("INSUFFICIENT_BARS")
    for n in (10,50,200):df[f'ema{n}']=df.close.ewm(span=n,adjust=False,min_periods=n).mean()
    diff=df.close.diff(); gain=diff.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    loss=(-diff.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    df['rsi']=100-100/(1+gain/loss.replace(0,float('nan')))
    df.loc[(loss==0)&(gain>0),'rsi']=100
    df.loc[(loss==0)&(gain==0),'rsi']=50
    df=df.tail(72)
    bg='#0a1420'; fg='#d9e6f2'; grid='#27394b'; green='#20bf91'; red='#ee5966'
    fig=Figure(figsize=(12,8),dpi=120,facecolor=bg,layout='constrained'); FigureCanvasAgg(fig)
    ax,vol,rs=fig.subplots(3,1,sharex=True,gridspec_kw={'height_ratios':[5,1,1.4]})
    for a in (ax,vol,rs):
        a.set_facecolor(bg);a.tick_params(colors=fg,labelsize=8);a.grid(alpha=.25,color=grid)
        for spine in a.spines.values():spine.set_color(grid)
    colors=[]
    step=max((df.high.max()-df.low.min())*.001,1e-8)
    for i,(_,r) in enumerate(df.iterrows()):
        color=green if r.close>=r.open else red; colors.append(color)
        ax.vlines(i,r.low,r.high,color=color,lw=1)
        ax.add_patch(Rectangle((i-.31,min(r.open,r.close)),.62,max(abs(r.close-r.open),step),color=color,linewidth=0))
    for n,c in ((10,'#f1c75b'),(50,'#64b5ff'),(200,'#c68afa')):
        if df[f'ema{n}'].notna().any():ax.plot(range(len(df)),df[f'ema{n}'],color=c,lw=1.2,label=f'EMA {n}')
    entry,source,verified=entry_evidence(pos)
    for key,label,c in [('entry','FILL HISTORY' if verified else 'ORDER DETAIL','#5fe8ff'),('sl','SL planned',red),('tp1','TP1 planned',green),('tp2','TP2 planned','#8de1a4')]:
        if key=='tp1' and pos.get('single_tp'):continue
        v=number(entry if key=='entry' else pos.get(key))
        if v is not None and v>0:ax.axhline(v,color=c,ls='--',lw=1.15,label=f'{label} {fmt(v)}')
    ex=number(exit_price)
    if ex is not None and ex>0:ax.axhline(ex,color='#ffaf51',lw=1.5,ls=':',label=f'EXIT FILL {fmt(ex)}')
    ax.legend(loc='upper left',ncol=2,fontsize=7,facecolor=bg,labelcolor=fg,edgecolor=grid)
    ax.set_ylabel('USDT',color=fg)
    volume=pd.to_numeric(df['volume'],errors='coerce') if 'volume' in df else None
    if volume is not None and volume.notna().any():vol.bar(range(len(df)),volume,color=colors,width=.65)
    else:vol.text(.5,.5,'Volume N/A',ha='center',color=fg,transform=vol.transAxes)
    vol.set_ylabel('Volume',color=fg)
    rs.plot(range(len(df)),df.rsi,color='#bda5ff',lw=1.2);rs.axhline(70,color=red,ls='--',alpha=.65);rs.axhline(30,color=green,ls='--',alpha=.65);rs.set_ylim(0,100);rs.set_ylabel('RSI (14)',color=fg)
    ticks=list(range(0,len(df),max(1,len(df)//6)));rs.set_xticks(ticks,[str(df.index[i])[:16] for i in ticks],rotation=20,ha='right')
    ax.set_xlim(-1,len(df));fig.suptitle(f'{symbol} | {event} | {str(pos.get("side","?")).upper()} | {tf} CLOSED',color=fg,fontsize=16,fontweight='bold')
    ax.set_title(f'Entry {fmt(entry)} [{source}] | Qty {fmt(pos.get("initial_qty",pos.get("qty")))} | Risk {fmt(pos.get("fill_risk_usdt"))} USDT | {pos.get("engine","N/A")}',color=fg,fontsize=10)
    if event=='CANDIDATE VOTE':
        ax.set_title(f"REFERENCE CLOSE {fmt(pos.get('reference'))} | {pos['vote_time']} | NO FILL",color=fg,fontsize=10)
    out=io.BytesIO();fig.savefig(out,format='png',facecolor=bg);fig.clear();return out.getvalue()
