"""PAPER WATCH notifications, distinct from orders and trade signals."""
from __future__ import annotations
import logging
import math
import os
import tempfile
from .sentinel_log_format import MODULE_SHORT, symbol_short, label, format_price
from . import sentinel_v51_config as v51cfg

logger=logging.getLogger('trading_bot')


def watch_payload(q,reason):
    if q.get('regime') in ('SHOCK','WARMUP','WAIT_DATA') or reason not in ('WAIT_SETUP','WATCH_SETUP','RISK_BLOCK','WAIT_LIMIT_TOUCH','HARD_VETO_WAIT_NEXT_BAR','LIMIT_RETAINED'):
        return None
    if reason=='HARD_VETO_WAIT_NEXT_BAR':
        rows=[]
        for side,p in sorted((q.get('veto_candidates') or {}).items()):
            rows.append(dict(module=p['module'],side=side,missing=['VETO_NEXT_CLOSED_BAR'],score=p['score'],net_rr=p['net_rr']))
        return dict(status='CANDIDATE VETO WAIT',rows=rows,plan=None) if rows else None
    if reason in ('WAIT_LIMIT_TOUCH','LIMIT_RETAINED') and q.get('selected_plan'):
        p=q['selected_plan']
        return dict(status='CANDIDATE WATCH',rows=[dict(module=p['module'],side=p['side'],missing=['LIMIT_TOUCH'],score=p['score'],net_rr=p['net_rr'])],plan=p)
    rows=[]
    for module,w in sorted((q.get('watches') or {}).items()):
        if (q.get('modules') or {}).get(module)=='WATCH' and w.get('alertable'): rows.append(dict(w,module=module))
    return dict(status='MODULE WATCH',rows=rows,plan=None) if rows else None


def v51_watch_payload(q,reason):
    if reason not in ("QUALITY_WAIT_RVOL_OR_ADX","WAIT_LIMIT_TOUCH","ENTRY_GAP"):return None
    entry,sl,tp1=q.get('entry'),q.get('sl'),q.get('tp1')
    rr=q.get('net_rr_reference',q.get('net_rr',0))
    if not all(x is not None for x in (entry,sl,tp1)) or rr<v51cfg.MIN_NET_RR or q.get('side') not in ('long','short'):return None
    return dict(status="SETUP WATCH",rows=[dict(module=v51cfg.MODULE,side=q['side'],missing=[reason],net_rr=rr,
         values=dict(q))],
         plan=dict(entry=entry,sl=sl,tp1=tp1,tp=None,net_rr=rr),version=v51cfg.VERSION)

def v52_watch_payload(q,reason):
    d=q.get("donchian") or {};f=q.get("fib") or {}
    if reason=="HARD_VETO_WAIT_NEXT_BAR":
        rows=[dict(module=m,side=side,missing=["OPPOSING_CANDIDATE"],values=vals)
              for m,side,vals in ((v51cfg.MODULE,q.get("donchian_candidate"),d),(v51cfg.FIB_MODULE,q.get("fib_candidate"),f)) if side in ("long","short")]
        return dict(status="CANDIDATE VETO WAIT",rows=rows,plan=None,version=v51cfg.ACTIVE_VERSION) if len(rows)==2 else None
    if reason not in ("WAIT_SETUP","NET_RR","COST_R","ENTRY_GAP","SL_DISTANCE"):return None
    p=v51_watch_payload(d,d.get("reason"))
    if p:
        p["version"]=v51cfg.ACTIVE_VERSION
        return p
    if f.get("retest") and f.get("reason") in ("WAIT_EMA10_RECLAIM","WAIT_ALIGNMENT") and f.get("regime") in ("LONG","SHORT"):
        return dict(status="MODULE WATCH",rows=[dict(module=v51cfg.FIB_MODULE,side=f["regime"].lower(),missing=[f["reason"]],values=f)],plan=None,version=v51cfg.ACTIVE_VERSION)
    return None

def v53_watch_payload(q,reason):
    if reason=="HARD_VETO_WAIT_NEXT_BAR":
        rows=[dict(module=m,side=q.get(k+"_candidate"),missing=["OPPOSING_CANDIDATE"],values=q.get(k) or {})
              for m,k in ((v51cfg.MODULE,"donchian"),(v51cfg.FIB_MODULE,"fib"),(v51cfg.HUNTER_MODULE,"hunter"),(v51cfg.HYBRID_MODULE,"hybrid"))
              if q.get(k+"_candidate") in ("long","short")]
        return dict(status="CANDIDATE VETO WAIT",rows=rows,plan=None,version=v51cfg.TRI_VERSION) if len({r["side"] for r in rows})>1 else None
    p=v52_watch_payload(q,reason)
    if p:p["version"]=v51cfg.TRI_VERSION
    return p

def v52_caption(symbol,price,q,payload):
    version="V5.3" if payload.get("version")==v51cfg.TRI_VERSION else "V5.2"
    lines=[f"👀 SENTINEL {version} — PAPER {payload['status']}",f"{symbol_short(symbol)} | Price {_fmt(price)}"]
    for r in payload["rows"]:
        v=r.get("values") or {}
        module=MODULE_SHORT.get(r["module"],r["module"]).replace("_"," ")
        lines.append(f"{module} {r['side'].upper()} | Wait: "+", ".join(r["missing"]).replace("_"," "))
        if r["module"]==v51cfg.FIB_MODULE:
            lines.extend([f"1H bias: {v.get('regime','N/A')} | M15 EMA10/50/200: {_fmt(v.get('ema10'))} / {_fmt(v.get('ema50'))} / {_fmt(v.get('ema200'))}",
                f"Fib 61.8–78.6%: {_fmt(v.get('fib_low'))}–{_fmt(v.get('fib_high'))}",
                f"Retest: {'PASS' if v.get('retest') else 'WAIT'} | EMA10 reclaim: {'PASS' if v.get('reclaim') else 'WAIT'}"])
        elif r["module"]==v51cfg.HUNTER_MODULE:
            lines.extend([f"M5 SMC {v.get('zone','N/A')} | H1/M15 {v.get('h1','N/A')}/{v.get('m15','N/A')}",
                          f"Sweep {_fmt(v.get('sweep'))} | Fib 38.2–78.6% {_fmt(v.get('fib_low'))}–{_fmt(v.get('fib_high'))}"])
        elif r["module"]==v51cfg.HYBRID_MODULE:
            lines.extend([f"H1 regime {v.get('regime','N/A')} | ADX {_fmt(v.get('adx'))}",f"Zone {_fmt(v.get('zone_low'))}–{_fmt(v.get('zone_high'))} | TP 1.50R"])
        elif r["module"]==v51cfg.MODULE:
            lines.extend([f"4H bias: {v.get('context','N/A')} | H1 Donchian 24H: {_fmt(v.get('channel_low'))}–{_fmt(v.get('channel_high'))}",
                          f"ADX H1 {_fmt(v.get('adx'),'.1f')} | RVOL H1 {_fmt(v.get('rvol'),'.2f')}"])
    if payload.get("plan"):
        p=payload["plan"];lines.extend([f"Indicative entry {_fmt(p['entry'])} | SL {_fmt(p['sl'])} | TP1 {_fmt(p['tp1'])}",
            "TP1 1.5R / 50% | Remaining: Chandelier 22/3"])
    lines.append("No order placed. Waiting for confirmation.")
    return "\n".join(lines)[:1000]

def _fmt(value,precision=None):
    if precision is None or precision.endswith("g"):
        return format_price(value)
    try:
        n=float(value)
        return format(n,precision) if math.isfinite(n) else "N/A"
    except (TypeError,ValueError):return "N/A"

def v51_caption(symbol,price,q,payload):
    r=payload['rows'][0];p=payload['plan']
    return "\n".join([f'👀 SENTINEL V5.1 — PAPER {payload["status"]}',f'{symbol_short(symbol)} {r["side"].upper()} | Price {_fmt(price)}',
        f'4H Context {q.get("regime","N/A")} | Donchian 24H breakout',
        f'ADX1H {_fmt(q.get("adx"),".1f")} OR RVOL1H {_fmt(q.get("rvol"),".2f")}',
        'Wait: '+', '.join(r['missing']).replace('_',' '),
        f'Indicative entry {_fmt(p["entry"])} SL {_fmt(p["sl"])} TP1 {_fmt(p["tp1"])} (1.50R/50%)',
        'Remaining 50%: Chandelier 22/3 runner; no fixed TP2.',
        f'Reference Net RR {_fmt(p["net_rr"],".2f")} | No order placed.'])[:1000]

def caption(symbol,price,q,payload):
    status=payload['status']; rows=payload['rows']; plan=payload.get('plan')
    lines=[f'👀 SENTINEL V3.2 — PAPER {status}',f'{symbol_short(symbol)} | Price {price:.6g} | 15M + 1H {q.get("regime","N/A")}']
    for r in rows:
        label=MODULE_SHORT.get(r['module'],r['module']).replace('_',' ')
        lines.append(f'{label} {r["side"].upper()} {str(r.get("setup","")).replace(chr(95)," ")} | Wait: '+', '.join(r['missing']).replace('_',' '))
        if r.get('score') is not None: lines.append(f'Quality {100*r["score"]:.0f}% | Net RR {r["net_rr"]:.2f}')
        if r.get('level') is not None: lines.append(f'Zone {r["level"]:.6g} | Structure {r["stop"]:.6g}')
    if plan: lines.append(f'Indicative limit {plan["entry"]:.6g} | SL {plan["sl"]:.6g}\nTP1 {plan["tp1"]:.6g} | TP2 {plan["tp"]:.6g}')
    lines.append(f'Veto: {str(q.get("veto","WAIT SETUP")).replace("_"," ")}')
    lines.append('No order placed. Waiting for confirmation / execution.')
    return '\n'.join(lines)[:1000]


def technical_series(full, module, timeframe):
    """Compute actual module indicators on full closed history before cropping."""
    if module==v51cfg.FIB_MODULE and timeframe=="15M":
        return {f"EMA{n}": full["Close"].ewm(span=n,adjust=False,min_periods=n).mean()
                for n in (10,50,200)}
    if module==v51cfg.MODULE and timeframe=="1H":
        return {"Donchian 24H high":full["High"].shift(1).rolling(24).max(),
                "Donchian 24H low":full["Low"].shift(1).rolling(24).min()}
    return {}


def render_watch(candles,symbol,q,payload):
    """Actual closed OHLCV, causal technical levels, no invented entry."""
    from .chart_renderer import _to_dataframe, charts_available
    if not charts_available() or len(candles)<20: return None
    import mplfinance as mpf
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    full=_to_dataframe(candles);df=full.tail(80)
    timeframe = "5M" if any(r["module"]==v51cfg.HUNTER_MODULE for r in payload["rows"]) else "1H" if payload.get("version")==v51cfg.VERSION or (payload.get("version") in v51cfg.DUAL_TRI_VERSIONS and all(r["module"]==v51cfg.MODULE for r in payload["rows"])) else "15M"
    level_rows=[];zones=[];plots=[];handles=[]
    def line(key,val,color):
        try: val=float(val)
        except (TypeError,ValueError): return
        if math.isfinite(val) and val>0: level_rows.append((key,val,color))
    plan=payload.get('plan')
    if plan:
        for k,c in (('entry','#fbbf24'),('sl','#ef4444'),('tp1','#22c55e'),('tp','#16a34a')):
            line(k.upper(),plan.get(k),c)
    for r in payload['rows']:
        v=r.get('values') or (q.get('details') or {}).get(r['module'],{}).get('values',{})
        module=r['module']
        series=technical_series(full,module,timeframe)
        palette={"EMA10":"#fbbf24","EMA50":"#60a5fa","EMA200":"#f472b6","Donchian 24H high":"#38bdf8","Donchian 24H low":"#a78bfa"}
        for name,values in series.items():
            visible=values.tail(len(df))
            if visible.notna().any():
                color=palette[name]
                plots.append(mpf.make_addplot(visible,color=color,width=1.3,secondary_y=False))
                handles.append(Line2D([0],[0],color=color,lw=1.8,label=name))
        if module==v51cfg.FIB_MODULE:
            lo,hi=v.get('fib_low'),v.get('fib_high')
            if lo is not None and hi is not None and math.isfinite(float(lo)) and math.isfinite(float(hi)) and 0<float(lo)<float(hi):
                zones.append((float(lo),float(hi),f'Current Fib 0.618–0.786 ({format_price(lo)}–{format_price(hi)})'))
                line('Fib low',lo,'#c084fc');line('Fib high',hi,'#c084fc')
        elif module==v51cfg.HUNTER_MODULE:
            lo,hi=v.get("fib_low"),v.get("fib_high")
            if lo is not None and hi is not None and 0<float(lo)<float(hi):
                zones.append((float(lo),float(hi),"Hunter Fib 0.382–0.786"))
                line("Fib low",lo,"#c084fc");line("Fib high",hi,"#c084fc")
            line("Sweep",v.get("sweep"),"#fbbf24")
            line("HTF zone low",v.get("zone_low"),"#38bdf8");line("HTF zone high",v.get("zone_high"),"#38bdf8")
        elif module==v51cfg.HYBRID_MODULE:
            lo,hi=v.get("zone_low"),v.get("zone_high")
            if lo is not None and hi is not None and 0<float(lo)<float(hi):
                zones.append((float(lo),float(hi),"Hybrid regime area of interest"))
                line("AOI low",lo,"#c084fc");line("AOI high",hi,"#c084fc")
        elif module==v51cfg.MODULE:
            # On a mixed M15/M5 chart, these are H1 context levels, not M15 bands.
            if timeframe!="1H":
                line('H1 Donchian high',v.get('channel_high'),'#38bdf8')
                line('H1 Donchian low',v.get('channel_low'),'#a78bfa')
            line('H1 breakout level',v.get('level'),'#fbbf24')
        elif module=='BB_TRENDLINE':
            for k in ('BBmid','BBupper','BBlower','TL'): line(k,v.get(k),'#60a5fa')
        elif module=='OB_STRUCTURE_VWAP':
            for k in ('OBnear','OBfar','VWAP'): line(k,v.get(k),'#c084fc')
        else:
            for k in ('TL','POC','VAH','VAL'): line(k,v.get(k),'#38bdf8')
    fd,path=tempfile.mkstemp(prefix='sentinel_watch_',suffix='.png');os.close(fd)
    fig=None
    try:
        market=mpf.make_marketcolors(up='#22c55e',down='#ef4444',edge='inherit',wick='inherit',volume='inherit')
        market['vcedge']=dict(market['volume'])
        style=mpf.make_mpf_style(base_mpf_style='nightclouds',marketcolors=market,
            facecolor='#101826',figcolor='#101826',gridcolor='#344154',gridstyle=':',
            rc={'font.family':'DejaVu Sans','figure.titleweight':'bold','axes.labelcolor':'#cbd5e1','xtick.color':'#cbd5e1','ytick.color':'#cbd5e1'})
        names=' / '.join(MODULE_SHORT.get(r['module'],r['module'])+' '+r['side'].upper() for r in payload['rows'])
        title=f"{symbol_short(symbol)} | {timeframe} CLOSED | {payload['status']} | {names}"
        kwargs=dict(type='candle',volume=True,style=style,figsize=(11,6.5),returnfig=True,
                    datetime_format='%m-%d %H:%M',xrotation=20,panel_ratios=(4,1),tight_layout=True)
        if plots:kwargs['addplot']=plots
        if level_rows:kwargs['hlines']=dict(hlines=[v for _,v,_ in level_rows],colors=[c for _,_,c in level_rows],linestyle='--',linewidths=.9)
        fig,axes=mpf.plot(df,**kwargs)
        ax=axes[0]
        ax.set_title(title,fontsize=12,fontweight='bold',color='#f1f5f9',pad=14)
        for lo,hi,name in zones:
            # Highlight the currently confirmed zone, not historical knowledge.
            ax.axhspan(lo,hi,xmin=.80,xmax=1,alpha=.20,color='#c084fc',zorder=0)
            handles.append(Patch(facecolor='#c084fc',alpha=.35,label=name))
        for name,val,color in level_rows:
            if not name.startswith('Fib '):
                handles.append(Line2D([0],[0],color=color,ls='--',label=f'{name} {format_price(val)}'))
        if handles:
            ax.legend(handles=handles,loc='upper left',ncol=2,fontsize=9,facecolor='#101826',labelcolor='#e2e8f0',framealpha=.85)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos:format_price(value)))
        # Label the last completed candle as the observation, never a fake fill.
        ax.scatter([len(df)-1],[df['Close'].iloc[-1]],s=35,marker='D',color='#e2e8f0',edgecolors='#101826',zorder=6)
        ax.set_ylabel('Price');axes[2].set_ylabel('Volume'); axes[2].set_ylim(bottom=0)
        fig.savefig(path,dpi=140,bbox_inches='tight');return path
    except Exception:
        try: os.remove(path)
        except OSError: pass
        raise
    finally:
        if fig is not None:plt.close(fig)


def notify_watch(bot,strategy,signal,price):
    if not getattr(bot.connector,'paper',False) or not bot.telegram or not getattr(bot.telegram,'_enabled',False): return
    version=getattr(strategy,'VERSION','')
    if version not in ('STRUCTURE3.2',*v51cfg.MOMENTUM_VERSIONS) or getattr(strategy,'_open_position',None): return
    q=(signal.metadata or {}).get('quant') or {}; reason=(signal.metadata or {}).get('hold_reason')
    p=v53_watch_payload(q,reason) if version==v51cfg.TRI_VERSION else v52_watch_payload(q,reason) if version==v51cfg.ACTIVE_VERSION else v51_watch_payload(q,reason) if version==v51cfg.VERSION else watch_payload(q,reason)
    if not p: return
    bar=getattr(strategy,'quant_bar',None)
    if bar is None: return
    sig=(p['status'],tuple((r['module'],r['side'],tuple(r['missing'])) for r in p['rows']))
    last=getattr(strategy,'_sentinel_last_watch',None)
    # One consolidated alert per symbol/bar, unchanged conditions no more than
    # once every 3 bars. A confirmed entry does not wait for a WATCH alert.
    if last and (bar==last[0] or (p['status'] in ('MODULE WATCH','SETUP WATCH') and bar-last[0]<3*900000) or (last[1]==sig and bar-last[0]<3*900000)): return
    strategy._sentinel_last_watch=(bar,sig)
    text=v52_caption(strategy.symbol,price,q,p) if version in v51cfg.DUAL_TRI_VERSIONS else v51_caption(strategy.symbol,price,q,p) if version==v51cfg.VERSION else caption(strategy.symbol,price,q,p)
    try: chart=render_watch(getattr(strategy,'_latest_5m' if any(r['module']==v51cfg.HUNTER_MODULE for r in p['rows']) else '_latest_1h' if version==v51cfg.VERSION or (version in v51cfg.DUAL_TRI_VERSIONS and all(r['module']==v51cfg.MODULE for r in p['rows'])) else '_latest_15m',[]),strategy.symbol,q,p)
    except Exception as exc:
        logger.warning('[%s | WATCH] chart fallback %s: %s',label(version),strategy.symbol,exc);chart=None
    if chart: bot.telegram.notify_photo(chart,text)
    else: bot.telegram.notify(text)
    logger.info('[%s | WATCH] %s | %s | %s',label(version),symbol_short(strategy.symbol),p['status'],', '.join(MODULE_SHORT.get(r['module'],r['module'])+' '+r['side'].upper() for r in p['rows']))
