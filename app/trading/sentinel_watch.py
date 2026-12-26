"""PAPER WATCH notifications, distinct from orders and trade signals."""
from __future__ import annotations
import logging
import math
import os
import tempfile
from .sentinel_log_format import MODULE_SHORT, symbol_short, label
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
         values={k:q.get(k) for k in ('channel_high','channel_low','level')})],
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

def v52_caption(symbol,price,q,payload):
    lines=[f"👀 SENTINEL V5.2 — PAPER {payload['status']}",f"{symbol_short(symbol)} | Price {_fmt(price)}"]
    for r in payload["rows"]:
        v=r.get("values") or {}
        lines.append(f"{r['module']} {r['side'].upper()} | Wait: "+", ".join(r["missing"]))
        if r["module"]==v51cfg.FIB_MODULE:lines.append(f"1H={v.get('regime')} | EMA10/50/200 {_fmt(v.get('ema10'))}/{_fmt(v.get('ema50'))}/{_fmt(v.get('ema200'))} | FIB {_fmt(v.get('fib_low'))}–{_fmt(v.get('fib_high'))}")
    if payload.get("plan"):
        p=payload["plan"];lines.append(f"Indicative entry {_fmt(p['entry'])} SL {_fmt(p['sl'])} TP1 {_fmt(p['tp1'])}")
    lines.append("No order placed. Waiting for confirmation.")
    return "\n".join(lines)[:1000]

def _fmt(value,precision=".4g"):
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


def render_watch(candles,symbol,q,payload):
    """Actual closed OHLCV with module-specific levels. No invented entry."""
    from .chart_renderer import _to_dataframe, charts_available
    if not charts_available() or len(candles)<20: return None
    import mplfinance as mpf
    import matplotlib.pyplot as plt
    df=_to_dataframe(candles[-80:]); labels=[]; levels=[]; colors=[]
    def line(key,val,color):
        if val is not None and math.isfinite(float(val)) and val>0:
            labels.append(f'{key} {val:.6g}');levels.append(val);colors.append(color)
    plan=payload.get('plan')
    if plan:
        for k,c in (('entry','#eab308'),('sl','#ef4444'),('tp1','#22c55e'),('tp','#16a34a')): line(k.upper(),plan[k],c)
    for r in payload['rows']:
        v=r.get('values') or (q.get('details') or {}).get(r['module'],{}).get('values',{})
        if r['module']=='BB_TRENDLINE':
            for k in ('BBmid','BBupper','BBlower','TL'): line(k,v.get(k),'#60a5fa')
        elif r['module']=='OB_STRUCTURE_VWAP':
            for k in ('OBnear','OBfar','VWAP'): line(k,v.get(k),'#c084fc')
        elif r['module']==v51cfg.MODULE:
            for k in ('channel_high','channel_low','level'):line(k,v.get(k),'#38bdf8')
        elif r['module']==v51cfg.FIB_MODULE:
            for k in ('fib_low','fib_high','ema200'):line(k,v.get(k),'#c084fc')
        else:
            for k in ('TL','POC','VAH','VAL'): line(k,v.get(k),'#38bdf8')
    fd,path=tempfile.mkstemp(prefix='sentinel_watch_',suffix='.png');os.close(fd)
    try:
        timeframe = "1H" if payload.get("version") == v51cfg.VERSION or (payload.get("version")==v51cfg.ACTIVE_VERSION and all(r["module"]==v51cfg.MODULE for r in payload["rows"])) else "15M"
        title = f"{symbol_short(symbol)} | {timeframe} CLOSED | {payload['status']}"
        kwargs=dict(type='candle',volume=True,style=mpf.make_mpf_style(base_mpf_style='nightclouds',rc={'font.family':'DejaVu Sans','figure.titleweight':'bold'}),figsize=(11,6),title=title,returnfig=True)
        if payload.get('version')==v51cfg.VERSION:
            kwargs['mav']=(20,)
        if levels: kwargs['hlines']=dict(hlines=levels,colors=colors,linestyle='--',linewidths=.8)
        fig,axes=mpf.plot(df,**kwargs)
        if labels: axes[0].text(.01,.98,'  |  '.join(labels),transform=axes[0].transAxes,va='top',fontsize=6,color='white',wrap=True)
        fig.savefig(path,dpi=120,bbox_inches='tight');plt.close(fig)
        return path
    except Exception:
        try: os.remove(path)
        except OSError: pass
        raise


def notify_watch(bot,strategy,signal,price):
    if not getattr(bot.connector,'paper',False) or not bot.telegram or not getattr(bot.telegram,'_enabled',False): return
    version=getattr(strategy,'VERSION','')
    if version not in ('STRUCTURE3.2',*v51cfg.MOMENTUM_VERSIONS) or getattr(strategy,'_open_position',None): return
    q=(signal.metadata or {}).get('quant') or {}; reason=(signal.metadata or {}).get('hold_reason')
    p=v52_watch_payload(q,reason) if version==v51cfg.ACTIVE_VERSION else v51_watch_payload(q,reason) if version==v51cfg.VERSION else watch_payload(q,reason)
    if not p: return
    bar=getattr(strategy,'quant_bar',None)
    if bar is None: return
    sig=(p['status'],tuple((r['module'],r['side'],tuple(r['missing'])) for r in p['rows']))
    last=getattr(strategy,'_sentinel_last_watch',None)
    # One consolidated alert per symbol/bar, unchanged conditions no more than
    # once every 3 bars. A confirmed entry does not wait for a WATCH alert.
    if last and (bar==last[0] or (p['status'] in ('MODULE WATCH','SETUP WATCH') and bar-last[0]<3*900000) or (last[1]==sig and bar-last[0]<3*900000)): return
    strategy._sentinel_last_watch=(bar,sig)
    text=v52_caption(strategy.symbol,price,q,p) if version==v51cfg.ACTIVE_VERSION else v51_caption(strategy.symbol,price,q,p) if version==v51cfg.VERSION else caption(strategy.symbol,price,q,p)
    try: chart=render_watch(getattr(strategy,'_latest_1h' if version==v51cfg.VERSION or (version==v51cfg.ACTIVE_VERSION and all(r['module']==v51cfg.MODULE for r in p['rows'])) else '_latest_15m',[]),strategy.symbol,q,p)
    except Exception as exc:
        logger.warning('[%s | WATCH] chart fallback %s: %s',label(version),strategy.symbol,exc);chart=None
    if chart: bot.telegram.notify_photo(chart,text)
    else: bot.telegram.notify(text)
    logger.info('[%s | WATCH] %s | %s | %s',label(version),symbol_short(strategy.symbol),p['status'],', '.join(MODULE_SHORT.get(r['module'],r['module'])+' '+r['side'].upper() for r in p['rows']))
