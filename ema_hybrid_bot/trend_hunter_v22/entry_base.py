"""Research signal adapter. BTC/SOL use original V2, CL alternative 30m/2h candidate;
XAU is deliberately disabled (no robust profile). No execution or network."""
from dataclasses import replace
from .core import Config,Decision,_levels
from .multi_tf import evaluate as core
from .quality import Quality,gate,structure_series,chop_series
PB=Quality(engines='PULLBACK',cost_r=.20,structure='same',extension=.9)
def evaluate(symbol,bars,context,*,as_of,position='FLAT',last_evaluated_ts=None,last_entry_ts=None,last_exit_ts=None,entry_quote=None,cl_adx=22):
    symbol=symbol.upper().split('/')[0].removesuffix('USDT')
    if symbol not in ('BTC','SOL','CL'):
        return Decision(None,'HOLD' if position!='FLAT' else 'WAIT',position,reason='HOST_MANAGES_POSITION' if position!='FLAT' else 'SYMBOL_DISABLED')
    if cl_adx not in (20,22):raise ValueError('CL research profiles ADX20 or ADX22')
    tf=1800 if symbol=='CL' else 900
    q=replace(PB,adx=cl_adx,chop=55) if symbol=='CL' else PB
    cfg=replace(Config(),enable_breakout=False,enable_trend=False,adx_min=q.adx)
    r=core(bars,context,as_of=as_of,position=position,last_evaluated_ts=last_evaluated_ts,
           last_entry_ts=last_entry_ts,last_exit_ts=last_exit_ts,cfg=cfg,entry_seconds=tf,context_seconds=4*tf)
    if r.action!='ENTER':return r
    b=[x for x in bars if x.ts<=r.ts];h=[x for x in context if x.ts<=r.ts]
    at=r.diagnostics['atr'];ax=r.diagnostics['adx'];d=1 if r.side=='LONG' else -1
    bos,age=structure_series(b,cfg.swing)[-1];hb=structure_series(h,cfg.swing)[-1][0];ch=chop_series(b)[-1]
    ext=abs(b[-1].close-r.diagnostics['ema_exit'])/at
    px=b[-1].close if entry_quote is None else float(entry_quote)
    if not 0<px<float('inf'):return replace(r,action='WAIT',engine=None,levels=None,reason='INVALID_QUOTE')
    diag=dict(r.diagnostics,entry_seconds=tf,context_seconds=tf*4,bos_direction=bos,bos_age=age,chop=ch,
              ema30_distance_atr=ext,cost_r=.0014*px/(cfg.sl_atr*at),quote_verified=entry_quote is not None)
    if not gate(q,r.engine,d,at,px,(ax,ch,bos,age,hb,0.,ext)):
        return replace(r,action='WAIT',engine=None,levels=None,reason='QUALITY_WAIT',diagnostics=diag)
    lev=_levels(px,at,d,cfg)
    if min(lev.stop,lev.tp1,lev.tp2,lev.after_tp1_stop)<=0:return replace(r,action='WAIT',engine=None,levels=None,reason='INVALID_REFERENCE_LEVELS',diagnostics=diag)
    return replace(r,diagnostics=diag,levels=lev)
