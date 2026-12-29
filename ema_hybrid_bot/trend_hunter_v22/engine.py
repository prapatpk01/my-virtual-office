"""Research-only V2.2 candidate. Score80 + advisory health; no automatic exit.
Host must enforce actual quote, execution risk and closed-candle state.
"""
from dataclasses import replace
from .entry_base import evaluate as v21
from .health import entry_score,adverse_health
from .dow import dow_series,rsi_series
from .quality import structure_series
from .core import _ema
def evaluate(symbol,bars,context,*,as_of,position='FLAT',last_evaluated_ts=None,last_entry_ts=None,last_exit_ts=None,entry_quote=None):
    r=v21(symbol,bars,context,as_of=as_of,position=position,last_evaluated_ts=last_evaluated_ts,
          last_entry_ts=last_entry_ts,last_exit_ts=last_exit_ts,entry_quote=entry_quote)
    if r.action!='ENTER':return r
    b=[x for x in bars if x.ts<=r.ts];h=[x for x in context if x.ts<=r.ts]
    d=1 if r.side=='LONG' else -1
    dow=dow_series(h)[-1];rsi=rsi_series(b)[-1];cost=r.diagnostics['cost_r']
    score=entry_score(d,dow,rsi,cost)
    diag=dict(r.diagnostics,quality_score=score,quality_min=80,dow_direction=dow,rsi14=rsi)
    if score<80:return replace(r,action='WAIT',engine=None,levels=None,reason='SOFT_SCORE_WAIT',diagnostics=diag)
    return replace(r,diagnostics=diag)

def health_review(bars,*,as_of,position,entry_ts):
    """Advisory health only, no changes to orders. Alerts can be deduped by returned ts/state."""
    if position not in ('LONG','SHORT'):return dict(state='FLAT',action='NONE',ts=None)
    d=1 if position=='LONG' else -1;b=[x for x in bars if x.ts<=as_of]
    if len(b)<150:return dict(state='WARMUP',action='NONE',ts=None)
    bos=structure_series(b);rs=rsi_series(b);e=_ema([x.close for x in b],30)
    flags=[b[i].ts>entry_ts and adverse_health(d,*bos[i],rs[i],b[i].close,e[i]) for i in (-2,-1)]
    state='RED' if all(flags) else 'AMBER' if flags[-1] else 'GREEN'
    return dict(state=state,action='HOLD_AND_REVIEW' if state!='GREEN' else 'HOLD',ts=b[-1].ts,rsi14=rs[-1],bos=bos[-1][0],bos_age=bos[-1][1],ema30=e[-1])

