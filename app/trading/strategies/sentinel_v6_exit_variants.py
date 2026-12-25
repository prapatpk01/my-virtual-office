"""V6 risk/exit ablation; identical setup and initial structural stop.

Reference net-RR is recalculated honestly against fixed targets. Placing
a lower target cannot bypass the cost gate. No broker or router calls.
"""
from dataclasses import dataclass
from . import sentinel_momentum_runner_v5 as v5
from . import sentinel_adaptive_pullback_v6 as v6
from .sentinel_quant_strategy import net_rr

@dataclass(frozen=True)
class ExitVariant:
    name:str
    mode:str
    first_r:float|None
    final_r:float
PROFILES=(
    ExitVariant('single_1.8R','fixed',None,1.8),
    ExitVariant('two_1.25R_2R','fixed',1.25,2.0),
    ExitVariant('chandelier_1.5R_runner','chandelier',1.5,2.5),
)

def entry_at_open(candidate,price,profile):
    p,why=v6.entry_at_open(candidate,price)
    if not p:return None,why
    e=p['entry'];s=p['sign'];risk=p['risk'];tp=e+s*profile.final_r*risk
    t1=e+s*profile.first_r*risk if profile.first_r is not None else None
    rr=net_rr(e,p['sl'],tp,p['side'],t1,trim=.5)
    if rr<1.15:return None,'EXIT_TARGET_NET_RR'
    # For a runner final_r is reference only, not a fixed exit.
    return dict(p,tp1=t1,tp2=tp,net_rr_reference=rr,exit_variant=profile.name),'PASS'

def exit_events(p,bar,profile,ts,entry_bar=False):
    if profile.first_r is not None:return v5.exit_events(p,bar,profile,ts,entry_bar=entry_bar)
    s=p['sign'];stop=p['stop'];adv=bar.low if s==1 else bar.high;fav=bar.high if s==1 else bar.low
    if not entry_bar and s*(bar.open-stop)<=0:return [('GAP_SL',bar.open,1.)]
    if not entry_bar and ts-p['ts']>=48*v5.HOUR and s*(bar.open-p['entry'])<.5*p['risk']:return [('TIME',bar.open,1.)]
    if s*(adv-stop)<=0:return [('SL',stop,1.)]
    if s*(fav-p['tp2'])>=0:return [('TP_SINGLE',p['tp2'],1.)]
    return []
