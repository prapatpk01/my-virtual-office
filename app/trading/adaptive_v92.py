"""Adaptive V9.2 frozen, cost-aware PAPER research profiles.

Pure functions reused by the historical replay and selected PAPER runtime.
No exchange calls. Profiles predeclared before inspecting held-out outcomes.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
import math

@dataclass(frozen=True)
class Profile:
    name:str
    min_net_rr:float=0.
    chase_atr:float=0.
    aligned_structure:bool=False
    amd_guard:bool=False
    fresh_trigger:bool=False
    fresh_zone:bool=False
    quality_min:float=65.
    tp1_r:float=1.22
    tp2_r:float=1.68
    aegis_exit:bool=True
    early_exit:bool=False
    time_stop:bool=False
    cooldown_min:int=5
    cost_lock:bool=False
    correlated:bool=False

# Incremental ablation rather than optimizer searching arbitrary dozens of knobs.
BASELINE=Profile('v91_baseline')
PROFILES=(
    BASELINE,
    Profile('economic',1.05,0.,cost_lock=True,correlated=True,cooldown_min=30),
    Profile('economic_shadow',1.05,0.,aegis_exit=False,cost_lock=True,correlated=True,cooldown_min=30),
    Profile('balanced',1.05,.85,False,True,True,False,70.,aegis_exit=False,early_exit=True,cooldown_min=30,cost_lock=True,correlated=True),
    Profile('balanced_active',1.05,.85,False,True,True,False,70.,aegis_exit=True,early_exit=True,cooldown_min=30,cost_lock=True,correlated=True),
    Profile('strict',1.10,.50,True,True,True,True,75.,aegis_exit=False,early_exit=True,time_stop=True,cooldown_min=30,cost_lock=True,correlated=True),
    Profile('balanced_wider_reward',1.10,.85,False,True,True,False,70.,1.35,2.10,False,True,False,30,True,True),
    Profile('economic_wider_reward',1.10,0.,False,True,False,False,65.,1.35,2.10,False,False,False,30,True,True),
    Profile('balanced_time',1.05,.85,False,True,True,False,70.,1.22,1.68,False,True,True,30,True,True),
    Profile('strict_wider_reward',1.10,.65,True,True,True,True,75.,1.35,2.10,False,True,False,30,True,True),
)
# This mapping is intentionally fixed until the chronological comparison selects
# one profile. Runtime activation explicitly writes ACTIVE_PROFILE separately.
ACTIVE_PROFILE='strict_wider_reward'

def active_profile():
    return next(p for p in PROFILES if p.name==ACTIVE_PROFILE)

def by_name(name):
    return next((p for p in PROFILES if p.name==name),None)

def net_rr_and_risk(entry,sl,tp1,tp2,side,fee=.0006,slip=.0001):
    """Per-unit reward/risk including adverse entry/exit slippage and taker fees.
    Full planned path assumes both 50% targets, not a probability forecast.
    """
    sg=1 if side=='LONG' else -1
    e=entry*(1+sg*slip);stop=sl*(1-sg*slip)
    targets=[tp1*(1-sg*slip),tp2*(1-sg*slip)]
    loss=sg*(e-stop)+fee*(e+stop)
    reward=sum(.5*(sg*(p-e)-fee*(e+p)) for p in targets)
    return (reward/loss if loss>0 else -1.,loss)

def entry_plan(i,price,p,required_quality=65.,risk_budget=5.,margin=20.,leverage=20.,fee=.0006,slip=.0001,min_sl_pct=.0025,max_sl_pct=.03):
    side='LONG' if i.get('long_signal') else 'SHORT' if i.get('short_signal') else None
    if not side:return None,'WAIT_SETUP'
    sg=1 if side=='LONG' else -1;long=side=='LONG';suffix='long' if long else 'short'
    qdata=i.get('quality_'+suffix) or {};q=float(qdata.get('score') or 0)
    if q<max(required_quality,p.quality_min):return None,'QUALITY'
    if qdata.get('veto'):return None,'KDJ_VETO'
    if p.aligned_structure and i.get('structure_bias')!=side:return None,'STRUCTURE_ALIGNMENT'
    if p.amd_guard and str(i.get('amd_phase','')).upper()=='DISTRIBUTION_'+('SHORT' if long else 'LONG'):return None,'AMD_OPPOSED'
    zone=i.get('zone_'+suffix) or {}
    a=float(i.get('atr5') or 0)
    if p.chase_atr:
        edge=float(zone.get('zone_high' if long else 'zone_low') or 0)
        if a<=0 or edge<=0 or sg*(price-edge)<0 or sg*(price-edge)/a>p.chase_atr:return None,'NO_CHASE'
    if p.fresh_trigger:
        sweep=i.get('sweep_'+suffix) or {};mss=i.get('mss_'+suffix) or {}
        fresh_sweep=sweep.get('valid') and 0<=int(sweep.get('age',100))<=8
        fresh_mss=mss.get('valid') and mss.get('displacement') and mss.get('armed') and 0<=int(mss.get('age',100))<=5
        # Sweep alone must show current micro breakout or a fresh MSS.
        micro=bool(i.get('v92_micro_'+suffix) or (i.get('micro_'+suffix) or {}).get('entry_ready'))
        if not (fresh_mss or (fresh_sweep and micro)):return None,'WAIT_FRESH_MICRO_BOS'
    if p.fresh_zone and (not zone.get('v92_fresh',False) or int(zone.get('v92_age',zone.get('age',100)))>12):return None,'ZONE_STALE'
    entry=float(price);raw=float(i.get('sl') or 0)
    if not all(math.isfinite(x) for x in (entry,raw)) or min(entry,raw)<=0 or sg*(entry-raw)<=0:return None,'SL_INVALID'
    risk=max(sg*(entry-raw),entry*min_sl_pct)
    if risk>max_sl_pct*entry:return None,'SL_WIDE'
    sl=entry-sg*risk;tp1=entry+sg*risk*p.tp1_r;tp2=entry+sg*risk*p.tp2_r
    rr,net_risk=net_rr_and_risk(entry,sl,tp1,tp2,side,fee,slip)
    if p.min_net_rr and rr<p.min_net_rr:return None,'NET_RR'
    unit_risk=net_risk if p.name!='v91_baseline' else risk
    qty=min(risk_budget/unit_risk,margin*leverage/entry)
    if qty<=0:return None,'SIZE'
    return dict(direction=side,entry=entry,sl=sl,tp1=tp1,tp2=tp2,size=qty,risk_usdt=qty*risk,net_risk_usdt=qty*net_risk,net_rr=rr,
                quality_score=q,sl_pct=100*risk/entry,profile=p.name,zone=zone.get('type','UNKNOWN')), 'PASS'

def runner_lock(entry,initial_sl,side,fee=.0006,slip=.0001,lock_r=.10):
    """Minimum stop accounting for all costs of the remaining leg."""
    sg=1 if side=='LONG' else -1
    distance=abs(entry-initial_sl)
    actual=entry*(1+sg*slip)
    cost_be=actual*(1+sg*fee)/(1-sg*fee)/(1-sg*slip)
    return max(entry+lock_r*distance,cost_be) if sg==1 else min(entry-lock_r*distance,cost_be)

def early_decision(p,side,entry,initial_sl,opened,mfe,now,i,price,prior_m15,count):
    """Only closed-bar confirmation, once per distinct M15. Returns state too."""
    if not (p.early_exit or p.time_stop):return None,prior_m15,count
    stamp=i.get('v92_m15_ts')
    if p.early_exit and stamp is not None and stamp!=prior_m15:
        opposite='SHORT' if side=='LONG' else 'LONG'
        opposing=(i.get('tss_bias')==opposite and i.get('structure_bias')==opposite)
        count=count+1 if opposing else 0
        prior_m15=stamp
    if p.early_exit and count>=2:return 'V92_STRUCTURE_INVALIDATION',prior_m15,count
    if p.time_stop and now-opened>=7200 and abs(entry-initial_sl)>0 and mfe/abs(entry-initial_sl)<.6:
        return 'V92_NO_FOLLOW_THROUGH',prior_m15,count
    return None,prior_m15,count
