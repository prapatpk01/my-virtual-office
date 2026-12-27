"""Experimental Bitget XAUUSDT-only PAPER profile, distinct from MT5 signal-only.
H2/H1 baseline or H4/H1/M15 trial, TP single 1.35R, 0.25% planned risk with margin cap.
No exchange API access in the signal/indicator code; host must enforce PAPER.
"""
from __future__ import annotations
import asyncio,json,math,time,os
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
import pandas as pd
from xau_challenge_signal import _features,_supertrend,_structure,_fib_touch
ENGINE="XAU_V11_PAPER"
RR=1.35
COST_CAP=.20
RISK_PCT=.0025
HOLD_HOURS=24
M15_VERSION="XAU_V11_M15_PAPER"

def m15_profile():
    return os.getenv("EMA_XAU_PROFILE","H2_H1").strip().upper()=="H4_H1_M15"

def profile_name(m15):
    return "H4/H1/M15" if m15 else "H2/H1"

def session_hours(index):
    return (index.weekday<4)|((index.weekday==4)&(index.hour<21))|((index.weekday==6)&(index.hour>=18))

def entry_session(t):
    return t.weekday()<5 and 8<=t.hour<19

def prepare(h1_open,asof,minutes=60):
    """Convert real exchange open timestamps to closed UTC; filter weekly market hours.
    Aggregate H2 from closed H1 exactly as historical session-filtered replay.
    """
    if len(h1_open)<600 or h1_open.index.tz is None or not h1_open.index.is_unique or not h1_open.index.is_monotonic_increasing:return None
    d=h1_open[['open','high','low','close','volume']].astype(float).copy()
    if not np.isfinite(d.values).all() or (d[['open','high','low','close']]<=0).any().any() or (d.volume<0).any():return None
    if (d.high<d[['open','low','close']].max(axis=1)).any() or (d.low>d[['open','high','close']].min(axis=1)).any():return None
    d=d.loc[session_hours(d.index)]
    d.index=d.index+pd.Timedelta(minutes=minutes)
    d=d.loc[d.index<=asof]
    if len(d)<600 or d.index[-1]!=asof:return None
    return d

def evaluate(h1_open,asof,news_times=()):
    d0=prepare(h1_open,asof)
    if d0 is None:return "WARMUP_OR_STALE_H1",None,None
    return _evaluate_profile(d0,d0,asof,news_times,False)

def evaluate_m15(m15_open,h1_open,asof,news_times=()):
    d0=prepare(m15_open,asof,15)
    h0=prepare(h1_open,asof.floor("1h"),60)
    if d0 is None:return "WARMUP_OR_STALE_M15",None,None
    if h0 is None:return "WARMUP_OR_STALE_H1",None,d0
    return _evaluate_profile(d0,h0,asof,news_times,True)

def _evaluate_profile(d0,h0,asof,news_times,m15):
    d=_features(d0)
    htf="4h" if m15 else "2h"
    h=h0.resample(htf,label="right",closed="right").agg(dict(open="first",high="max",low="min",close="last",volume="sum")).dropna()
    h=_features(h[h.index<=asof])
    if len(h)<150:return ("H4_WARMUP" if m15 else "H2_WARMUP"),None,d
    if asof-h.index[-1]>pd.Timedelta(htf):return ("STALE_H4" if m15 else "STALE_H2"),None,d
    day=(d.index-pd.Timedelta(minutes=15 if m15 else 60)).normalize()
    d["vwap"]=((d.high+d.low+d.close)/3*d.volume).groupby(day).cumsum()/d.volume.groupby(day).cumsum()
    hs,hb,_,levels=_structure(h);ht=_supertrend(h);_,_,legs,_=_structure(d)
    if m15:
        qh=_features(h0)
        _,qb,_,_=_structure(qh);qt=_supertrend(qh)
    else:qh=qb=qt=None
    def at(i):
        t=d.index[i];j=h.index.searchsorted(t,side="right")-1
        if j<0 or t-h.index[j]>pd.Timedelta(htf) or not entry_session(t):return None,"SESSION_CLOSED"
        if any(abs((t-n).total_seconds())<=1800 for n in news_times):return None,"NEWS_BLACKOUT"
        q=d.iloc[i];prev=d.iloc[i-1];x=h.iloc[j];sg=int(hb[j])
        if not sg or sg!=ht[j]:return None,"DOW_SUPERTREND_WAIT"
        if m15:
            k=qh.index.searchsorted(t,side="right")-1
            if k<0 or t-qh.index[k]>pd.Timedelta("1h"):return None,"STALE_H1"
            if sg!=qb[k] or sg!=qt[k]:return None,"H4_H1_DIRECTION_WAIT"
            x=qh.iloc[k]
            if not(x.adx>=20 and x.chop<=58):return None,"ADX_CHOP_WAIT"
        elif not(x.adx>=22 and x.chop<=55):return None,"ADX_CHOP_WAIT"
        if not math.isfinite(q.atr) or q.atr<=0 or not math.isfinite(q.vwap):return None,"ATR_OR_VWAP_WAIT"
        fib=_fib_touch(d,legs[sg][i],sg,i)
        ema=sg*(q.e9-q.e21)>0;vwap=sg*(q.close-q.vwap)>0
        if int(ema)+int(vwap)+int(fib is not None)<2:return None,"CONFLUENCE_WAIT"
        green=sg*(q.close-q.open)>0;close_ok=sg*(q.close-q.e9)>0
        def near(r,level):return r.low<=level+.3*r.atr and r.high>=level-.3*r.atr
        recent=d.iloc[i-2:i+1]
        ema_touch=any(near(r,r.e9) or near(r,r.e21) for _,r in recent.iterrows())
        vwap_touch=any(near(r,r.vwap) for _,r in recent.iterrows())
        reclaim=(sg*(prev.close-prev.e9)<=0) or near(q,q.e9) or sg*(q.close-(prev.high if sg==1 else prev.low))>0
        ema_trigger=ema_touch and ema and close_ok and green and reclaim
        vwap_trigger=vwap_touch and vwap and green and sg*(q.close-q.e21)>0 and (sg*(prev.close-prev.vwap)<=0 or near(q,q.vwap) or sg*(q.e9-prev.e9)>0)
        fib_trigger=fib is not None and green and close_ok and reclaim
        triggers=[name for name,ok in (("FIB",fib_trigger),("VWAP",vwap_trigger),("EMA",ema_trigger)) if ok]
        if not triggers:return None,"TRIGGER_WAIT"
        pull=d.low.iloc[i-3:i+1].min() if sg==1 else d.high.iloc[i-3:i+1].max()
        stop=pull-sg*.15*q.atr
        floor=4.5 if m15 else 2.5
        stop=min(stop,q.close-floor*q.atr) if sg==1 else max(stop,q.close+floor*q.atr)
        ahead=[v for v in levels[sg][j] if sg*(v-q.close)>0]
        room=(min(ahead) if sg==1 else max(ahead)) if ahead else sg*1e9
        return dict(side=sg,signal=float(q.close),sl=float(stop),atr=float(q.atr),room=float(room),
                    triggers=triggers,profile=M15_VERSION if m15 else ENGINE,adx=float(x.adx),chop=float(x.chop),fib=fib,ema=bool(ema),vwap=bool(vwap),
                    dow="HH/HL" if hs[j]==1 else "LH/LL" if hs[j]==-1 else "BOS"),"CANDIDATE"
    p,reason=at(len(d)-1)
    if p is None:return reason,None,d
    prev,_=at(len(d)-2)
    if prev and prev["side"]==p["side"]:p["triggers"]=[k for k in p["triggers"] if k not in prev["triggers"]]
    if not p["triggers"]:return "DUPLICATE_SETUP",None,d
    p["trigger"]=p["triggers"][0]
    return reason,p,d

def executable(p,price,bid,ask,fee):
    sg=p["side"];risk=sg*(price-p["sl"]);at=p["atr"]
    if not .8*at<=risk<=(5. if p.get("profile")==M15_VERSION else 3.)*at:return "STOP_RANGE",None
    if sg*(price-p["signal"])>.25*at:return "ANTI_CHASE",None
    if sg*(p["room"]-price)<.5*risk:return "STRUCTURE_ROOM",None
    # Round-trip fee plus at least 1bp per side execution reserve, or actual spread.
    cost=(2*fee*price+max(ask-bid,.0002*price))/risk
    if not math.isfinite(cost) or cost>COST_CAP:return "COST_GATE",None
    return "PASS",dict(p,entry=price,risk=risk,tp=price+sg*RR*risk,cost_r=cost)

class Calendar:
    """Bounded, cached public economic calendar, fail closed when not covered."""
    def __init__(self):
        self.start=self.end=None;self.events=();self.refresh_after=0;self.task=None
        try:
            p=json.loads(Path(__file__).with_name("xau_paper_calendar.json").read_text())
            self.start=pd.Timestamp(p["valid_from"]);self.end=pd.Timestamp(p["valid_until"])
            self.events=tuple(pd.Timestamp(e["time"]) for e in p["events"])
        except Exception:pass
    def known(self,now):
        return bool(self.start is not None and self.end is not None and self.start<=now-pd.Timedelta(minutes=30) and now+pd.Timedelta(minutes=30)<self.end)
    def blackout(self,now):
        return any(abs((now-v).total_seconds())<=1800 for v in self.events)
    def refresh(self,now):
        if now.weekday()>4 or time.time()<self.refresh_after:return
        if self.task and not self.task.done():return
        self.refresh_after=time.time()+6*3600
        self.task=asyncio.create_task(self._refresh(now))
    async def _refresh(self,now):
        def fetch():
            url="https://nfs.faireconomy.media/ff_calendar_thisweek.json"
            with urlopen(Request(url,headers={"Accept":"application/json","User-Agent":"EMA-XAU-PAPER/1.1"}),timeout=8) as r:
                raw=r.read(500001)
            if len(raw)>500000:raise ValueError()
            rows=json.loads(raw)
            if not isinstance(rows,list) or len(rows)<3:raise ValueError()
            stamped=[]
            for e in rows:
                t=pd.Timestamp(e["date"])
                if t.tzinfo is None:raise ValueError()
                stamped.append((t.tz_convert("UTC"),e))
            start=(now.normalize()-pd.Timedelta(days=(now.weekday()+1)%7));end=start+pd.Timedelta(days=7)
            if min(t for t,e in stamped)<start-pd.Timedelta(days=1) or max(t for t,e in stamped)>end+pd.Timedelta(days=1):raise ValueError()
            if not any(start<=t<end for t,e in stamped):raise ValueError()
            ev=tuple(t for t,e in stamped if e.get("country")=="USD" and str(e.get("impact")).lower()=="high")
            return start,end,ev
        try:
            self.start,self.end,self.events=await asyncio.to_thread(fetch)
        except Exception:
            # Keep documented verified snapshot until expiry.
            pass
