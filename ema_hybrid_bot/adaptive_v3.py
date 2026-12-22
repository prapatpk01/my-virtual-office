"""EMA Hybrid V3.0 research/PAPER router. No exchange, orders or exit decisions."""
from dataclasses import replace
import math
import numpy as np
import pandas as pd
from adaptive_v2 import AdaptiveV2Router, risk_ok

VERSION = "V3.0"
THRESHOLD = 65

def volume_profile(frame):
    """Rolling 96-bar typical-price volume histogram; approximation, not trade-level VP."""
    d = frame.tail(96)
    low, high = float(d.low.min()), float(d.high.max())
    if high <= low or len(d) < 96 or d.volume.sum() <= 0:
        return None
    hist, edges = np.histogram((d.high+d.low+d.close)/3, bins=24, range=(low,high), weights=d.volume)
    i = int(hist.argmax())
    lo = hi = i
    acc = hist[i]
    while acc < .7*hist.sum() and (lo>0 or hi<len(hist)-1):
        if hi<len(hist)-1 and (lo==0 or hist[hi+1]>=hist[lo-1]):
            hi+=1
            acc+=hist[hi]
        else:
            lo-=1
            acc+=hist[lo]
    return {"poc":float((edges[i]+edges[i+1])/2),"val":float(edges[lo]),"vah":float(edges[hi+1])}

def regime(adx,chop,gap,slope):
    if chop>=61.8 and adx<20:
        return "SIDEWAY"
    if gap<.2 and abs(slope)<.08:
        return "COMPRESSION"
    if adx>=25 and chop<58:
        return "STRONG"
    if adx>=18 and chop<61.8:
        return "DEVELOPING"
    return "WEAK"

def volume_ok(d):
    if d is None or "volume" not in d or len(d)<96:
        return False
    v=d.volume.tail(96).astype(float)
    return bool(np.isfinite(v).all() and (v>=0).all() and v.iloc[-21:-1].mean()>0)

def ob_near(d,side,atr):
    """Simple fresh opposing candle before directional displacement; soft location only."""
    sg=1 if side=="long" else -1
    for i in range(len(d)-2,max(0,len(d)-25),-1):
        a,b=d.iloc[i],d.iloc[i+1]
        if sg*(a.close-a.open)>=0 or sg*(b.close-b.open)<.5*atr or sg*(b.close-(a.high if sg==1 else a.low))<=0:
            continue
        lo,hi=min(a.open,a.close),max(a.open,a.close)
        later=d.iloc[i+2:]
        if len(later) and (sg*(later.close-(lo if sg==1 else hi))<0).any():
            continue
        return bool(lo-.35*atr<=d.close.iloc[-1]<=hi+.35*atr)
    return False

class AdaptiveV3Router(AdaptiveV2Router):
    def __init__(self,strategy):
        super().__init__(strategy)
        self.states={}

    def _state(self,m15):
        return self.states.setdefault(str(m15.attrs.get("symbol","DEFAULT")) if m15 is not None else "DEFAULT",{})

    def _volume_score(self, frame, rv, side):
        return 15 if rv>=1.5 else 10 if rv>=1 else 5 if rv>=.7 else 0

    def _evaluate(self,h1,m15,state):
        s={"strategy_version":VERSION,"selected":None,"arbitration":"WAIT","trigger":"NOT_EVALUATED",
           "bar":str(m15.index[-1]) if m15 is not None and len(m15) else "NO_BAR","threshold":THRESHOLD}
        def wait(why):
            s.update(arbitration=why,blocked=why)
            return None,s
        if not self._valid_frame(h1) or not self._valid_frame(m15) or not volume_ok(m15):
            return wait("DATA_NOT_READY")
        h=h1.close.astype(float)
        c=m15.close.astype(float)
        f,l=self._ema(h,21),self._ema(h,55)
        e8,e13,e21=[self._ema(c,n) for n in (8,13,21)]
        adx,pdi,mdi,chop,ha=self._adx_chop(h1)
        _,_,_,_,ma=self._adx_chop(m15)
        atr,hatr=float(ma.iloc[-1]),float(ha.iloc[-1])
        a,p,m,ch=map(lambda x:float(x.iloc[-1]),(adx,pdi,mdi,chop))
        entry=float(c.iloc[-1])
        roc=c.pct_change(9)*100
        r,prev=float(roc.iloc[-1]),float(roc.iloc[-2])
        rv=float(m15.volume.iloc[-1]/m15.volume.iloc[-21:-1].mean())
        if not all(math.isfinite(x) for x in (atr,hatr,a,p,m,ch,r,prev,rv)) or min(atr,hatr)<=0:
            return wait("DATA_NOT_READY")
        slope=float((f.iloc[-1]-f.iloc[-4])/hatr)
        gap=abs(float(f.iloc[-1]-l.iloc[-1]))/hatr
        side="long" if f.iloc[-1]>l.iloc[-1] else "short" if f.iloc[-1]<l.iloc[-1] else None
        rg=regime(a,ch,gap,slope)
        s.update(direction=side.upper() if side else "NEUTRAL",regime=rg,ema13=float(e13.iloc[-1]),
                 ema21_1h=float(f.iloc[-1]),ema55_1h=float(l.iloc[-1]),adx=a,chop=ch,pdi=p,mdi=m,
                 roc=r,rvol=rv,atr=atr,smc="LOCATION_ONLY")
        if not side:
            return wait("EMA_BIAS_NEUTRAL")
        sg=1 if side=="long" else -1
        trend=10+8*int(sg*slope>0)+6*int(sg*(p-m)>0)+6*int(rg in {"STRONG","DEVELOPING"})
        momentum=8*int(sg*r>0)+7*int(sg*(r-prev)>0)
        volume=self._volume_score(m15,rv,side)
        prof=volume_profile(m15)
        if prof is None:
            return wait("VOLUME_PROFILE_UNAVAILABLE")
        highs,lows=self.smc._pivots(m15)
        structure=self.smc._structure_bias(m15)
        ob=ob_near(m15,side,atr)
        loc=8*int(structure==side)+6*int(sg*(entry-prof["poc"])>=0)+6*int(ob)
        b=m15.iloc[-1]
        distance=abs(entry-float(e13.iloc[-1]))/atr
        candle=float(b.high-b.low)/atr
        directional=sg*(b.close-b.open)>0 and sg*(entry-e13.iloc[-1])>0
        aligned=sg*(e8.iloc[-1]-e13.iloc[-1])>0
        age=self._cross_age(e8,e13,side)
        pull=self._pullback(m15,e8,e13,e21,atr,side)
        # A fresh reclaim or rejection bar, not a repeated existing EMA stack.
        prev_b=m15.iloc[-2]
        fresh_pull=pull and (sg*(prev_b.close-e13.iloc[-2])<=0 or
                   (b.low<=e13.iloc[-1]+.2*atr if sg==1 else b.high>=e13.iloc[-1]-.2*atr) or
                   (b.low<=e21.iloc[-1]+.2*atr if sg==1 else b.high>=e21.iloc[-1]-.2*atr))
        level=float(m15.high.iloc[-13:-1].max() if sg==1 else m15.low.iloc[-13:-1].min())
        breakout=aligned and directional and sg*(entry-level)>0
        # Prefer pullback, then fresh cross, then continuation; compression only breakout.
        candidates=[]
        if fresh_pull and rg in {"STRONG","DEVELOPING","WEAK"}: candidates.append("PULLBACK")
        if age and rg in {"STRONG","DEVELOPING"}: candidates.append("CROSS")
        if breakout and rg in {"STRONG","DEVELOPING","COMPRESSION"}: candidates.append("BREAKOUT")
        trigger=candidates[0] if candidates else "NONE"
        quality=8*int(directional and trigger!="NONE")+6*int(distance<=.4)+6*int(candle<=1.2)
        score=trend+momentum+volume+loc+quality
        s.update(trigger=trigger,triggers=candidates,score=score,components=dict(trend=trend,momentum=momentum,volume=volume,location=loc,trigger=quality),
                 profile=prof,structure=structure or "NEUTRAL",ob_near=ob,distance_atr=distance,candle_atr=candle,
                 breakout_level=level)
        if rg=="SIDEWAY": return wait("REGIME_SIDEWAY")
        if trigger=="NONE": return wait("WAIT_TRIGGER")
        if not directional or not aligned: return wait("WAIT_DIRECTIONAL_CLOSE")
        # Retain original quote and structural-risk guards; no wider stops to pass RR.
        if distance>.8: return wait("ANTI_CHASE")
        if candle>1.8: return wait("OVERSIZE_CANDLE")
        event=side+"|"+trigger+"|"+(m15.index[-age].isoformat() if trigger=="CROSS" else m15.index[-1].isoformat())
        s["event"]=event
        if event==state.get("consumed_event"): return wait("DUPLICATE_SETUP")
        if score<THRESHOLD: return wait("WAIT_SCORE")
        # Confirmed swing stop, same original risk bounds.
        sig=self._structural_signal(m15,side,VERSION)
        if sig is None or not risk_ok(entry,float(sig.stop_loss),atr,side):
            return wait("STRUCTURAL_SL_BLOCK")
        # Explicit nearby confirmed opposing swing: room through first target.
        risk=abs(entry-float(sig.stop_loss))
        obstacles=[v for _,v in (highs if sg==1 else lows) if sg*(v-entry)>0]
        if trigger=="BREAKOUT" and obstacles and min(sg*(v-entry) for v in obstacles)<1.22*risk:
            return wait("STRUCTURAL_ROOM_BLOCK")
        reason=f"{VERSION}|{trigger}|{rg}|SCORE={score}/{THRESHOLD}|ROC={r:.3f}|RVOL={rv:.2f}|SL=15M_SWING"
        sig=replace(sig,trigger="MA_CROSS|V3.0|ENGINE_TP2",reason=reason,q_1h=float(score),adx_1h=a,chop_1h=ch)
        s.update(selected="MA_CROSS",arbitration="V3_"+trigger,order_type="MARKET")
        return sig,s

    def generate(self,h1,m15):
        sig,s=self._evaluate(h1,m15,self._state(m15))
        self.strategy.last_engine_status=s
        self.last_arbitration=s["arbitration"]
        self.last_selected=s["selected"]
        return sig

    def status_text(self,h1,m15):
        from monitoring_v221 import compact_decision
        _,s=self._evaluate(h1,m15,dict(self.states.get(str(m15.attrs.get("symbol","DEFAULT")) if m15 is not None else "DEFAULT",{})))
        return compact_decision(s)
