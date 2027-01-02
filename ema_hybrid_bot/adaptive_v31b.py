"""V3.1B closed-candle research/PAPER router; no order or network access."""
from dataclasses import replace
import math
from adaptive_v2 import risk_ok
from adaptive_v3 import AdaptiveV3Router, volume_ok, volume_profile, ob_near, regime

VERSION = "V3.1B"
THRESHOLDS = {"PULLBACK":55,"CROSS":60,"BREAKOUT":65}
CHASE_LIMITS = {"PULLBACK":1.3,"CROSS":1.2,"BREAKOUT":1.5}

def quote_distance_limit(setup):
    return CHASE_LIMITS.get(setup,.8)

class AdaptiveV31BRouter(AdaptiveV3Router):
    def _volume_score(self, frame, rv, side):
        return 5 if rv>=1.5 else 3 if rv>=1 else 1 if rv>=.7 else 0

    def _evaluate(self,h1,m15,state):
        s={"strategy_version":VERSION,"selected":None,"arbitration":"WAIT","trigger":"NOT_EVALUATED",
           "bar":str(m15.index[-1]) if m15 is not None and len(m15) else "NO_BAR","threshold":None}
        def wait(why):
            s.update(arbitration=why,blocked=why)
            return None,s
        if not self._valid_frame(h1) or not self._valid_frame(m15):
            return wait("DATA_NOT_READY")
        h=h1.close.astype(float)
        c=m15.close.astype(float)
        f,l=self._wma(h,10),self._wma(h,20)
        e8,e13,e21=[self._ema(c,n) for n in (8,13,21)]
        adx,pdi,mdi,chop,ha=self._adx_chop(h1)
        _,_,_,_,ma=self._adx_chop(m15)
        atr,hatr=float(ma.iloc[-1]),float(ha.iloc[-1])
        a,p,m,ch=map(lambda x:float(x.iloc[-1]),(adx,pdi,mdi,chop))
        entry=float(c.iloc[-1])
        roc=c.pct_change(9)*100
        r,prev=float(roc.iloc[-1]),float(roc.iloc[-2])
        rv=float(m15.volume.iloc[-1]/m15.volume.iloc[-21:-1].mean()) if volume_ok(m15) else None
        if not all(math.isfinite(x) for x in (atr,hatr,a,p,m,ch,r,prev)) or min(atr,hatr)<=0:
            return wait("DATA_NOT_READY")
        slope=float((f.iloc[-1]-f.iloc[-4])/hatr)
        gap=abs(float(f.iloc[-1]-l.iloc[-1]))/hatr
        side="long" if f.iloc[-1]>l.iloc[-1] else "short" if f.iloc[-1]<l.iloc[-1] else None
        rg=regime(a,ch,gap,slope)
        s.update(direction=side.upper() if side else "NEUTRAL",regime=rg,ema13=float(e13.iloc[-1]),
                 wma10_1h=float(f.iloc[-1]),wma20_1h=float(l.iloc[-1]),adx=a,chop=ch,pdi=p,mdi=m,
                 roc=r,rvol=rv,atr=atr,smc="LOCATION_ONLY")
        if not side:
            return wait("WMA_BIAS_NEUTRAL")
        sg=1 if side=="long" else -1
        trend=10+8*int(sg*slope>0)+6*int(sg*(p-m)>0)+6*int(rg in {"STRONG","DEVELOPING"})
        momentum=12*int(sg*r>0)+8*int(sg*(r-prev)>0)
        volume=self._volume_score(m15,rv,side) if rv is not None else 0
        prof=volume_profile(m15) if rv is not None else None
        highs,lows=self.smc._pivots(m15)
        structure=self.smc._structure_bias(m15)
        ob=ob_near(m15,side,atr)
        loc=8*int(structure==side)+4*int(prof is not None and sg*(entry-prof["poc"])>=0)+3*int(ob)
        b=m15.iloc[-1]
        distance=abs(entry-float(e13.iloc[-1]))/atr
        candle=float(b.high-b.low)/atr
        directional=sg*(b.close-b.open)>0 and sg*(entry-e13.iloc[-1])>0
        aligned=sg*(e8.iloc[-1]-e13.iloc[-1])>0
        age=self._cross_age(e8,e13,side)
        # Closed-bar touch then reclaim; no compulsory wick ratio or micro-BOS.
        touched = any(m15.low.iloc[i]-.2*atr <= line.iloc[i] <= m15.high.iloc[i]+.2*atr
                      for i in range(-3,0) for line in (e13,e21))
        prev_b=m15.iloc[-2]
        current_touch=any(b.low-.2*atr<=line.iloc[-1]<=b.high+.2*atr for line in (e13,e21))
        reclaim=sg*(prev_b.close-e13.iloc[-2])<=0
        continuation=sg*(entry-(prev_b.high if sg==1 else prev_b.low))>0
        fresh_pull=aligned and directional and touched and (current_touch or reclaim or continuation)
        level=float(m15.high.iloc[-13:-1].max() if sg==1 else m15.low.iloc[-13:-1].min())
        breakout=aligned and directional and sg*(entry-level)>0
        # Prefer pullback, then fresh cross, then continuation; regime supplies soft points.
        candidates=[]
        if fresh_pull: candidates.append("PULLBACK")
        if age: candidates.append("CROSS")
        if breakout: candidates.append("BREAKOUT")
        trigger=candidates[0] if candidates else "NONE"
        threshold=THRESHOLDS.get(trigger)
        quality=18*int(directional and aligned and trigger!="NONE")+6*int(distance<=.6)+6*int(candle<=1.2)
        score=trend+momentum+volume+loc+quality
        s.update(trigger=trigger,triggers=candidates,score=score,threshold=threshold,components=dict(trend=trend,momentum=momentum,volume=volume,location=loc,trigger=quality),
                 profile=prof,structure=structure or "NEUTRAL",ob_near=ob,distance_atr=distance,candle_atr=candle,
                 breakout_level=level)
        if trigger=="NONE": return wait("WAIT_TRIGGER")
        if not directional or not aligned: return wait("WAIT_DIRECTIONAL_CLOSE")
        # Setup-specific EMA distance; original quote drift and structural risk remain.
        if distance>CHASE_LIMITS[trigger]: return wait("ANTI_CHASE")
        if candle>1.8: return wait("OVERSIZE_CANDLE")
        event=side+"|"+trigger+"|"+(m15.index[-age].isoformat() if trigger=="CROSS" else m15.index[-1].isoformat())
        s["event"]=event
        if event==state.get("consumed_event"): return wait("DUPLICATE_SETUP")
        if score<threshold: return wait("WAIT_SCORE")
        # Confirmed swing stop, same original risk bounds.
        sig=self._structural_signal(m15,side,VERSION)
        single=getattr(self.strategy,'live_single_v53',False) is True
        if sig is None or (not single and not risk_ok(entry,float(sig.stop_loss),atr,side)):
            return wait("STRUCTURAL_SL_BLOCK")
        # Explicit nearby confirmed opposing swing: room through first target.
        risk=abs(entry-float(sig.stop_loss))
        obstacles=[v for _,v in (highs if sg==1 else lows) if sg*(v-entry)>0]
        if not single and trigger=="BREAKOUT" and obstacles and min(sg*(v-entry) for v in obstacles)<1.22*risk:
            return wait("STRUCTURAL_ROOM_BLOCK")
        reason=f"{VERSION}|{trigger}|{rg}|SCORE={score}/{threshold}|ROC={r:.3f}|RVOL={rv if rv is not None else 'N/A'}|SL=15M_SWING"
        sig=replace(sig,trigger="MA_CROSS|V3.1B|ENGINE_TP2",reason=reason,q_1h=float(score),adx_1h=a,chop_1h=ch)
        s.update(selected="MA_CROSS",arbitration="V31B_"+trigger,order_type="MARKET")
        return sig,s


