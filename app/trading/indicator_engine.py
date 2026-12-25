"""Adaptive SMC MTF V8.3 indicator engine.

Pipeline (closed candles only):
  1H  Trend direction (WMA10/20 + RSI14/SMARSI14)
  15M Context quality (EMA20 + market structure + ADX14)
  5M  SMC/ICT entry (liquidity sweep, IFVG, BOS and pullback)
  
  

KDJ is intentionally a veto only.  It is not another hard trigger.  This keeps
V7.3 selective without returning to the over-filtered behaviour of older bots.
"""
from __future__ import annotations
from typing import Any, Dict, List
import math

ENGINE_SCHEMA = "adaptive-smc-mtf-v2"
NO_CHASE_ATR5 = 0.50
BOS_ARM_BARS = 8
RUNNER_ATR5_BUFFER = 0.12
QUALITY_MIN = 65.0


def _v(c: Any, name: str, idx: int) -> float:
    v = getattr(c, name, None)
    if v is None and isinstance(c, dict): v = c.get(name)
    if v is None and isinstance(c, (list, tuple)) and len(c) > idx: v = c[idx]
    return float(v or 0.0)


def _ts(c: Any):
    v = getattr(c, "timestamp", None)
    if v is None and isinstance(c, dict): v = c.get("timestamp")
    if v is None and isinstance(c, (list, tuple)) and c: v = c[0]
    return str(v or "0")


def _series(c, name, idx): return [_v(x, name, idx) for x in c]


def ema(values: List[float], length: int) -> List[float]:
    if not values: return []
    a = 2.0 / (length + 1.0); out = [float(values[0])]
    for v in values[1:]: out.append(a * float(v) + (1-a) * out[-1])
    return out


def _sma(values, length):
    if not values: return []
    length=max(1,int(length)); out=[]
    for i in range(len(values)):
        w=values[max(0,i-length+1):i+1]; out.append(sum(w)/len(w))
    return out


def _wma(values, length):
    if not values: return []
    length=max(1,int(length)); out=[float(values[0])]*len(values); ws=list(range(1,length+1)); d=float(sum(ws))
    for i in range(length-1,len(values)):
        out[i]=sum(float(v)*w for v,w in zip(values[i-length+1:i+1],ws))/d
    if length>1:
        seed=out[length-1] if len(out)>=length else float(values[-1])
        for i in range(min(length-1,len(out))): out[i]=seed
    return out


def _hma(values,length):
    if not values:return []
    wh=_wma(values,max(2,length//2)); wf=_wma(values,length)
    return _wma([2*a-b for a,b in zip(wh,wf)],max(2,int(round(math.sqrt(length)))))


def _rma(values,length):
    if not values:return []
    a=1.0/max(length,1); out=[float(values[0])]
    for v in values[1:]:out.append(a*float(v)+(1-a)*out[-1])
    return out


def _atr(candles,length=14):
    h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    if not c:return [],0.0
    tr=[max(h[0]-l[0],0.0)]
    for i in range(1,len(c)):tr.append(max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1])))
    a=_rma(tr,length); return a,max(a[-1],c[-1]*0.00005)


def _rsi(c,length=14):
    if not c:return []
    g=[0.0]; d=[0.0]
    for i in range(1,len(c)):
        x=c[i]-c[i-1]; g.append(max(x,0)); d.append(max(-x,0))
    ag=_rma(g,length); ad=_rma(d,length); out=[]
    for x,y in zip(ag,ad): out.append(100.0 if y<=1e-12 and x>0 else 50.0 if y<=1e-12 else 100-100/(1+x/y))
    return out


def _macd_hist(c):
    if not c:return []
    e12=ema(c,12); e26=ema(c,26); mac=[a-b for a,b in zip(e12,e26)]; sig=ema(mac,9)
    return [a-b for a,b in zip(mac,sig)]


def _adx(candles,length=14):
    h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    if len(c)<2:return []
    tr=[max(h[0]-l[0],0.0)]; pdm=[0.0]; mdm=[0.0]
    for i in range(1,len(c)):
        up=h[i]-h[i-1]; dn=l[i-1]-l[i]
        pdm.append(up if up>dn and up>0 else 0.0); mdm.append(dn if dn>up and dn>0 else 0.0)
        tr.append(max(h[i]-l[i],abs(h[i]-c[i-1]),abs(l[i]-c[i-1])))
    atr=_rma(tr,length); p=_rma(pdm,length); m=_rma(mdm,length); dx=[]
    for a,x,y in zip(atr,p,m):
        pdi=100*x/max(a,1e-12); mdi=100*y/max(a,1e-12); dx.append(100*abs(pdi-mdi)/max(pdi+mdi,1e-12))
    return _rma(dx,length)


def _bollinger(c,length=20,mult=2.0):
    mid=_sma(c,length); upper=[]; lower=[]; width=[]
    for i,v in enumerate(c):
        w=c[max(0,i-length+1):i+1]; mean=mid[i]; sd=math.sqrt(sum((x-mean)**2 for x in w)/max(len(w),1))
        u=mean+mult*sd; lo=mean-mult*sd; upper.append(u); lower.append(lo); width.append((u-lo)/max(abs(mean),1e-12))
    return mid,upper,lower,width


def _kdj(candles,length=9):
    h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    k=50.0; d=50.0; out=[]
    for i,px in enumerate(c):
        hi=max(h[max(0,i-length+1):i+1]); lo=min(l[max(0,i-length+1):i+1]); rsv=50.0 if hi<=lo else 100*(px-lo)/(hi-lo)
        k=(2*k+rsv)/3; d=(2*d+k)/3; j=3*k-2*d; out.append((k,d,j))
    return out


def _pivots(values,kind,left=2,right=2):
    out=[]
    for i in range(left,len(values)-right):
        w=values[i-left:i+right+1]; v=values[i]
        if kind=="high" and v==max(w) and w.count(v)==1:out.append((i,v))
        if kind=="low" and v==min(w) and w.count(v)==1:out.append((i,v))
    return out


def _trend_1h(candles):
    """Closed-candle 1H bias: WMA10/20 alignment, close vs WMA10, RSI14 vs SMARSI14."""
    c=_series(candles,"close",4)
    if len(c)<35:return {"bias":"NEUTRAL","score":0.0}
    w10=_wma(c,10); w20=_wma(c,20); r=_rsi(c,14); rs=_sma(r,14)
    long_ok=w10[-1]>w20[-1] and c[-1]>w10[-1] and r[-1]>rs[-1]
    short_ok=w10[-1]<w20[-1] and c[-1]<w10[-1] and r[-1]<rs[-1]
    bias="LONG" if long_ok else "SHORT" if short_ok else "NEUTRAL"
    spread=abs(w10[-1]-w20[-1])/max(abs(c[-1]),1e-12)*10000.0
    rsi_edge=abs(r[-1]-rs[-1])
    score=min(100.0,60.0+min(spread,20.0)+min(rsi_edge,20.0)) if bias!="NEUTRAL" else 40.0
    return {"bias":bias,"score":score,"close":c[-1],"wma10":w10[-1],"wma20":w20[-1],
            "rsi14":r[-1],"smarsi14":rs[-1],"long_ok":long_ok,"short_ok":short_ok}

def _entry_cross_5m(candles):
    """M5 entry trigger: fresh EMA8/13 cross on the latest closed candle."""
    c=_series(candles,"close",4)
    if len(c)<35:
        return {"long_cross":False,"short_cross":False,"ema8":0.0,"ema13":0.0,"reason":"WARMUP"}
    e8=ema(c,8); e13=ema(c,13)
    long_cross=e8[-2]<=e13[-2] and e8[-1]>e13[-1]
    short_cross=e8[-2]>=e13[-2] and e8[-1]<e13[-1]
    return {"long_cross":long_cross,"short_cross":short_cross,
            "ema8":float(e8[-1]),"ema13":float(e13[-1]),
            "ema8_prev":float(e8[-2]),"ema13_prev":float(e13[-2]),
            "reason":"CROSS_UP" if long_cross else "CROSS_DOWN" if short_cross else "NO_CROSS"}


def _structure_15m(candles):
    h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    ph=_pivots(h,"high"); pl=_pivots(l,"low")
    if len(ph)<2 or len(pl)<2:return {"state":"UNKNOWN","bias":"NEUTRAL","allow_long":False,"allow_short":False}
    h1,h2=ph[-2][1],ph[-1][1]; l1,l2=pl[-2][1],pl[-1][1]
    if h2>h1 and l2>l1:state,bias="HH/HL","LONG"
    elif h2<h1 and l2<l1:state,bias="LH/LL","SHORT"
    else:state,bias="TRANSITION","NEUTRAL"
    bos_up=c[-1]>h2; bos_down=c[-1]<l2; cu=bias=="SHORT" and bos_up; cd=bias=="LONG" and bos_down
    # A confirmed break of the latest swing is actionable during transition too.
    return {"state":state,"bias":bias,"last_swing_high":h2,"last_swing_low":l2,"bos_up":bos_up,"bos_down":bos_down,"choch_up":cu,"choch_down":cd,"allow_long":bias=="LONG" or bos_up,"allow_short":bias=="SHORT" or bos_down}


def _context_15m(candles, structure):
    """15M context: EMA20 + market structure + ADX14 strength (never a direction gate)."""
    c=_series(candles,"close",4)
    if len(c)<35:
        return {"state":"WARMUP","adx14":0.0,"adx_rising":False,"ema20":0.0,
                "ema_side":"UNKNOWN","structure":structure.get("state","UNKNOWN"),
                "structure_bias":structure.get("bias","NEUTRAL"),"quality_adjustment":0.0}
    e20=ema(c,20)
    adx=_adx(candles,14)
    now=float(adx[-1]) if adx else 0.0
    rising=len(adx)>=3 and adx[-1]>adx[-2]>adx[-3]
    if now>=25.0 or (now>=20.0 and rising):
        state="STRONG"
        adjustment=5.0
    elif now<15.0:
        state="WEAK"
        adjustment=-5.0
    elif now<20.0:
        state="BUILDING"
        adjustment=0.0
    else:
        state="MODERATE"
        adjustment=0.0
    return {"state":state,"adx14":now,"adx14_prev":float(adx[-2]) if len(adx)>=2 else now,
            "adx_rising":rising,"ema20":float(e20[-1]),
            "ema_side":"ABOVE" if c[-1]>e20[-1] else "BELOW" if c[-1]<e20[-1] else "AT",
            "structure":structure.get("state","UNKNOWN"),
            "structure_bias":structure.get("bias","NEUTRAL"),
            "quality_adjustment":adjustment}


def _apply_m15_context(quality, context, direction):
    """Use M15 ADX, structure and EMA20 as a directional quality modifier, not a hard gate."""
    out=dict(quality)
    parts=dict(out.get("parts") or {})
    base=float(out.get("score",0.0))
    adjustment=float(context.get("quality_adjustment",0.0))
    structure_bias=context.get("structure_bias","NEUTRAL")
    ema_side=context.get("ema_side","UNKNOWN")
    if structure_bias==direction:
        adjustment+=5.0
    elif structure_bias in ("LONG","SHORT"):
        adjustment-=5.0
    if (direction=="LONG" and ema_side=="ABOVE") or (direction=="SHORT" and ema_side=="BELOW"):
        adjustment+=3.0
    elif (direction=="LONG" and ema_side=="BELOW") or (direction=="SHORT" and ema_side=="ABOVE"):
        adjustment-=3.0
    adjustment=max(-13.0,min(13.0,adjustment))
    out["base_score"]=base
    out["m15_context_adjustment"]=adjustment
    parts["m15_context"]=adjustment
    out["parts"]=parts
    out["score"]=max(0.0,min(100.0,base+adjustment))
    out["pass"]=out["score"]>=QUALITY_MIN and not bool(out.get("veto"))
    return out


def _amd_5m(candles):
    o=_series(candles,"open",1); h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    if len(c)<40:return {"phase":"WAIT","long_ready":False,"short_ready":False}
    _,atr=_atr(candles); a0,a1=len(c)-26,len(c)-7; hi=max(h[a0:a1]); lo=min(l[a0:a1]); width=hi-lo
    ok=width<=max(4*atr,c[-1]*0.018); tol=.05*atr; li=si=None
    for i in range(a1,len(c)):
        if l[i]<lo-tol and c[i]>lo:li=i
        if h[i]>hi+tol and c[i]<hi:si=i
    lr=sr=False
    if ok and li is not None and li<len(c)-1:
        lr=any(c[i]>h[li] or (c[i]>o[i] and c[i]-o[i]>=.55*atr and c[i]>(hi+lo)/2) for i in range(li+1,len(c)))
    if ok and si is not None and si<len(c)-1:
        sr=any(c[i]<l[si] or (c[i]<o[i] and o[i]-c[i]>=.55*atr and c[i]<(hi+lo)/2) for i in range(si+1,len(c)))
    phase="DISTRIBUTION_LONG" if lr and not sr else "DISTRIBUTION_SHORT" if sr and not lr else "MANIPULATION" if li is not None or si is not None else "ACCUMULATION" if ok else "WAIT"
    long_id=f"L:{_ts(candles[li])}:{hi:.8g}:{lo:.8g}" if li is not None else ""
    short_id=f"S:{_ts(candles[si])}:{hi:.8g}:{lo:.8g}" if si is not None else ""
    return {"phase":phase,"long_ready":lr,"short_ready":sr,"accumulation_ok":ok,"range_high":hi,"range_low":lo,"manipulation_low":min(l[a1:]),"manipulation_high":max(h[a1:]),"atr":atr,"long_cycle_id":long_id,"short_cycle_id":short_id}


def _ifvg_5m(candles,direction):
    o=_series(candles,"open",1); h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    if len(c)<50:return {"valid":False,"direction":direction}
    _,atr=_atr(candles); tol=.12*atr; candidates=[]
    for i in range(max(2,len(c)-70),len(c)-3):
        if direction=="LONG":
            if h[i]>=l[i-2]:continue
            zl,zh=h[i],l[i-2]; inv=next((j for j in range(i+1,len(c)) if c[j]>zh),None)
            if inv is None or inv>=len(c)-1:continue
            # Fresh bullish rejection: trade back into the zone, then close above it.
            rs=[j for j in range(max(inv+1,len(c)-8),len(c))
                if l[j]<=zh+tol and c[j]>zh and c[j]>o[j]]
            if not rs:continue
            j=rs[0]
        else:
            if l[i]<=h[i-2]:continue
            zl,zh=h[i-2],l[i]; inv=next((j for j in range(i+1,len(c)) if c[j]<zl),None)
            if inv is None or inv>=len(c)-1:continue
            # Fresh bearish rejection: trade back into the zone, then close below it.
            rs=[j for j in range(max(inv+1,len(c)-8),len(c))
                if h[j]>=zl-tol and c[j]<zl and c[j]<o[j]]
            if not rs:continue
            j=rs[0]
        candidates.append({"valid":True,"direction":direction,"zone_low":zl,"zone_high":zh,"fvg_index":i,"invert_index":inv,"retest_index":j,"age":len(c)-1-j,"atr":atr})
    return candidates[-1] if candidates else {"valid":False,"direction":direction,"atr":atr}


def _micro_confirm(candles,direction,ifvg):
    if not ifvg.get("valid"):return {"confirmed":False,"armed":False,"entry_ready":False,"direction":direction,"reason":"NO_IFVG"}
    h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4); _,atr=_atr(candles)
    ret=int(ifvg.get("retest_index",len(c)-1)); start=max(3,ret-12)
    ph=[p for p in _pivots(h,"high",1,1) if start<=p[0]<ret]; pl=[p for p in _pivots(l,"low",1,1) if start<=p[0]<ret]
    if direction=="LONG":
        if not ph:return {"confirmed":False,"armed":False,"entry_ready":False,"direction":direction,"reason":"NO_MICRO_HIGH"}
        level=ph[-1][1]; breaks=[i for i in range(ret+1,len(c)) if c[i]>level]
        if not breaks:return {"confirmed":False,"armed":False,"entry_ready":False,"direction":direction,"reason":"WAIT_BOS_UP","level":level}
        bi=breaks[0]; swing=min(l[max(start,ret-2):bi+1]); age=len(c)-1-bi; armed=age<=BOS_ARM_BARS
        distance=max(0.0,c[-1]-float(ifvg["zone_high"])); near=distance<=NO_CHASE_ATR5*atr
        retest_now=l[-1]<=float(ifvg["zone_high"])+NO_CHASE_ATR5*atr and c[-1]>=float(ifvg["zone_low"])
    else:
        if not pl:return {"confirmed":False,"armed":False,"entry_ready":False,"direction":direction,"reason":"NO_MICRO_LOW"}
        level=pl[-1][1]; breaks=[i for i in range(ret+1,len(c)) if c[i]<level]
        if not breaks:return {"confirmed":False,"armed":False,"entry_ready":False,"direction":direction,"reason":"WAIT_BOS_DOWN","level":level}
        bi=breaks[0]; swing=max(h[max(start,ret-2):bi+1]); age=len(c)-1-bi; armed=age<=BOS_ARM_BARS
        distance=max(0.0,float(ifvg["zone_low"])-c[-1]); near=distance<=NO_CHASE_ATR5*atr
        retest_now=h[-1]>=float(ifvg["zone_low"])-NO_CHASE_ATR5*atr and c[-1]<=float(ifvg["zone_high"])
    ready=armed and near and retest_now; reason="PULLBACK_READY" if ready else "WAIT_PULLBACK" if armed else "BOS_STALE"
    return {"confirmed":True,"armed":armed,"entry_ready":ready,"direction":direction,"reason":reason,"level":level,"break_index":bi,"break_age":age,"swing":swing,"distance_atr":distance/max(atr,1e-12)}



def _sweep_5m(candles,direction):
    """Detect a recent liquidity sweep and reclaim; returns the swept level and bar."""
    h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    if len(c)<35:return {"valid":False,"reason":"WARMUP"}
    _,atr=_atr(candles); start=max(5,len(c)-18); found=None
    for i in range(start,len(c)):
        left=max(0,i-12)
        if direction=="LONG":
            level=min(l[left:i]) if i>left else l[i]
            if l[i]<level-0.03*atr and c[i]>level:
                found={"valid":True,"level":level,"extreme":l[i],"index":i,"age":len(c)-1-i,"atr":atr}
        else:
            level=max(h[left:i]) if i>left else h[i]
            if h[i]>level+0.03*atr and c[i]<level:
                found={"valid":True,"level":level,"extreme":h[i],"index":i,"age":len(c)-1-i,"atr":atr}
    return found or {"valid":False,"reason":"NO_LIQUIDITY_SWEEP","atr":atr}


def _mss_displacement_5m(candles,direction):
    """Micro CHOCH/BOS with displacement; a recent MSS can arm a retest entry."""
    o=_series(candles,"open",1); h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    if len(c)<35:return {"valid":False,"reason":"WARMUP"}
    _,atr=_atr(candles); ph=_pivots(h,"high",1,1); pl=_pivots(l,"low",1,1)
    start=max(0,len(c)-14)
    if direction=="LONG":
        levels=[p for p in ph if p[0]>=start-12 and p[0]<len(c)-1]
        if not levels:return {"valid":False,"reason":"NO_MICRO_HIGH"}
        level=levels[-1][1]
        breaks=[i for i in range(max(levels[-1][0]+1,start),len(c)) if c[i]>level]
        if not breaks:return {"valid":False,"reason":"WAIT_CHOCH_BOS","level":level}
        bi=breaks[-1]; body=c[bi]-o[bi]; displacement=body>=0.45*atr and c[bi]>h[bi-1]
        kind="CHOCH" if len([p for p in ph if p[0]<bi])>=1 else "BOS"
    else:
        levels=[p for p in pl if p[0]>=start-12 and p[0]<len(c)-1]
        if not levels:return {"valid":False,"reason":"NO_MICRO_LOW"}
        level=levels[-1][1]
        breaks=[i for i in range(max(levels[-1][0]+1,start),len(c)) if c[i]<level]
        if not breaks:return {"valid":False,"reason":"WAIT_CHOCH_BOS","level":level}
        bi=breaks[-1]; body=o[bi]-c[bi]; displacement=body>=0.45*atr and c[bi]<l[bi-1]
        kind="CHOCH" if len([p for p in pl if p[0]<bi])>=1 else "BOS"
    age=len(c)-1-bi
    return {"valid":True,"level":level,"index":bi,"age":age,"kind":kind,
            "displacement":bool(displacement),"armed":age<=BOS_ARM_BARS,
            "reason":"MSS_DISPLACEMENT" if displacement else "MSS_NO_DISPLACEMENT","atr":atr}


def _entry_zone_5m(candles,direction,ifvg):
    """OB OR FVG OR IFVG are alternative zones; require fresh retest/rejection."""
    o=_series(candles,"open",1); h=_series(candles,"high",2); l=_series(candles,"low",3); c=_series(candles,"close",4)
    if len(c)<35:return {"valid":False,"reason":"WARMUP"}
    _,atr=_atr(candles); zones=[]
    if ifvg.get("valid"):
        zones.append({"type":"IFVG","low":float(ifvg["zone_low"]),"high":float(ifvg["zone_high"]),"index":int(ifvg.get("fvg_index",0)),"valid_from":int(ifvg.get("invert_index",ifvg.get("fvg_index",0)))})
    # Find the latest unmitigated three-candle FVG.
    for i in range(max(2,len(c)-24),len(c)-2):
        if direction=="LONG" and l[i]>h[i-2]:
            zl,zh=h[i-2],l[i]
            if not any(l[j]<=zl for j in range(i+1,len(c)-1)):
                zones.append({"type":"FVG","low":zl,"high":zh,"index":i})
        elif direction=="SHORT" and h[i]<l[i-2]:
            zl,zh=h[i],l[i-2]
            if not any(h[j]>=zh for j in range(i+1,len(c)-1)):
                zones.append({"type":"FVG","low":zl,"high":zh,"index":i})
    # Order block: last opposite candle before a displacement candle.
    for i in range(max(3,len(c)-12),len(c)-1):
        body=abs(c[i]-o[i])
        if body<0.45*atr:continue
        if direction=="LONG" and c[i]>o[i]:
            candidates=[j for j in range(max(0,i-5),i) if c[j]<o[j]]
            if candidates:
                j=candidates[-1]; zones.append({"type":"OB","low":l[j],"high":o[j],"index":j,"valid_from":i})
        if direction=="SHORT" and c[i]<o[i]:
            candidates=[j for j in range(max(0,i-5),i) if c[j]>o[j]]
            if candidates:
                j=candidates[-1]; zones.append({"type":"OB","low":o[j],"high":h[j],"index":j,"valid_from":i})
    for z in sorted(zones,key=lambda x:x["index"],reverse=True):
        if z["index"]>=len(c)-1:continue
        low,high=float(z["low"]),float(z["high"]); tol=0.12*atr
        if direction=="LONG":
            touched=l[-1]<=high+tol and h[-1]>=low
            rejected=c[-1]>high and c[-1]>o[-1]
        else:
            touched=h[-1]>=low-tol and l[-1]<=high
            rejected=c[-1]<low and c[-1]<o[-1]
        if touched and rejected:
            # V9.2 metadata only; V9.1 signal decisions are unchanged.
            valid_from=int(z.get("valid_from",z["index"]))
            prior=range(valid_from+1,len(c)-1)
            invalid=any(c[j]<low for j in prior) if direction=="LONG" else any(c[j]>high for j in prior)
            return {"valid":True,"type":z["type"],"zone_low":low,"zone_high":high,
                    "index":z["index"],"age":len(c)-1-z["index"],"retest":True,"rejection":True,"v92_fresh":not invalid,"v92_age":len(c)-1-valid_from}
    return {"valid":False,"reason":"NO_FRESH_ZONE_REJECTION","zones_found":len(zones)}


def _m15_direction_ok(structure,direction):
    return bool(structure.get("allow_long")) if direction=="LONG" else bool(structure.get("allow_short"))

def _momentum_quality(c5m,direction):
    c5=_series(c5m,"close",4)
    r5=_rsi(c5); rs5=_sma(r5,14)
    mh=_macd_hist(c5); adx=_adx(c5m); mid,up,lo,bw=_bollinger(c5); kdj=_kdj(c5m)
    long=direction=="LONG"; score=0.0; parts={}

    # RSI/SMA = 35 points, evaluated exclusively on closed M5 candles.
    rsi_ok=(r5[-1]>rs5[-1] and r5[-1]<70) if long else (r5[-1]<rs5[-1] and r5[-1]>30)
    rsi_soft=(r5[-1]>r5[-2]) if long else (r5[-1]<r5[-2])
    rsi_points=35.0 if rsi_ok else 25.0 if rsi_soft else 0.0
    score+=rsi_points; parts["rsi_sma"]=rsi_points

    # MACD histogram slope = 25 points.
    macd_ok=(mh[-1]>mh[-2] and mh[-2]>=mh[-3]) if long else (mh[-1]<mh[-2] and mh[-2]<=mh[-3])
    macd_soft=(mh[-1]>mh[-2]) if long else (mh[-1]<mh[-2])
    macd_points=25.0 if macd_ok else 15.0 if macd_soft else 0.0; score+=macd_points; parts["macd_hist"]=macd_points

    # ADX = 20 points: trending or clearly rising is enough.
    adx_now=adx[-1] if adx else 0.0; adx_rising=len(adx)>=3 and adx[-1]>adx[-2]>adx[-3]
    adx_points=20.0 if adx_now>=18 else 12.0 if adx_rising else 0.0; score+=adx_points; parts["adx"]=adx_points

    # Bollinger = 20 points: avoid extreme chase and dead compression.
    width_ok=bw[-1]>=0.003
    bb_ok=(c5[-1]<=up[-1] and c5[-1]>=mid[-1]-0.35*(mid[-1]-lo[-1])) if long else (c5[-1]>=lo[-1] and c5[-1]<=mid[-1]+0.35*(up[-1]-mid[-1]))
    bb_points=20.0 if width_ok and bb_ok else 10.0 if width_ok else 0.0; score+=bb_points; parts["bollinger"]=bb_points

    k,d,j=kdj[-1] if kdj else (50.0,50.0,50.0)
    veto=(long and k>90 and j>100) or ((not long) and k<10 and j<0)
    return {"score":score,"pass":score>=QUALITY_MIN and not veto,"veto":veto,"parts":parts,
            "rsi5":r5[-1],"rsi5_sma":rs5[-1],"macd_hist":mh[-1],"macd_hist_prev":mh[-2],
            "adx":adx_now,"bb_width":bw[-1],"bb_mid":mid[-1],"bb_upper":up[-1],
            "bb_lower":lo[-1],"kdj_k":k,"kdj_d":d,"kdj_j":j}


def _runner_trails(c5m, atr5):
    h=_series(c5m,"high",2); l=_series(c5m,"low",3); ph=_pivots(h,"high",1,1); pl=_pivots(l,"low",1,1)
    return ((pl[-1][1]-RUNNER_ATR5_BUFFER*atr5) if pl else 0.0,
            (ph[-1][1]+RUNNER_ATR5_BUFFER*atr5) if ph else 0.0)


def compute(c5m,c15m=None,c1h=None):
    """Hybrid SMC + ICT signals using closed 1H, 15M and 5M candles only."""
    if c15m is None or c1h is None:return {}
    if len(c5m)<70 or len(c15m)<50 or len(c1h)<60:return {}

    trend=_trend_1h(c1h)
    structure=_structure_15m(c15m)
    context15=_context_15m(c15m,structure)
    amd=_amd_5m(c5m)  # Context/bonus only; not a mandatory sequence.
    il=_ifvg_5m(c5m,"LONG"); is_=_ifvg_5m(c5m,"SHORT")
    sweep_l=_sweep_5m(c5m,"LONG"); sweep_s=_sweep_5m(c5m,"SHORT")
    mss_l=_mss_displacement_5m(c5m,"LONG"); mss_s=_mss_displacement_5m(c5m,"SHORT")
    zone_l=_entry_zone_5m(c5m,"LONG",il); zone_s=_entry_zone_5m(c5m,"SHORT",is_)
    ml=_micro_confirm(c5m,"LONG",il); ms1=_micro_confirm(c5m,"SHORT",is_)
    ql=_apply_m15_context(_momentum_quality(c5m,"LONG"),context15,"LONG")
    qs=_apply_m15_context(_momentum_quality(c5m,"SHORT"),context15,"SHORT")

    c5=_series(c5m,"close",4); o5=_series(c5m,"open",1); h5=_series(c5m,"high",2); l5=_series(c5m,"low",3); v5=_series(c5m,"volume",5)
    c15=_series(c15m,"close",4); e15=ema(c15,20)
    _,a5=_atr(c5m); rtl,rts=_runner_trails(c5m,a5)
    m15_long=_m15_direction_ok(structure,"LONG"); m15_short=_m15_direction_ok(structure,"SHORT")

    # Liquidity sweep is the primary SMC trigger. MSS + displacement is an
    # alternative early ICT trigger; CHOCH/BOS need not occur in a rigid sequence.
    long_trigger=bool(sweep_l.get("valid") or (mss_l.get("valid") and mss_l.get("displacement")))
    short_trigger=bool(sweep_s.get("valid") or (mss_s.get("valid") and mss_s.get("displacement")))
    long_base=(trend.get("bias")=="LONG" and m15_long and long_trigger and zone_l.get("valid"))
    short_base=(trend.get("bias")=="SHORT" and m15_short and short_trigger and zone_s.get("valid"))
    long_sig=bool(long_base and ql.get("pass")); short_sig=bool(short_base and qs.get("pass"))
    d="LONG" if long_sig else "SHORT" if short_sig else "NONE"
    chosen=zone_l if d=="LONG" else zone_s if d=="SHORT" else {}
    micro=ml if d=="LONG" else ms1 if d=="SHORT" else {}
    quality=ql if d=="LONG" else qs if d=="SHORT" else {}
    sl=0.0
    ph5=_pivots(h5,"high",2,2); pl5=_pivots(l5,"low",2,2)
    recent_ph=[p for p in ph5 if p[0]>=len(c5)-20]
    recent_pl=[p for p in pl5 if p[0]>=len(c5)-20]
    swing_low=recent_pl[-1][1] if recent_pl else min(l5[-20:])
    swing_high=recent_ph[-1][1] if recent_ph else max(h5[-20:])
    if d=="LONG":
        anchor=float(sweep_l.get("extreme",swing_low)); sl=min(float(swing_low),anchor)-.15*a5
    elif d=="SHORT":
        anchor=float(sweep_s.get("extreme",swing_high)); sl=max(float(swing_high),anchor)+.15*a5

    long_blockers=[]; short_blockers=[]
    if trend.get("bias")!="LONG":long_blockers.append("1H_"+str(trend.get("bias","NEUTRAL")))
    if not m15_long:long_blockers.append("M15_STRUCTURE_NOT_LONG")
    if not long_trigger:long_blockers.append("M5_WAIT_SWEEP_OR_MSS_DISPLACEMENT")
    if not zone_l.get("valid"):long_blockers.append("M5_WAIT_OB_FVG_IFVG_RETEST_REJECTION")
    if not ql.get("pass"):long_blockers.append("KDJ_VETO_LONG" if ql.get("veto") else f"QUALITY_{ql.get('score',0):.0f}")
    if trend.get("bias")!="SHORT":short_blockers.append("1H_"+str(trend.get("bias","NEUTRAL")))
    if not m15_short:short_blockers.append("M15_STRUCTURE_NOT_SHORT")
    if not short_trigger:short_blockers.append("M5_WAIT_SWEEP_OR_MSS_DISPLACEMENT")
    if not zone_s.get("valid"):short_blockers.append("M5_WAIT_OB_FVG_IFVG_RETEST_REJECTION")
    if not qs.get("pass"):short_blockers.append("KDJ_VETO_SHORT" if qs.get("veto") else f"QUALITY_{qs.get('score',0):.0f}")

    cycle=_ts(c5m[int((sweep_l if d=="LONG" else sweep_s if d=="SHORT" else {}).get("index",len(c5m)-1))]) if d!="NONE" else ""
    trigger=(f"1H WMA10/20+RSI/SMARSI {trend['bias']} → M15 {structure.get('state')} → "
             f"M5 SWEEP/MSS+DISPLACEMENT → {chosen.get('type','ZONE')} RETEST+REJECTION → "
             f"QUALITY={quality.get('score',0):.0f} {d}") if d!="NONE" else ""
    return {"schema":ENGINE_SCHEMA,"v92_m15_ts":_ts(c15m[-1]),"v92_micro_long":c5[-1]>max(h5[-3:-1]),"v92_micro_short":c5[-1]<min(l5[-3:-1]),"v92_event_long":_ts(c5m[int(sweep_l.get("index",mss_l.get("index",len(c5)-1)))]),"v92_event_short":_ts(c5m[int(sweep_s.get("index",mss_s.get("index",len(c5)-1)))]),"timeframe":"5M_SMC_ICT_ENTRY_V10","open":o5[-1],"high":h5[-1],"low":l5[-1],
            "close":c5[-1],"volume":v5[-1],"atr5":a5,"m15_close":c15[-1],"m15_ema20":e15[-1],
            "entry_cross":{"long_cross":False,"short_cross":False,"reason":"SMC_ICT"},
            "entry_ema8":0.0,"entry_ema13":0.0,"m15_context":context15,
            "m15_adx14":float(context15.get("adx14",0.0)),"m15_adx_rising":bool(context15.get("adx_rising",False)),
            "m15_context_state":str(context15.get("state","WARMUP")),
            "trend_bias":trend.get("bias","NEUTRAL"),"trend_score":float(trend.get("score",0)),
            "trend":trend,"tss_bias":trend.get("bias","NEUTRAL"),"tss_score":float(trend.get("score",0)),
            "structure":structure.get("state","UNKNOWN"),"structure_bias":structure.get("bias","NEUTRAL"),
            "m15":structure,"amd_timeframe":"5M","amd_phase":amd.get("phase","WAIT"),"amd":amd,
            "amd_cycle_id":cycle,"ifvg_long":il,"ifvg_short":is_,"micro_long":ml,"micro_short":ms1,
            "sweep_long":sweep_l,"sweep_short":sweep_s,"mss_long":mss_l,"mss_short":mss_s,
            "zone_long":zone_l,"zone_short":zone_s,
            "quality_long":ql,"quality_short":qs,"quality_score":float(quality.get("score",0) or 0),
            "quality_pass":bool(quality.get("pass")),"quality_veto":bool(quality.get("veto")),
            "micro_confirmed":bool(micro.get("confirmed")),"micro_armed":bool(micro.get("armed")),
            "pullback_ready":bool(chosen.get("valid")),"micro_level":float(micro.get("level",0) or 0),
            "micro_swing":float(micro.get("swing",0) or 0),"ifvg_valid":bool(chosen.get("valid")),
            "ifvg_low":float(chosen.get("zone_low",0) or 0),"ifvg_high":float(chosen.get("zone_high",0) or 0),
            "manipulation_low":float(amd.get("manipulation_low",0) or 0),
            "manipulation_high":float(amd.get("manipulation_high",0) or 0),
            "runner_trail_long":rtl,"runner_trail_short":rts,
            "entry_swing_low":float(swing_low),"entry_swing_high":float(swing_high),
            "runner_momentum_long":bool(ql.get("base_score",ql.get("score",0))>=65 and not ql.get("veto")),
            "runner_momentum_short":bool(qs.get("base_score",qs.get("score",0))>=65 and not qs.get("veto")),
            "sl":sl,"long_signal":long_sig,"short_signal":short_sig,"direction":d,"trigger":trigger,
            "blockers_long":long_blockers,"blockers_short":short_blockers,
            "ifvg_valid_long":bool(il.get("valid")),"ifvg_valid_short":bool(is_.get("valid")),
            "runner_exit_long":bool(structure.get("choch_down")),
            "runner_exit_short":bool(structure.get("choch_up"))}




class IndicatorEngine:
    def compute(self,c5m,c15m,c1h):return compute(c5m,c15m,c1h)
