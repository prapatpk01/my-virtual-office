"""Sentinel V3, paper only. One equal-size BTC basket, sampled prices."""
import math
from .smart_grid import Grid, BTC, positive, ema, FEE
from .grid_stats import record

TARGET_R = .60
BASKET_R = .15
COST = FEE + .0002  # extra estimated execution cost per side
RULE = "H1 trend or RANGE (RSI4 or EMA21 band) | M5 closed RSI4 turn from >=70 SHORT / <=30 LONG or EMA9/21 cross | pullback/reclaim/retest/BOS/CHoCH/IFVG/double bottom-top/hammer-star | SMC sweep MSS OB FVG supply demand premium discount OTE | 5 equal legs | 1-2 legs net 0.60/0.80R trail from 0.45R | 3-5 net >=0.15R together | risk 0.3% per basket"


def trigger(s, closes):
    side = s["hour"]
    if side not in ("LONG","SHORT","RANGE"):
        return "WAIT_H1"
    if s["atr"]<=0 or s.get("detail")=="VOLATILITY_GUARD":
        return "VOLATILITY_GUARD"
    prev=s.get("prev_rsi",s["rsi"])
    short=prev>=70 and 50<=s["rsi"]<prev
    long=prev<=30 and prev<s["rsi"]<=50
    if side=="RANGE":
        if short:
            return "RANGE_RSI_SHORT"
        if long:
            return "RANGE_RSI_LONG"
        center=s["ema"][1]
        band=max(.002*center,.85*s["atr"])
        if closes[-1]>=center+band and s["rsi"]>=55:
            return "BAND_SHORT"
        if closes[-1]<=center-band and s["rsi"]<=45:
            return "BAND_LONG"
        return "WAIT_BAND_OR_RSI"
    d = 1 if side=="LONG" else -1
    if (long if d==1 else short):
        return "RSI4"
    prev = ema(closes[:-1],9)-ema(closes[:-1],21)
    if d*prev<=0<d*(s["ema"][0]-s["ema"][1]) and d*(s["rsi"]-50)<20:
        return "EMA_CROSS"
    return "WAIT_RSI_OR_EMA"


def evaluate(s,rows):
    from .grid_patterns import detect
    base=trigger(s,[float(r[4]) for r in rows])
    s.update(trigger=base,patterns=[])
    if base in ("WAIT_H1","VOLATILITY_GUARD"):
        return
    c=float(rows[-1][4])
    s["breakout"]=1 if c>max(x[2] for x in rows[-13:-1]) else -1 if c<min(x[3] for x in rows[-13:-1]) else 0
    s["delta"]=c-float(rows[-2][4])
    s["prior_delta"]=float(rows[-2][4])-float(rows[-3][4])
    hits=detect(rows,s)
    s["patterns"]=[name+"_"+side for name,side in hits]
    sides={side for _,side in hits}
    original=entry_side(s)
    if original!="PAUSE":
        sides.add(original)
    if len(sides)>1:
        s["trigger"]="CONFLICT"
    elif original=="PAUSE" and hits:
        s["trigger"]=s["patterns"][0]

    side=entry_side(s)
    if side!="PAUSE":
        d=1 if side=="LONG" else -1
        if (s["breakout"]==-d or d*s["delta"]<=-.8*s["atr"]
                or (d*(s["rsi"]-50)<=-20 and d*s["delta"]<=0)):
            s["trigger"]="WAIT_REVERSAL"


def entry_side(s):
    if s["trigger"] in s.get("patterns",[]):
        side=s["trigger"].rsplit("_",1)[-1]
        if side in ("LONG","SHORT") and s["hour"] in ("RANGE",side):
            return side
    if s["hour"]=="RANGE":
        for direction in ("LONG","SHORT"):
            if s["trigger"] in ("RANGE_RSI_"+direction,"BAND_"+direction):
                return direction
    elif s["hour"] in ("LONG","SHORT") and s["trigger"] in ("RSI4","EMA_CROSS"):
        return s["hour"]
    return "PAUSE"


def leg_values(a,entry,p):
    d,q,stop=a["d"],a["unit"],a["stop"]
    risk=q*(abs(entry-stop)+COST*(entry+stop))
    net=q*(d*(p-entry)-COST*(entry+p))
    tp=((d+COST)*entry+a.get("target",TARGET_R)*risk/q)/(d-COST)
    return net,risk,tp


def mark(b,p):
    a = b["basket"]
    avg = sum(a["fills"])/len(a["fills"])
    qty = a["unit"]*len(a["fills"])
    d = a["d"]
    fees = COST*qty*(avg+p)
    net = d*qty*(p-avg)-fees
    tp = ((d+COST)*avg+BASKET_R*a["risk"]/qty)/(d-COST)
    if len(a["fills"])<=2:
        tp=leg_values(a,a["fills"][-1],p)[2]
    v = dict(entry=avg,level=avg,qty=qty,side="long" if d==1 else "short",
             tp=tp,sl=a["stop"],count=len(a["fills"]))
    b["legs"]={"basket"+str(v["count"]):v}
    b["floating"]=net
    return v,net,fees


def advance(b,s,p,now):
    bar=s["bar"]
    b.update(last=p,sample=now)
    if b.get("basket"):
        a=b["basket"]
        d=a["d"]
        if "ema" in s:
            fast,mid,slow=s["ema"]
            strong=d*(fast-mid)>0 and d*(mid-slow)>0 and d*(s["rsi"]-50)>=10
            a["target"]=.80 if strong else TARGET_R
        v,net,fees=mark(b,p)
        reason=None
        if d*(p-a["stop"])<=0 or net<=-a["risk"]:
            reason="SL"
        elif v["count"]>=3:
            if net+1e-12>=BASKET_R*a["risk"]:
                reason="TP"
        else:
            winners=[]
            peaks=a.setdefault("peaks",[0.]*v["count"])
            for i,entry in enumerate(a["fills"]):
                gain,risk,_=leg_values(a,entry,p)
                peaks[i]=max(peaks[i],gain/risk)
                trailing=peaks[i]>=.45-1e-10 and 0<gain<=risk*(peaks[i]-.15)
                if gain>a.get("target",TARGET_R)*risk+1e-12 or trailing:
                    winners.append((entry,gain))
            if len(winners)==v["count"]:
                reason="TP"
            elif winners:
                entry,gain=winners[0]
                idx=a["fills"].index(entry)
                a.setdefault("times",[None]*len(a["fills"])).pop(idx)
                peaks.pop(idx)
                a["fills"].remove(entry)
                b["cash"]+=gain
                a["realized"]=a.get("realized",0)+gain
                a["costs"]=a.get("costs",0)+a["unit"]*COST*(entry+p)
                a["partials"]=a.get("partials",0)+1
                b["last_partial"]=dict(entry=entry,exit=p,net=gain)
                mark(b,p)
                return "PARTIAL_TP"
        if reason:
            b["cash"]+=net
            net+=a.get("realized",0)
            fees+=a.get("costs",0)
            b["closed"]+=1
            b.setdefault("results",dict(w=0,l=0,flat=0,gains=0.,losses=0.,fees=0.,TP=0,SL=0,STRUCTURE=0))
            b["results"].setdefault("RSI",0)
            record(b,"basket"+str(v["count"]),v,now,reason,p,net,fees)
            b["history"][0].update(opened=a.get("opened"),setup=a.get("setup"),count=v["count"],partials=a.get("partials",0),partial_net=a.get("realized",0))
            b.update(legs={},basket=None,floating=0,used=bar,cooldown=now+3600 if reason=="SL" else 0)
            return "CLOSE_"+reason
        n=len(a["fills"])
        if n<5 and d*(a["fills"][0]-p)>=n*b["step"]:
            if s["hour"] not in ("RANGE",v["side"].upper()) or s.get("detail")=="VOLATILITY_GUARD":
                return "ADD_PAUSED"
            if d*(a["fills"][0]-p)>(n+.25)*b["step"]:
                return "SKIP_GAP"
            if bar<=a.get("last_add",b.get("used",-1)) or s.get("breakout")==-d or s["trigger"]=="CONFLICT":
                return "ADD_PAUSED"
            delta=d*s.get("delta",0)
            if delta<=0 and not (-.25*s["atr"]<delta<0 and abs(delta)<abs(s.get("prior_delta",0))):
                return "WAIT_SLOWDOWN"
            if n>=2 and (delta<=0 or entry_side(s)!=v["side"].upper()):
                return "WAIT_CONFIRM"
            a["last_add"]=bar
            a.setdefault("peaks",[0.]*n).append(0.)
            a.setdefault("times",[None]*n).append(now)
            a["fills"].append(p)
            mark(b,p)
            return "ADD"
        return "HOLD"
    if now<b["cooldown"]:
        return "COOLDOWN"
    if b.get("used")==bar:
        return "WAIT_NEW_BAR"
    if entry_side(s)=="PAUSE":
        return s["trigger"]
    d=1 if entry_side(s)=="LONG" else -1
    step=max(.004*p,.85*s["atr"])
    stop=p-d*5*step
    risk=b["cash"]*.003
    # Budget all five fills at the planned stop including estimated costs.
    worst=sum((5-i)*step+COST*(p-d*i*step+stop) for i in range(5))
    unit=math.floor(min(risk/worst,min(400,b["cash"]*3)/max(p,stop))*10000)/10000
    if unit<.0001 or unit*min(p,stop)<5:
        return "SIZE_BELOW_MINIMUM"
    b.update(used=bar,anchor=p,step=step,basket=dict(version="3.3",d=d,unit=unit,fills=[p],times=[now],opened=now,setup=s["trigger"],stop=stop,risk=risk))
    mark(b,p)
    return "OPEN_"+s["trigger"]


class BasketGrid(Grid):
    def init_book(self):
        if self.conn.paper is not True:
            raise RuntimeError("Basket requires PAPER")
        super().init_book()
        self.book["v2"]=True
        if self.book["legs"] and not self.book.get("basket"):
            raise RuntimeError("unexpected legacy exposure")

    async def refresh(self,now):
        await super().refresh(now)
        s=self.signal
        evaluate(s,self.candles)
        s["regime"]=entry_side(s)

    async def tick(self,now):
        if self.conn.paper is not True:
            raise RuntimeError("PAPER only")
        p=positive((await self.ex.fetch_ticker(BTC))["last"])
        b=self.book
        try:
            await self.refresh(now)
            s=self.signal
        except Exception:
            if not b.get("basket"):
                raise
            s=dict(hour="UNKNOWN",bar=(int(now)//300-1)*300000,rsi=50,trigger="DATA_WAIT")
        b.setdefault("anchor",p)
        b.setdefault("step",s.get("step",0))
        event=advance(b,s,p,now)
        b["entry_reason"]=event
        self.save()
        self.summary=(f"Basket V3.3 BTCUSDT {p:.1f} H1={s['hour']} RSI4={s['rsi']:.1f} signal={s['trigger']} setups={s.get('patterns',[])} {event} "
                      f"closed={b['closed']} cash={b['cash']:.3f}")
        if b.get("basket"):
            k,v=next(iter(b["legs"].items()))
            self.summary+=f" {v['side']} {v['count']}/5 avg={v['entry']:.1f} net~{b['floating']:+.4f} TP={v['tp']:.1f} SL={v['sl']:.1f}"
            if event=="PARTIAL_TP":
                await self.notify(self.summary+f" leg net={b['last_partial']['net']:+.4f}")
            if event.startswith("OPEN") or event=="ADD":
                await self.notify(self.summary)
                await self.entry_alert(v)
        elif event.startswith("CLOSE"):
            await self.notify(self.summary+f" net={b['history'][0]['net']:+.4f}")
        if s.get("trigger")=="DATA_WAIT":
            self.summary+=" DATA_WAIT"
