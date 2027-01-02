"""Sentinel V3, paper only. One equal-size BTC basket, sampled prices."""
import math
from .smart_grid import Grid, BTC, positive, ema, FEE, wt_text
from .grid_stats import record

DEFAULT_MAX_LEGS = 5
SIX_MAX_LEGS = 6
TARGET_R = .45
COST = FEE + .0002  # extra estimated execution cost per side
RULE = "H1 trend or RANGE (RSI4 or EMA21 band) | M5 closed RSI4 >=70 SHORT / <=30 LONG or EMA9/21 cross | pullback/reclaim/retest/BOS/CHoCH/IFVG/double bottom-top/hammer-star | SMC sweep MSS OB FVG supply demand premium discount OTE | 5 equal legs | 1-2 legs net >0.45R each | 3-5 net >0 together | risk 0.3% per basket"


def trigger(s, closes):
    side = s["hour"]
    if side not in ("LONG","SHORT","RANGE"):
        return "WAIT_H1"
    if s["atr"]<=0 or s.get("detail")=="VOLATILITY_GUARD":
        return "VOLATILITY_GUARD"
    if side=="RANGE":
        if s["rsi"]>=70:
            return "RANGE_RSI_SHORT"
        if s["rsi"]<=30:
            return "RANGE_RSI_LONG"
        center=s["ema"][1]
        band=max(.002*center,.85*s["atr"])
        if closes[-1]>=center+band and s["rsi"]>=55:
            return "BAND_SHORT"
        if closes[-1]<=center-band and s["rsi"]<=45:
            return "BAND_LONG"
        return "WAIT_BAND_OR_RSI"
    d = 1 if side=="LONG" else -1
    if d*(s["rsi"]-50)<=-20:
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
    tp=((d+COST)*entry+TARGET_R*risk/q)/(d-COST)
    return net,risk,tp


def mark(b,p):
    a = b["basket"]
    avg = sum(a["fills"])/len(a["fills"])
    qty = a["unit"]*len(a["fills"])
    d = a["d"]
    fees = COST*qty*(avg+p)
    net = d*qty*(p-avg)-fees
    tp = (d+COST)*avg/(d-COST)
    if len(a["fills"])<=2:
        tp=leg_values(a,a["fills"][-1],p)[2]
    v = dict(entry=avg,level=avg,qty=qty,side="long" if d==1 else "short",
             tp=tp,sl=a["stop"],count=len(a["fills"]))
    if "max_legs" in a:
        v["max_legs"]=a["max_legs"]
    b["legs"]={"basket"+str(v["count"]):v}
    b["floating"]=net
    return v,net,fees


def advance(b,s,p,now,*,vwap=None,max_legs=DEFAULT_MAX_LEGS,vwap_min_r=0.,grid_plan=None):
    bar=s["bar"]
    b.update(last=p,sample=now)
    if b.get("basket"):
        a=b["basket"]
        d=a["d"]
        v,net,fees=mark(b,p)
        reason=None
        exit_detail=None
        if d*(p-a["stop"])<=0 or net<=-a["risk"]:
            reason="SL"
            exit_detail="STOP_PRICE" if d*(p-a["stop"])<=0 else "RISK_BUDGET"
        elif v["count"]>=3:
            if net>1e-12:
                reason="TP"
                exit_detail="BASKET_POSITIVE"
        else:
            winners=[]
            for entry in a["fills"]:
                gain,risk,_=leg_values(a,entry,p)
                if gain>TARGET_R*risk+1e-12 or (vwap is not None and d*(p-vwap)>=0 and gain>max(1e-12,vwap_min_r*risk)):
                    winners.append((entry,gain,"LEG_TARGET" if gain>TARGET_R*risk+1e-12 else "VWAP_RETURN"))
            if len(winners)==v["count"]:
                reason="TP"
                exit_detail=winners[0][2] if len({w[2] for w in winners})==1 else "MIXED_TP"
            elif winners:
                entry,gain,exit_detail=winners[0]
                idx=a["fills"].index(entry)
                a.setdefault("times",[None]*len(a["fills"])).pop(idx)
                a["fills"].remove(entry)
                b["cash"]+=gain
                a["realized"]=a.get("realized",0)+gain
                a["costs"]=a.get("costs",0)+a["unit"]*COST*(entry+p)
                a["partials"]=a.get("partials",0)+1
                b["last_partial"]=dict(entry=entry,exit=p,net=gain,exit_detail=exit_detail)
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
            b["history"][0].update(opened=a.get("opened"),setup=a.get("setup"),count=v["count"],partials=a.get("partials",0),partial_net=a.get("realized",0),exit_detail=exit_detail,max_legs=a.get("max_legs",DEFAULT_MAX_LEGS),vwap_min_r=vwap_min_r)
            if a.get("grid_plan"):
                b["history"][0]["grid_plan"]=dict(a["grid_plan"])
            b.update(legs={},basket=None,floating=0,used=bar,cooldown=now+3600 if reason=="SL" else 0)
            return "CLOSE_"+reason
        n=len(a["fills"])
        # Old baskets keep their original five-leg sizing and stop until closed.
        cap=a.get("max_legs",DEFAULT_MAX_LEGS)
        adverse=d*(a["fills"][0]-p)
        at_grid=adverse>=n*b["step"] or (cap==SIX_MAX_LEGS and math.isclose(adverse,n*b["step"],rel_tol=0.,abs_tol=1e-8))
        if n<cap and at_grid:
            if s["hour"] not in ("RANGE",v["side"].upper()) or s.get("detail")=="VOLATILITY_GUARD":
                return "ADD_PAUSED"
            if d*(a["fills"][0]-p)>(n+.25)*b["step"]:
                return "SKIP_GAP"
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
    base_step=grid_plan["base_step"] if grid_plan is not None else max(.004*p,.85*s["atr"])
    # Fit the sixth leg inside the existing planned SL distance (5 original steps),
    # rather than widening risk or sizing six legs using the five-leg budget.
    step=base_step if max_legs==DEFAULT_MAX_LEGS else base_step*DEFAULT_MAX_LEGS/max_legs
    stop=p-d*DEFAULT_MAX_LEGS*base_step
    risk=b["cash"]*.003
    # Budget all intended fills at the planned stop including estimated costs.
    worst=sum((max_legs-i)*step+COST*(p-d*i*step+stop) for i in range(max_legs))
    unit=math.floor(min(risk/worst,min(400,b["cash"]*3)/max(p,stop))*10000)/10000
    if unit<.0001 or unit*min(p,stop)<5:
        return "SIZE_BELOW_MINIMUM"
    b.update(used=bar,anchor=p,step=step,basket=dict(d=d,unit=unit,fills=[p],times=[now],opened=now,setup=s["trigger"],stop=stop,risk=risk))
    if max_legs!=DEFAULT_MAX_LEGS:
        b["basket"]["max_legs"]=max_legs
    if grid_plan is not None:
        b["basket"]["grid_plan"]=dict(grid_plan)
    mark(b,p)
    return "OPEN_"+s["trigger"]


class BasketGrid(Grid):
    version="3.2"
    evaluate_signal=staticmethod(evaluate)
    process=staticmethod(advance)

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
        self.evaluate_signal(s,self.candles)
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
            period=getattr(self,"entry_bar_ms",300000)
            s=dict(hour="UNKNOWN",bar=(int(now*1000)//period-1)*period,bar_ms=period,rsi=50,trigger="DATA_WAIT")
        b.setdefault("anchor",p)
        b.setdefault("step",s.get("step",0))
        event=self.process(b,s,p,now)
        b["entry_reason"]=event
        self.save()
        self.summary=self.format_scan(b,s,p,event)
        if b.get("basket"):
            k,v=next(iter(b["legs"].items()))
            if event=="PARTIAL_TP":
                await self.notify(self.format_trade(b,event))
            if event.startswith("OPEN") or event=="ADD":
                await self.notify(self.format_trade(b,event))
                await self.entry_alert(v)
        elif event.startswith("CLOSE"):
            await self.notify(self.format_trade(b,event))

    def format_scan(self,b,s,p,event):
        indicator=wt_text(s) if "wt" in s else f"MACD={s['macd']:.2f} hist={s['hist']:+.2f}" if "macd" in s else "DATA_WAIT" if s["trigger"]=="DATA_WAIT" else f"RSI4={s['rsi']:.1f}"
        summary=(f"Basket V{self.version} BTCUSDT {p:.1f} H1={s['hour']} {indicator} signal={s['trigger']} setups={s.get('patterns',[])} {event} "
                 f"closed={b['closed']} cash={b['cash']:.3f}")
        if b.get("basket"):
            v=next(iter(b["legs"].values()))
            summary+=f" {v['side']} {v['count']}/{v.get('max_legs',DEFAULT_MAX_LEGS)} avg={v['entry']:.1f} net~{b['floating']:+.4f} TP={v['tp']:.1f} SL={v['sl']:.1f}"
        if s.get("trigger")=="DATA_WAIT":
            summary+=" DATA_WAIT"
        return summary

    def format_trade(self,b,event):
        if event=="PARTIAL_TP":
            return self.summary+f" leg net={b['last_partial']['net']:+.4f}"
        if event.startswith("CLOSE"):
            return self.summary+f" net={b['history'][0]['net']:+.4f}"
        return self.summary
