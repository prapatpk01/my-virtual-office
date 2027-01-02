"""Single-engine EMA pullback PAPER grid; weighted five levels; fill-count-dependent basket exit."""
import asyncio
import copy
import time
from . import basket_grid as classic
from . import basket_grid_six as legacy
from . import grid_restats as restats
from . import grid_weighted as weighted
from . import grid_live_gate as live_gate
from .basket_grid_v35 import macd
from .basket_grid_wt import session_vwap
from .grid_engine_stats import ensure, record_engine
from .grid_stats import record
from .smart_grid import BTC, Grid, positive, ema, indicators, closed

NAMES={"E2":"EMA pullback + MACD"}
CAP=5
TARGET_SCHEDULE=(1.2,.8,.65,.5,.3)
V31_TARGET_SCHEDULE=(1.2,.8,.8,.6,.4)
WEIGHTED_LEGACY_TARGET_R=.85
LEGACY_TARGET_R=.65
COST=classic.COST
LEGACY_VERSION="E2 SINGLE GRID V1"
WEIGHTED_LEGACY_VERSION="E2 DYNAMIC AVG V2"
V3_VERSION="E2 DYNAMIC AVG V3"
V31_VERSION="E2 DYNAMIC AVG V3.1"
VERSION="E2 DYNAMIC AVG V3.2"
RESET_EPOCH="sentinel-e2-v32-paper-2027-01-02-300"
ADD_GATES=(.30,.40,.55,.72)
ADD_DELAYS=(300,300,900,900)
ENTRY_VWAP_MODE="off"
ENTRY_BAR_MS=900000
RECOVERY_MODELS=(VERSION,V31_VERSION)
ENTRY_MODELS=(VERSION,V31_VERSION,V3_VERSION,WEIGHTED_LEGACY_VERSION,LEGACY_VERSION)
# Set the explicit dollar sizing interpretation before deployment.
SIZING_MODE="margin"
RULE=("E2 DYNAMIC AVG PAPER | H1/M30 trend + closed M15 EMA9/21/55 pullback or reclaim | "
      "MACD 12/26/9 histogram recovery (VWAP OFF) | 5 weighted grid levels (max 0.5% price / 0.85 ATR) | "
      "amounts 1/1/1/2/2 USDT "+SIZING_MODE+" | net basket R > 1.2/0.8/0.65/0.50/0.30 by filled count | Loss Gate -0.30/-0.40/-0.55/-0.72R + delay 5/5/15/15m | actual sampled fill capped by original risk | planned common SL | no partial")

def evaluate(s,rows,*,macd_mode="recovering",vwap_mode=ENTRY_VWAP_MODE):
    c=[float(r[4]) for r in rows]
    prev,current=list(macd(c))[-2:]
    line,sig,hist=current
    if vwap_mode not in ("off","direction","tolerant"):
        raise ValueError("invalid VWAP mode")
    vwap=session_vwap(rows,s.get("bar_ms",300000)) if vwap_mode!="off" else None
    s.update(macd=line,signal_line=sig,hist=hist,vwap=vwap,patterns=[],trigger="WAIT_PULLBACK",
             ema_confirm=False,macd_confirm=False,vwap_confirm=None if vwap_mode=="off" else False,vwap_mode=vwap_mode,entry_close=c[-1])
    if s.get("bar_ms",300000)==300000:s["m5_close"]=c[-1]
    if s["atr"]<=0 or s.get("detail")=="VOLATILITY_GUARD":
        s["trigger"]="VOLATILITY_GUARD";return
    side=s.get("hour")
    if side not in ("LONG","SHORT") or s.get("quarter")!=side:
        s["trigger"]="WAIT_HTF";return
    if vwap_mode!="off" and vwap is None:
        s["trigger"]="WAIT_VWAP_DATA";return
    d=1 if side=="LONG" else -1
    fast,mid,slow=[d*x for x in s["ema"]]
    op,cl=d*rows[-1][1],d*c[-1]
    wick=d*rows[-1][3 if d==1 else 2]
    previous=d*c[-2]
    # A pullback must touch EMA9/21 zone and reject it; reclaim crosses EMA21.
    zone=.15*s["atr"]
    pullback=mid-zone<=wick<=fast+zone and cl>fast and cl>op and previous>=mid-zone
    reclaim=previous<=d*ema(c[:-1],21) and cl>mid and cl>op
    s["ema_confirm"]=fast>mid>slow and (pullback or reclaim)
    s["macd_confirm"]=d*hist>0 if macd_mode=="confirmed" else d*(hist-prev[2])>0
    if vwap_mode!="off":
        s["vwap_confirm"]=d*(c[-1]-vwap)>0 if vwap_mode=="direction" else d*(c[-1]-vwap)>=-.5*s["atr"]
    if not s["ema_confirm"]:return
    if not s["macd_confirm"]:
        s["trigger"]="WAIT_MACD";return
    if vwap_mode!="off" and not s["vwap_confirm"]:
        s["trigger"]="WAIT_VWAP";return
    tag="E2_"+("PULLBACK" if pullback else "RECLAIM")+"_"+side
    s.update(trigger=tag,patterns=[tag])

def qtys(a):
    return list(a["qty_levels"]) if "qty_levels" in a else [a["unit"]]*CAP

def target(a):
    if a.get("entry_model") in (VERSION,V31_VERSION,V3_VERSION):
        return a.get("target_schedule",TARGET_SCHEDULE if a.get("entry_model")==VERSION else V31_TARGET_SCHEDULE)[len(a["fills"])-1]
    return a.get("target_r",LEGACY_TARGET_R if a.get("entry_model")==LEGACY_VERSION else WEIGHTED_LEGACY_TARGET_R)

def values(a,p):
    n=len(a["fills"]);qs=qtys(a)[:n];q=sum(qs);avg=sum(e*z for e,z in zip(a["fills"],qs))/q;d=a["d"];stop=a["stop"]
    risk=sum(weighted.leg_risk(e,stop,z) for e,z in zip(a["fills"],qs))
    fees=q*COST*(avg+p)
    net=sum(z*(d*(p-e)-COST*(e+p)) for e,z in zip(a["fills"],qs))
    tp=((d+COST)*avg+target(a)*risk/q)/(d-COST)
    return dict(avg=avg,qty=q,net=net,fees=fees,risk=risk,r=net/risk,tp=tp)

def mark(b,p):
    a=b["basket"];v=values(a,p);n=len(a["fills"])
    b.update(floating=v["net"],legs={"basket"+str(n):dict(entry=v["avg"],level=v["avg"],qty=v["qty"],
        side="long" if a["d"]==1 else "short",tp=v["tp"],sl=a["stop"],count=n,max_legs=CAP,grid_levels=list(a["levels"]),entry_model=a["entry_model"])})
    return v

def close_round(b,p,now,bar,reason,detail):
    a=b["basket"];v=values(a,p);n=len(a["fills"])
    b["cash"]+=v["net"];b["closed"]+=1
    record(b,"basket"+str(n),dict(side="long" if a["d"]==1 else "short",entry=v["avg"],qty=v["qty"]),
           now,reason,p,v["net"],v["fees"])
    row=b["history"][0]
    row.update(engine="E2",setup=a["setup"],opened=a["opened"],count=n,max_legs=CAP,partials=0,
               exit_detail=detail,net_r=v["r"],target_r=target(a),grid_levels=list(a["levels"]),fill_entries=list(a["fills"]),
               fill_quantities=qtys(a)[:n],entry_model=a["entry_model"],sizing_mode=a.get("sizing_mode","legacy_equal"),
               target_schedule=a.get("target_schedule"),entry_tf=a.get("entry_tf","5m"),
               entry_filter=a.get("entry_filter","EMA_MACD_VWAP"),add_gates=a.get("add_gates"),add_delays=a.get("add_delays"))
    record_engine(b,"E2",row)
    b.update(legs={},basket=None,floating=0.,used=bar,cooldown=now+3600 if reason=="SL" else 0.)
    return "CLOSE_"+reason

def next_add(a,p,now):
    """Eligibility and effective price for the next unfilled V3.1 slot (read-only)."""
    n=len(a["fills"])
    if n>=CAP:return dict(status="FULL")
    gate=a["add_gates"][n-1];delay=a["add_delays"][n-1]
    v=values(a,p);d=a["d"];grid=a["levels"][n]
    # Solve fee-adjusted net R = -gate using only currently filled legs.
    loss_price=((d+COST)*v["avg"]-gate*v["risk"]/v["qty"])/(d-COST)
    threshold=min(grid,loss_price) if d==1 else max(grid,loss_price)
    wait=max(0.,a["times"][-1]+delay-now)
    status="READY"
    if d*(p-grid)>1e-9:status="WAIT_GRID"
    elif v["r"]>-gate+1e-12:status="WAIT_LOSS_GATE"
    elif wait>0:status="WAIT_ADD_TIME"
    return dict(status=status,grid=grid,threshold=threshold,gate=gate,delay=delay,wait=wait,
                next_leg=n+1,eligible_at=a["times"][-1]+delay)

def add_recovery(b,a,p,now):
    """At most one new position, at the sampled PAPER price; no retroactive fill."""
    info=next_add(a,p,now)
    if info["status"]=="FULL":return "HOLD"
    if info["status"]!="READY":return info["status"]
    n=len(a["fills"])
    oldq=a["qty_levels"][n]
    risk_cap=a["risk_levels"][n]
    unit_risk=weighted.leg_risk(p,a["stop"],1.)
    raw=min(oldq,risk_cap/unit_risk)
    if a["sizing_mode"]=="margin":
        raw=min(raw,a["amounts"][n]*a["leverage"]/p)
    q=oldq if raw>=oldq-1e-12 else weighted.floor_qty(raw)
    if q<=0 or q*min(p,a["stop"])<weighted.MIN_NOTIONAL:
        return "WAIT_ADD_SIZE"
    # Per-level planned risk stays immutable. Changed quantity cannot expand total stop budget.
    if weighted.leg_risk(p,a["stop"],q)>risk_cap+1e-9:
        return "WAIT_ADD_SIZE"
    if a["sizing_mode"]=="margin" and q*p/a["leverage"]>a["amounts"][n]+1e-9:
        return "WAIT_ADD_SIZE"
    a["qty_levels"][n]=q
    a["fills"].append(p);a["times"].append(now)
    mark(b,p)
    return "ADD"

def advance(b,s,p,now,*,floor=.005,atr_mult=.85,sizing_mode=SIZING_MODE,leverage=20.,
            target_schedule=TARGET_SCHEDULE,entry_model=VERSION,add_gates=ADD_GATES,add_delays=ADD_DELAYS):
    b.update(last=p,sample=now,six=False,e2_single=True,v2=True)
    ensure(b,NAMES)
    bar=s["bar"]
    a=b.get("basket")
    if a:
        if a.get("entry_model") not in ENTRY_MODELS:
            raise RuntimeError("legacy basket must be settled by migration manager")
        v=mark(b,p)
        # Stop takes priority on gaps; never synthesize new fills beyond SL.
        if a["d"]*(p-a["stop"])<=0 or v["net"]<=-a["risk"]:
            return close_round(b,p,now,bar,"SL","STOP_PRICE" if a["d"]*(p-a["stop"])<=0 else "RISK_BUDGET")
        if v["net"]>target(a)*v["risk"]+1e-12:
            return close_round(b,p,now,bar,"TP",f"BASKET_NET_{round(target(a)*100):03d}R")
        if a.get("entry_model")==LEGACY_VERSION:
            return "LEGACY_HOLD"  # older V1 basket settles without adding new exposure
        if a.get("entry_model") in RECOVERY_MODELS:
            return add_recovery(b,a,p,now)
        # Resting simulated limit levels: use each original price once; never recenter.
        # A crossed level fills at its stated limit (conservative vs sampled price).
        n=len(a["fills"])
        while n<CAP and a["d"]*(p-a["levels"][n])<=0:
            a["fills"].append(a["levels"][n]);a["times"].append(now);n+=1
        before=next(iter(b["legs"].values()))["count"]
        mark(b,p)
        if n>before:return "ADD"
        return "HOLD"
    if now<b.get("cooldown",0):return "COOLDOWN"
    if b.get("used")==bar:return "WAIT_NEW_BAR"
    tag=s.get("trigger","WAIT_DATA")
    if tag not in ("E2_PULLBACK_LONG","E2_PULLBACK_SHORT","E2_RECLAIM_LONG","E2_RECLAIM_SHORT"):
        return tag
    d=1 if tag.endswith("_LONG") else -1
    step=max(floor*p,atr_mult*s["atr"])
    stop=p-d*CAP*step
    levels=[p-d*i*step for i in range(CAP)]
    if min(stop,*levels)<=0:return "SIZE_BELOW_MINIMUM"
    sizing=weighted.plan(levels,stop,sizing_mode,leverage,b["cash"])
    if sizing is None:return "SIZE_BELOW_MINIMUM_OR_BUDGET"
    if len(target_schedule)!=CAP or any(not 0<x<=10 for x in target_schedule):
        raise ValueError("invalid target schedule")
    if entry_model not in (VERSION,V31_VERSION,V3_VERSION):raise ValueError("invalid new-entry model")
    if len(add_gates)!=CAP-1 or len(add_delays)!=CAP-1 or any(not 0<x<1 for x in add_gates) or any(x<0 for x in add_delays):
        raise ValueError("invalid add gates or delays")
    sizing.pop("target_r",None)
    b.update(used=bar,anchor=p,step=step,basket=dict(d=d,levels=levels,fills=[p],times=[now],
        opened=now,setup=tag,stop=stop,max_legs=CAP,engine="E2",signals=[tag],entry_model=entry_model,
        target_schedule=list(target_schedule),entry_tf="15m",
        entry_filter="EMA_MACD" if s.get("vwap_mode",ENTRY_VWAP_MODE)=="off" else "EMA_MACD_VWAP",
        add_gates=list(add_gates),add_delays=list(add_delays),
        spacing_driver="ATR" if atr_mult*s["atr"]>floor*p else "PRICE_FLOOR",entry_atr=s["atr"],**sizing))
    mark(b,p)
    return "OPEN_"+tag

def old_round(b):
    return bool(b.get("eight") or (b.get("basket") and b["basket"].get("entry_model") not in ENTRY_MODELS))

def settle_legacy(b,s,p,now):
    # No new or additional E1–E6 positions during transition. Original exits only.
    if b.get("eight"):
        return legacy.drain(b,p,now,close_legacy=False)
    return [legacy.advance(b,dict(s,detail="VOLATILITY_GUARD"),p,now)]

class BasketGrid(classic.BasketGrid):
    version=VERSION
    m5_count=288
    entry_bar_ms=ENTRY_BAR_MS
    async def refresh(self,now):
        # Preserve the original M5 data/exit policy for pre-E2 migration.
        if old_round(self.book):
            if self.signal and self.signal.get("bar_ms",300000)!=300000:
                self.signal=None
            # Legacy six-engine settlement still receives its historical VWAP data.
            await Grid.refresh(self,now)
            evaluate(self.signal,self.candles,vwap_mode="direction")
            self.signal["regime"]=classic.entry_side(self.signal)
            return
        ms=int(now*1000)
        if self.signal and self.signal.get("bar_ms")==ENTRY_BAR_MS and self.signal["bar"]==(ms//ENTRY_BAR_MS-1)*ENTRY_BAR_MS:
            return
        rows=await self.ex.fetch_ohlcv(BTC,"15m",limit=293)
        q=await self.bias("30m",1800000,ms)
        h=await self.bias("1h",3600000,ms)
        s=indicators(rows,None,None,ms,bias=(q,h),entry_period=ENTRY_BAR_MS,context_periods=(1800000,3600000))
        candles=closed(rows,ENTRY_BAR_MS,ms,288)
        # Do not publish a stale setup if the exchange has not yet returned the latest closed bar.
        if s["bar"]!=(ms//ENTRY_BAR_MS-1)*ENTRY_BAR_MS:
            raise RuntimeError("M15 closed candle not ready")
        self.evaluate_signal(s,candles)
        s["regime"]=classic.entry_side(s)
        self.signal=s
        self.candles=candles

    evaluate_signal=staticmethod(evaluate)
    def process(self,b,s,p,now):
        event=advance(b,s,p,now,leverage=float(self.c["leverage"]))
        live_gate.track(b,now)
        return event

    def init_book(self):
        if self.conn.paper is not True:raise RuntimeError("PAPER only")
        if self.book.get("eight") and self.book.get("legs"):Grid.init_book(self)
        else:super().init_book()
        self.book["e2_single"]=True
        ensure(self.book,NAMES)
        self.reset_notice=None
        if self.book.get("auto_reset_epoch")!=RESET_EPOCH:
            self.book["restats_pending"]=RESET_EPOCH
        if self.book.get("restats_pending"):
            if restats.flat(self.book):
                self.reset_notice=restats.reset(self,self.book["restats_pending"],time.time(),NAMES,six=False,epoch=RESET_EPOCH)
            else:self.reset_notice="RESTATS pending | V3.2 one-time PAPER settlement at next fresh quote; no real order" if self.book["restats_pending"]==RESET_EPOCH else "RESTATS pending | PAPER basket will finish under its original plan"
        self.book.update(e2_single=True,six=bool(old_round(self.book)))
        self.save()

    def operation_lock(self):
        if not hasattr(self,"_operation_lock"):self._operation_lock=asyncio.Lock()
        return self._operation_lock

    async def request_restats(self,now):
        async with self.operation_lock():
            if self.conn.paper is not True:raise RuntimeError("PAPER only")
            token=self.book.get("restats_pending") or "manual"
            if not restats.flat(self.book):
                self.book["restats_pending"]=token;self.save()
                return "RESTATS pending | รอ Basket ปัจจุบันปิดตามแผน"
            msg=restats.reset(self,token,now,NAMES,six=False,epoch=RESET_EPOCH)
            self.book["e2_single"]=True;self.save()
            return msg

    async def settle_version_reset(self,now):
        """Explicit one-time V3.2 PAPER reset: settle simulated exposure, archive, then reset."""
        if self.conn.paper is not True:raise RuntimeError("PAPER only")
        original=self.book
        if original.get("restats_pending")!=RESET_EPOCH:return False
        if restats.flat(original):
            msg=restats.reset(self,RESET_EPOCH,now,NAMES,six=False,epoch=RESET_EPOCH)
        else:
            p=positive((await self.ex.fetch_ticker(BTC))["last"])
            b=copy.deepcopy(original);bar=(int(now*1000)//ENTRY_BAR_MS-1)*ENTRY_BAR_MS
            b.update(last=p,sample=now)
            a=b.get("basket")
            if a and a.get("entry_model") in ENTRY_MODELS:
                close_round(b,p,now,bar,"MIGRATION","RESTATS_V32_PAPER_MARKET")
            elif a:
                v,net,fees=classic.mark(b,p)
                b["cash"]+=net;b["closed"]+=1
                record(b,"basket"+str(v["count"]),v,now,"MIGRATION",p,net+a.get("realized",0),fees+a.get("costs",0))
                row=b["history"][0];row.update(engine=a.get("engine","LEGACY"),count=v["count"],opened=a.get("opened"),setup=a.get("setup"),exit_detail="RESTATS_V32_PAPER_MARKET",max_legs=a.get("max_legs",5))
                if a.get("engine"):record_engine(b,a["engine"],row)
                b.update(legs={},basket=None,floating=0.)
            elif b.get("eight"):
                # Existing independent eight-engine PAPER legs; no new orders.
                legacy.drain(b,p,now,close_legacy=True)
            else:
                raise RuntimeError("unrecognized PAPER exposure, no reset applied")
            if not restats.flat(b):raise RuntimeError("PAPER settlement incomplete")
            self.book=b
            try:
                msg=restats.reset(self,RESET_EPOCH,now,NAMES,six=False,epoch=RESET_EPOCH,used_bar=bar)
            except Exception:
                self.book=original
                raise
            msg=f"PAPER MIGRATION | simulated exit={p:.1f} old equity={b['cash']:.4f} | "+msg
        self.book["e2_single"]=True
        self.save()
        await self.notify(msg)
        return True

    async def tick(self,now):
        async with self.operation_lock():
            if self.conn.paper is not True:raise RuntimeError("PAPER only")
            if self.book.get("restats_pending")==RESET_EPOCH:
                await self.settle_version_reset(now)
            pending=self.book.get("restats_pending")
            if pending and restats.flat(self.book):
                await self.notify(restats.reset(self,pending,now,NAMES,six=False,epoch=RESET_EPOCH))
                self.book["e2_single"]=True;self.save()
            if old_round(self.book):
                p=positive((await self.ex.fetch_ticker(BTC))["last"])
                try:await self.refresh(now);s=self.signal
                except Exception:s=dict(hour="UNKNOWN",bar=(int(now)//300-1)*300000,trigger="DATA_WAIT")
                events=settle_legacy(self.book,s,p,now)
                self.book["entry_reason"]="LEGACY_DRAIN"
                self.save()
                self.summary=f"LEGACY_DRAIN | PAPER | remaining={sum(v.get('count',1) for v in self.book['legs'].values())} | no new/add | balance={self.book['cash']:.4f}"
                for event in events:
                    if event.startswith(("CLOSE","PARTIAL")):await self.notify(self.summary+" | "+event)
                return
            await super().tick(now)

    def format_scan(self,b,s,p,event):
        from . import grid_report_e2 as report
        self.report_signal=s
        return report.scan_log(b,s,p,event)

    def format_trade(self,b,event):
        from . import grid_report_e2 as report
        return report.trade_log(b,event)
