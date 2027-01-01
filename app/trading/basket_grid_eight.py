"""Independent BTC PAPER positions sharing one cash ledger."""
import math
from datetime import datetime
from statistics import pstdev
from zoneinfo import ZoneInfo
from . import basket_grid_multi as old
from .basket_grid import COST
from .smart_grid import BTC, positive, Grid
from .grid_stats import record

NY=ZoneInfo("America/New_York")
NAMES=dict(old.NAMES,E6="Volatility squeeze",E7="NY opening range",E8="Inside bar continuation")
TARGETS=dict(E1=.45,E2=.55,E3=.50,E4=.40,E5=.60,E6=.65,E7=.60,E8=.65)
RULE="8 independent engines | 8 legs total | risk 1.25 USDT per leg | net TP 0.40–0.65R | /engines"


def width(closes):
    return pstdev(closes)/(sum(closes)/len(closes))


def opening_range(rows):
    now=datetime.fromtimestamp(rows[-1][0]/1000,NY)
    if now.weekday()>4 or not 600<=now.hour*60+now.minute<960:
        return None
    start=int(now.replace(hour=9,minute=30,second=0,microsecond=0).timestamp()*1000)
    bars=[r for r in rows if start<=r[0]<start+1800000]
    if len(bars)==6:
        return max(r[2] for r in bars),min(r[3] for r in bars),now.date().isoformat()


def evaluate(s,rows):
    old.evaluate(s,rows)
    s["stops"]={}
    if s["trigger"] in ("WAIT_H1","VOLATILITY_GUARD"):
        return
    hits=list(s["patterns"])
    o,h,l,c,v=rows[-1][1:6]
    prev=rows[-2]
    mother=rows[-3]
    prior=rows[-13:-1]
    session=opening_range(rows)
    closes=[r[4] for r in rows[:-1]]
    breakout=(c>max(r[2] for r in prior) or c<min(r[3] for r in prior))
    squeeze=False
    if breakout and len(closes)>=140 and v>sum(r[5] for r in rows[-21:-1])/20:
        spreads=sorted(width(closes[i-20:i]) for i in range(len(closes)-120,len(closes)))
        squeeze=width(closes[-20:])<=spreads[23]
    for d,side in ((1,"LONG"),(-1,"SHORT")):
        high,low=(2,3) if d==1 else (3,2)
        level=max(d*r[high] for r in prior)
        if squeeze and d*c>level:
            hits.append("E6_SQUEEZE_"+side)
            s["stops"]["E6"]=d*min(d*r[low] for r in prior)
        if session and s["quarter"]==side:
            edge=session[0 if d==1 else 1]
            if d*prev[4]<=d*edge<d*c:
                hits.append("E7_ORB_"+side)
                s["stops"]["E7"]=session[1 if d==1 else 0]
                s["ny_day"]=session[2]
        if (s["hour"]==s["quarter"]==side and d*(mother[4]-mother[1])>=s["atr"]
                and prev[2]<=mother[2] and prev[3]>=mother[3] and d*c>d*prev[high]):
            hits.append("E8_INSIDE_"+side)
            s["stops"]["E8"]=prev[low]
    s["patterns"]=sorted(set(hits))
    s["trigger"]=" / ".join(s["patterns"]) or "WAIT_SETUP"


def pnl(v,p):
    return v["qty"]*(v["d"]*(p-v["entry"])-COST*(p+v["entry"]))


def advance(b,s,p,now,*,close_legacy=False):
    if b.get("basket"):
        event=old.advance(b,s,p,now)
        return [event] if event.startswith(("OPEN","CLOSE","PARTIAL","ADD")) else []
    b.update(last=p,sample=now,eight=True,wt_mode=True)
    legs=b["legs"]
    used=b.setdefault("engine_bar",{})
    pauses=b.setdefault("engine_pause",{})
    events=[]
    for key,v in list(legs.items()):
        net=pnl(v,p)
        reason="SL" if v["d"]*(p-v["sl"])<=0 else "TP" if net>=v["risk"]*v["target"]-1e-10 else "MIGRATION" if close_legacy else None
        if reason:
            engine=v["engine"]
            record(b,key,v,now,reason,p,net,COST*v["qty"]*(p+v["entry"]))
            b["history"][0].update(count=1,setup=v["setup"],engine=engine)
            b["cash"]+=net
            b["closed"]+=1
            r=b.setdefault("eight_stats",{}).setdefault(engine,dict(n=0,w=0,gain=0.,loss=0.))
            r["n"]+=1
            r["w"]+=int(net>0)
            r["gain"]+=max(net,0)
            r["loss"]+=max(-net,0)
            used[engine]=s["bar"]
            if reason=="SL":
                pauses[engine]=now+3600
            del legs[key]
            events.append(f"{reason} {key} {net:+.4f}")
    for engine in (() if close_legacy else NAMES):
        if len(legs)>=8 or used.get(engine)==s["bar"] or now<max(pauses.get(engine,0),b.get("cooldown",0)):
            continue
        if s.get("detail")=="VOLATILITY_GUARD" or not s.get("atr"):
            continue
        owned=[v for v in legs.values() if v["engine"]==engine]
        signals=[x for x in s.get("patterns",[]) if x.startswith(engine+"_")]
        if owned:
            v=owned[-1]
            d=v["d"]
            if engine in ("E6","E7","E8") or len(owned)>=5 or s["hour"] not in ("RANGE","LONG" if d==1 else "SHORT"):
                continue
            step=v["step"]
            if not step<=d*(v["entry"]-p)<=1.25*step:
                continue
            stop=v["sl"]
            setup=v["setup"]
        else:
            if len({x.split("_")[-1] for x in signals})!=1:
                continue
            setup=signals[0]
            d=1 if setup.endswith("_LONG") else -1
            if engine=="E7" and b.get("ny_day")==s.get("ny_day"):
                continue
            step=max(.004*p,.85*s["atr"])
            stop=s.get("stops",{}).get(engine,p-d*5*step)
        distance=d*(p-stop)
        if distance<=0 or stop<=0:
            continue
        cost=distance+COST*(p+stop)
        qty=math.floor(min(1.25/cost,400/p)*10000)/10000
        risk=qty*cost
        equity=b["cash"]+sum(pnl(v,p) for v in legs.values())
        if risk<1 or p*(qty+sum(v["qty"] for v in legs.values()))>3*equity:
            continue
        b["seq"]=b.get("seq",0)+1
        key=f"{engine}-{b['seq']}"
        tp=((d+COST)*p+TARGETS[engine]*cost)/(d-COST)
        legs[key]=dict(engine=engine,setup=setup,opened=now,entry=p,level=p,d=d,side="long" if d==1 else "short",qty=qty,sl=stop,tp=tp,step=step,risk=risk,target=TARGETS[engine])
        b["step"]=step
        used[engine]=s["bar"]
        if engine=="E7":
            b["ny_day"]=s["ny_day"]
        events.append("OPEN "+key)
    b["floating"]=sum(pnl(v,p) for v in legs.values())
    return events


def analytics(b):
    lines=["E1–E8 · closed positions · USDT"]
    for k,name in NAMES.items():
        r=b.get("eight_stats",{}).get(k)
        if r:
            pf=f'{r["gain"]/r["loss"]:.2f}' if r["loss"] else "—"
            lines.append(f'{k} {name} ×{r["n"]} WR {100*r["w"]/r["n"]:.1f}% PF {pf} net {r["gain"]-r["loss"]:+.4f}')
        else:
            lines.append(f"{k} {name} · 0")
    return "\n".join(lines)


class BasketGrid(old.BasketGrid):
    version="4.0 E1–E8"
    evaluate_signal=staticmethod(evaluate)

    def init_book(self):
        if self.conn.paper is not True:
            raise RuntimeError("PAPER only")
        if self.book.get("eight"):
            Grid.init_book(self)
        else:
            super().init_book()

    async def tick(self,now):
        if self.conn.paper is not True:
            raise RuntimeError("PAPER only")
        if self.book.get("basket"):
            # Keep managing the pre-upgrade basket with its original rules.
            return await super().tick(now)
        p=positive((await self.ex.fetch_ticker(BTC))["last"])
        try:
            await self.refresh(now)
            s=self.signal
        except Exception:
            s=dict(bar=(int(now)//300-1)*300000,trigger="DATA_WAIT",patterns=[])
        events=advance(self.book,s,p,now)
        self.book["entry_reason"]=s["trigger"]
        self.save()
        self.summary=f"8 engines PAPER BTC {p:.1f} {len(self.book['legs'])}/8 | {s['trigger']} | open risk {sum(v['risk'] for v in self.book['legs'].values()):.2f}"
        for event in events:
            if event.startswith("OPEN "):
                await self.entry_alert(self.book["legs"][event.split()[1]])
            else:
                await self.notify(event)
