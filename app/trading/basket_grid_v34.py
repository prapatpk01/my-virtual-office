"""Bitget PAPER only. Closed M5 context, sampled exits, fixed initial risk units."""
import math
from . import basket_grid as base
from .basket_grid import COST, entry_side
from .grid_stats import record

RULE = ("V3.4.1 PAPER | M5 range RSI4, trend RSI4 context only, IFVG confirmation only, EMA SMC | 5 equal legs | ATR spacing & stop | "
        "expansion guard + structure exit | TP .45/.65/.80R trail .35R gap .15R | "
        "basket .08/.15R | risk budget 0.3% | /setups")


def evaluate(s,rows):
    base.evaluate(s,rows)
    filter_entries(s)
    guard(s,rows)


def guard(s,rows):
    o,h,l,c=map(float,rows[-1][1:5])
    ref=rows[-13:-1]
    up=c>max(float(x[2]) for x in ref)
    down=c<min(float(x[3]) for x in ref)
    s["close"]=c
    s["boundary"]=max(float(x[2]) for x in ref) if up else min(float(x[3]) for x in ref)
    s["bos"]=int(up)-int(down)
    move=c-float(rows[-4][4])
    s["expansion"]=0
    if abs(c-o)>=1.2*s["atr"] or abs(move)>=2*s["atr"]:
        impulse=c-o if abs(c-o)>=1.2*s["atr"] else move
        s["expansion"]=1 if impulse>0 else -1
    side=entry_side(s)
    if side!="PAUSE" and s["expansion"]==(-1 if side=="LONG" else 1):
        s["trigger"]="WAIT_EXPANSION"


def filter_entries(s):
    """Preserve range RSI, conflict vetoes and independent same-side setups."""
    trigger=s["trigger"]
    if trigger=="RSI4":
        side=s["hour"]
    elif trigger in ("IFVG_LONG","IFVG_SHORT"):
        side=trigger.split("_")[1]
    else:
        return
    fallback="WAIT_SETUP" if trigger=="RSI4" else "WAIT_IFVG_CONFIRM"
    s["trigger"]=next((x for x in s["patterns"]
                       if not x.startswith("IFVG_") and x.endswith("_"+side)),fallback)


def targets(a,s):
    if "ema" not in s:
        return
    d=a["d"]
    fast,mid,slow=s["ema"]
    momentum=d*s["hist"]>0 if "hist" in s else d*(s["rsi"]-50)>=10
    trend=d*(fast-mid)>0 and d*(mid-slow)>0 and momentum
    a["target"]=.8 if trend and s.get("hour")==("LONG" if d==1 else "SHORT") else .65 if trend else .45
    a["basket_r"]=.15 if trend else .08


def leg_values(a,entry,p):
    d,q,stop=a["d"],a["unit"],a["initial_stop"]
    risk=q*(abs(entry-stop)+COST*(entry+stop))
    net=q*(d*(p-entry)-COST*(entry+p))
    return net,risk,((d+COST)*entry+a["target"]*risk/q)/(d-COST)


def mark(b,p):
    a=b["basket"]
    v,net,fees=base.mark(b,p)
    d=a["d"]
    if v["count"]<=2:
        v["tp"]=leg_values(a,a["fills"][-1],p)[2]
    else:
        v["tp"]=((d+COST)*v["entry"]+a["basket_r"]*a["risk"]/v["qty"])/(d-COST)
    return v,net,fees


def tally(b,setup,net):
    r=b.setdefault("setups",{}).setdefault(setup,dict(n=0,w=0,gain=0.,loss=0.))
    r["n"]+=1
    r["w"]+=int(net>0)
    r["gain"]+=max(0,net)
    r["loss"]+=max(0,-net)


def analytics(b):
    lines=["SETUPS · closed baskets · net USDT"]
    for k,r in sorted(b.get("setups",{}).items()):
        pf=f'{r["gain"]/r["loss"]:.2f}' if r["loss"] else "—"
        lines.append(f'{k} ×{r["n"]} WR {100*r["w"]/r["n"]:.1f}% PF {pf} {r["gain"]-r["loss"]:+.3f}')
    return "\n".join(lines) if len(lines)>1 else "No closed baskets"


def advance(b,s,p,now):
    bar=s["bar"]
    b.update(last=p,sample=now)
    if b.get("basket"):
        a=b["basket"]
        d=a["d"]
        targets(a,s)
        fresh=bar>a["last_add"] and s.get("atr",0)>0
        if fresh:
            # Contract with volatility, never loosen or use the current quote as anchor.
            b["step"]=max(a["spacing"],s["atr"])
            distance=max(2*a["spacing"],min(5*a["spacing"],5*s["atr"]))
            a["stop"]=d*max(d*a["stop"],d*a["fills"][0]-distance)
        v,net,fees=mark(b,p)
        reason=None
        invalid=False
        if fresh and a.get("checked")!=bar:
            a["checked"]=bar
            pending=a.pop("pending",None)
            if pending and bar==pending[0]+300000:
                invalid=d*(s["close"]-pending[1])<0 and net<0
            if s.get("bos")==-d and (s.get("expansion")==-d or s.get("quarter")==("SHORT" if d==1 else "LONG")):
                a["pending"]=[bar,s["boundary"]]
        if d*(p-a["stop"])<=0 or net<=-a["risk"]:
            reason="SL"
        elif invalid:
            reason="STRUCTURE"
        elif v["count"]>=3:
            if net>=a["basket_r"]*a["risk"]-1e-12:
                reason="TP"
        else:
            winners=[]
            for i,entry in enumerate(a["fills"]):
                gain,risk,_=leg_values(a,entry,p)
                peak=max(a["peaks"][i],gain/risk)
                a["peaks"][i]=peak
                trail=peak>=.35 and 0<gain/risk<=peak-.15
                if gain>=a["target"]*risk-1e-12 or trail:
                    winners.append((entry,gain))
            if len(winners)==v["count"]:
                reason="TP"
            elif winners:
                entry,gain=winners[0]
                idx=a["fills"].index(entry)
                a.setdefault("times",[None]*len(a["fills"])).pop(idx)
                a["peaks"].pop(idx)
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
            tally(b,a["setup"],net)
            record(b,"basket"+str(v["count"]),v,now,reason,p,net,fees)
            b["history"][0].update(opened=a.get("opened"),setup=a.get("setup"),count=v["count"],partials=a.get("partials",0),partial_net=a.get("realized",0))
            b.update(legs={},basket=None,floating=0,used=bar,cooldown=now+3600 if reason in ("SL","STRUCTURE") else 0)
            return "CLOSE_"+reason
        n=len(a["fills"])
        if n<5 and d*(a["fills"][0]-p)>=n*b["step"]:
            if not fresh or s.get("expansion")==-d or s.get("bos")==-d or s["trigger"]=="CONFLICT":
                return "ADD_PAUSED"
            if d*(a["fills"][-1]-p)<a["spacing"]*.75:
                return "WAIT_SPACING"
            if s["hour"] not in ("RANGE",v["side"].upper()) or s.get("detail")=="VOLATILITY_GUARD":
                return "ADD_PAUSED"
            if d*(a["fills"][0]-p)>(n+.25)*b["step"]:
                return "SKIP_GAP"
            a.setdefault("times",[None]*n).append(now)
            a["last_add"]=bar
            a["peaks"].append(0.)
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
    step=max(.004*p,s["atr"])
    stop=p-d*5*step
    risk=b["cash"]*.003
    # Budget all five fills at the planned stop including estimated costs.
    worst=sum((5-i)*step+COST*(p-d*i*step+stop) for i in range(5))
    unit=math.floor(min(risk/worst,min(400,b["cash"]*3)/max(p,stop))*10000)/10000
    if unit<.0001 or unit*min(p,stop)<5:
        return "SIZE_BELOW_MINIMUM"
    b.update(used=bar,anchor=p,step=step,basket=dict(d=d,unit=unit,fills=[p],times=[now],opened=now,setup=s["trigger"],stop=stop,risk=risk))
    a=b["basket"]
    a.update(version="3.4",spacing=step,initial_stop=stop,last_add=bar,peaks=[0.],target=.45,basket_r=.08)
    targets(a,s)
    mark(b,p)
    return "OPEN_"+s["trigger"]


class BasketGrid(base.BasketGrid):
    version="3.4.1"
    evaluate_signal=staticmethod(evaluate)
    process=staticmethod(advance)
