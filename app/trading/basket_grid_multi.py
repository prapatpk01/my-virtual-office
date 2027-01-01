"""Sentinel V3.2 PAPER. Independent entry signals, one classic basket."""
from math import sqrt
from . import basket_grid_wt as wt
from .grid_patterns import detect

NAMES={"E1":"WT reversal","E2":"EMA H1+M15","E3":"SMC sweep",
       "E4":"VWAP 2σ reclaim H1+M15 RANGE","E5":"BOS retest"}
RULE=("V3.2 MULTI PAPER | M5 closed | "+ " · ".join(k+" "+v for k,v in NAMES.items())+
      " | one signal opens, conflict waits | 1 basket × 5 equal legs | 0.3% risk | "
      "1-2 net >0.45R or profitable VWAP return, 3-5 net >0 | /engines")


def deviation(rows,vwap):
    start=rows[-1][0]//86400000*86400000
    day=[x for x in rows if x[0]>=start]
    volume=sum(x[5] for x in day)
    if len(day)<12 or volume<=0:
        return 0.
    return sqrt(sum(x[5]*((x[2]+x[3]+x[4])/3-vwap)**2 for x in day)/volume)


def vwap_reclaim(rows,s,d):
    """Use the band as of the previous close; no moving threshold on the signal bar."""
    if s["hour"]!="RANGE" or s["quarter"]!="RANGE" or len(rows)<13:
        return False
    previous,last=rows[-2:]
    if previous[0]//86400000!=last[0]//86400000:
        return False
    vwap=wt.session_vwap(rows[:-1])
    if vwap is None:
        return False
    sigma=deviation(rows[:-1],vwap)
    if sigma<=0:
        return False
    band=d*vwap-2*sigma
    return (d*previous[4]<=band<d*last[4]<d*vwap
            and d*(last[4]-last[1])>0 and d*(last[4]-previous[4])>0)


def sweep_shift(rows,d,atr):
    # Sweep a 12-bar extreme in the outer quarter of the 48-bar range,
    # then close through the pre-sweep four-bar pivot for the first time.
    hi,lo=(2,3) if d==1 else (3,2)
    for j in range(len(rows)-2,len(rows)-6,-1):
        ref=rows[j-48:j]
        floor=min(d*x[lo] for x in ref)
        ceiling=max(d*x[hi] for x in ref)
        level=min(d*x[lo] for x in ref[-12:])
        pivot=max(d*x[hi] for x in ref[-4:])
        if (level<=floor+.25*(ceiling-floor) and d*rows[j][lo]<level-.05*atr
                and d*rows[j][4]>level and d*rows[-1][4]>pivot
                and all(d*x[4]<=pivot for x in rows[j:-1])):
            return True
    return False


def breakout_level(rows,d,atr):
    hi,lo=(2,3) if d==1 else (3,2)
    last=rows[-1]
    for j in range(len(rows)-2,len(rows)-6,-1):
        level=max(d*x[hi] for x in rows[j-12:j])
        if (d*rows[j][4]>level and rows[j][5]>sum(x[5] for x in rows[j-20:j])/20
                and all(d*x[lo]>level+.15*atr for x in rows[j+1:-1])
                and abs(d*last[lo]-level)<=.15*atr and d*last[4]>max(level,d*last[1])):
            return d*level
    return None


def bos_retest(rows,d,atr):
    return breakout_level(rows,d,atr) is not None


def choose(s,hits):
    s["patterns"]=sorted(set(hits))
    sides={x.rsplit("_",1)[1] for x in hits}
    s["trigger"]="CONFLICT" if len(sides)>1 else s["patterns"][0] if hits else "WAIT_SETUP"


def evaluate(s,rows):
    wt.evaluate(s,rows)
    if s["trigger"]=="VOLATILITY_GUARD":
        return
    if s["hour"] not in ("LONG","SHORT","RANGE"):
        s.update(trigger="WAIT_H1",patterns=[])
        return
    hits=["E1_"+x for x in s["patterns"]]
    fast,mid,slow=s["ema"]
    patterns=detect(rows,s)
    o,h,l,c=rows[-1][1:5]
    for d,side in ((1,"LONG"),(-1,"SHORT")):
        if s["hour"] not in (side,"RANGE"):
            continue
        names={name for name,direction in patterns if direction==side}
        if s["hour"]==side and s["quarter"]==side and d*(fast-mid)>0 and d*(mid-slow)>0:
            for name in ("PULLBACK","RECLAIM"):
                if name in names:
                    hits.append("E2_"+name+"_"+side)
                    break
        if d*(c-o)>0 and sweep_shift(rows,d,s["atr"]):
            hits.append("E3_SWEEP_SHIFT_"+side)
        if vwap_reclaim(rows,s,d):
            hits.append("E4_VWAP_RECLAIM_"+side)
        if bos_retest(rows,d,s["atr"]):
            hits.append("E5_BOS_RETEST_"+side)
    choose(s,hits)


def advance(b,s,p,now,engines=NAMES,*,max_legs=wt.classic.DEFAULT_MAX_LEGS):
    b.setdefault("engines",{})
    a=b.get("basket")
    event=wt.advance(b,s,p,now,max_legs=max_legs)
    if event.startswith("OPEN_"):
        b["basket"].update(engine=s["trigger"].split("_")[0],signals=list(s["patterns"]))
    if event.startswith("CLOSE_") and a.get("engine") in engines:
        key=a["engine"]
        row=b["history"][0]
        row.update(engine=key,signals=a["signals"])
        r=b.setdefault("engines",{}).setdefault(key,dict(n=0,w=0,gain=0.,loss=0.))
        net=row["net"]
        r["n"]+=1
        r["w"]+=int(net>0)
        r["gain"]+=max(net,0)
        r["loss"]+=max(-net,0)
    return event


def analytics(b,engines=NAMES):
    lines=["ENGINES · closed baskets · net USDT"]
    for k,name in engines.items():
        r=b.get("engines",{}).get(k)
        if not r:
            lines.append(f"{k} {name} · 0 รอบ")
            continue
        pf=f'{r["gain"]/r["loss"]:.2f}' if r["loss"] else ("∞" if r["gain"] else "—")
        lines.append(f'{k} {name} ×{r["n"]} · WR {100*r["w"]/r["n"]:.1f}% · PF {pf} · {r["gain"]-r["loss"]:+.4f}')
    return "\n".join(lines)


class BasketGrid(wt.BasketGrid):
    version="3.2 MULTI"
    evaluate_signal=staticmethod(evaluate)
    process=staticmethod(advance)
