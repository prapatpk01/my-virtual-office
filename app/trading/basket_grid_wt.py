"""Closed M5 WaveTrend reversal entries on the classic V3.2 paper book."""
from . import basket_grid as classic
from .grid_patterns import detect

RULE = ("V3.2 WT PAPER | WT 10/21/4 cross from ±53 | H1 + discount/premium vs UTC VWAP "
        "| last 3 bars demand/supply, hammer/star or sweep | 5 equal legs | "
        "1-2 net >0.45R or profitable VWAP return | 3-5 net >0 | risk 0.3%")


def wave(rows):
    mean=dev=wt=0.
    series=[]
    for i,(_,o,h,l,c,*_) in enumerate(rows):
        x=(h+l+c)/3
        if not i:
            mean=x
        mean+=(x-mean)*2/11
        dev+=(abs(x-mean)-dev)*2/11
        ci=(x-mean)/(.015*dev) if dev else 0.
        wt+=(ci-wt)*2/22
        series.append(wt)
        yield wt,sum(series[-4:])/min(i+1,4)


def session_vwap(rows,period=300000):
    start=rows[-1][0]//86400000*86400000
    session=[x for x in rows if x[0]>=start]
    if any(x[0]!=start+i*period for i,x in enumerate(session)):
        return None
    volume=sum(x[5] for x in session)
    return sum((x[2]+x[3]+x[4])*x[5]/3 for x in session)/volume if volume>0 else None


def evaluate(s,rows):
    (prev,slow),(wt,avg)=list(wave(rows))[-2:]
    vwap=session_vwap(rows,s.get("bar_ms",300000))
    s.update(wt=wt,wt2=avg,vwap=vwap,patterns=[],trigger="WAIT_WT")
    if s["atr"]<=0 or s.get("detail")=="VOLATILITY_GUARD":
        s["trigger"]="VOLATILITY_GUARD"
        return
    if vwap is None:
        s["trigger"]="WAIT_VWAP"
        return
    for d,side in ((1,"LONG"),(-1,"SHORT")):
        if s["hour"] not in (side,"RANGE") or d*prev>=-53:
            continue
        if not (d*(prev-slow)<=0<d*(wt-avg) and d*(vwap-rows[-1][4])>0):
            continue
        s["trigger"]="WAIT_CONFIRM"
        for offset in range(3):
            recent=rows[:len(rows)-offset]
            for name,direction in detect(recent,s):
                if direction==side and name in ("DEMAND","SUPPLY","HAMMER","SHOOTING_STAR","LIQ_SWEEP","SWEEP_MSS"):
                    s["trigger"]="WT_"+name+"_"+side
                    s["patterns"]=[s["trigger"]]
                    return


def advance(b,s,p,now,*,max_legs=classic.DEFAULT_MAX_LEGS,vwap_min_r=0.,grid_plan=None):
    b["wt_mode"]=True
    a=b.get("basket")
    target=s.get("vwap") if a and a.get("wt") else None
    if target is not None and a["d"]*(target-a["fills"][0])<=0:
        target=None
    event=classic.advance(b,s,p,now,vwap=target,max_legs=max_legs,vwap_min_r=vwap_min_r,grid_plan=grid_plan)
    if event.startswith("OPEN_"):
        b["basket"]["wt"]=True
    b["wt_vwap"]=s.get("vwap")
    return event


class BasketGrid(classic.BasketGrid):
    version="3.2 WT"
    m5_count=288
    evaluate_signal=staticmethod(evaluate)
    process=staticmethod(advance)
