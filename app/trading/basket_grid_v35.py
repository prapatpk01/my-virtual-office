"""V3.5 PAPER: M5 MACD and volume-confirmed Donchian retests."""
from . import basket_grid_v34 as prior
from .basket_grid_v34 import analytics
from .grid_patterns import detect
from .smart_grid import ema

RULE = ("V3.5 PAPER | M5 MACD 12/26/9 + Donchian 20 volume retest + EMA/SMC | "
        "5 equal legs | adaptive ATR | structure exits | risk budget 0.3% | /setups")


def macd(closes):
    fast=slow=closes[0]
    signal=0.
    for c in closes:
        fast+=(c-fast)*2/13
        slow+=(c-slow)*2/27
        line=fast-slow
        signal+=(line-signal)*.2
        yield line,signal,line-signal


def retest(rows,d,atr):
    # First touch within four bars after a higher-than-average volume breakout.
    for j in range(len(rows)-2,max(19,len(rows)-6),-1):
        window=rows[j-20:j]
        level=max(d*x[2 if d==1 else 3] for x in window)
        if d*rows[j][4]<=level or rows[j][5]<=sum(x[5] for x in window)/20:
            continue
        wick=3 if d==1 else 2
        if any(d*x[wick]<=level+.15*atr for x in rows[j+1:-1]):
            continue
        last=rows[-1]
        if abs(d*last[wick]-level)<=.15*atr and d*last[4]>max(level,d*last[1]):
            return True
    return False


def evaluate_entries(s,rows):
    closes=[x[4] for x in rows]
    prev,current=list(macd(closes))[-2:]
    line,signal,hist=current
    s.update(macd=line,signal_line=signal,hist=hist,patterns=[],trigger="WAIT_MACD")
    if s["atr"]<=0 or s.get("detail")=="VOLATILITY_GUARD":
        s["trigger"]="VOLATILITY_GUARD"
    elif s["hour"] not in ("LONG","SHORT","RANGE"):
        s["trigger"]="WAIT_H1"
    else:
        hits=[]
        fast,mid,_=s["ema"]
        old=ema(closes[:-1],9)-ema(closes[:-1],21)
        for d,side in ((1,"LONG"),(-1,"SHORT")):
            if s["hour"] not in ("RANGE",side):
                continue
            if retest(rows,d,s["atr"]):
                hits.append(("DC20_RETEST",side))
            if d*prev[2]<=0<d*hist and (s["hour"]==side or d*line<0):
                hits.append(("MACD_CROSS",side))
            if s["hour"]=="RANGE":
                if d*(mid-closes[-1])>=max(.002*mid,.85*s["atr"]) and d*(hist-prev[2])>0:
                    hits.append(("BAND",side))
            elif d*old<=0<d*(fast-mid) and d*hist>0:
                hits.append(("EMA_CROSS",side))
        hits.extend((name,side) for name,side in detect(rows,s) if name!="IFVG")
        s["patterns"]=[name+"_"+side for name,side in hits]
        if hits:
            s["trigger"]="CONFLICT" if len({side for _,side in hits})>1 else s["patterns"][0]


def evaluate(s,rows):
    evaluate_entries(s,rows)
    prior.guard(s,rows)


def advance(b,s,p,now):
    b["macd_mode"]=True
    return prior.advance(b,s,p,now)


class BasketGrid(prior.BasketGrid):
    version="3.5"
    evaluate_signal=staticmethod(evaluate)
    process=staticmethod(advance)
