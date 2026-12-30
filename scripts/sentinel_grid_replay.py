"""Offline, deterministic Bitget 1m replay of Sentinel grid. No exchange orders.
Input JSON files named <TF>_<end>.json from Bitget history-candles; 200+ closed
warmup bars of 5m,15m,1H plus 1m data from the start of the first H1 bucket.
Minute opens are sampled instead of live 15s polls; stops win ambiguous bars.
Fees are charged at the configured taker rate; funding/slippage not modeled.
"""
import argparse
import bisect
from collections import Counter
from decimal import Decimal as D, ROUND_DOWN
import importlib.util
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import smart_grid_v11 as current


def read(folder, tf):
    bars={}
    for path in Path(folder).glob(tf+"_*.json"):
        for r in json.loads(path.read_text()):
            bar=[int(r[0]),*map(float,r[1:6])]
            if bar[0] in bars and bars[bar[0]]!=bar:
                raise ValueError(f"conflicting bars: {tf} {bar[0]}")
            bars[bar[0]]=bar
    return bars


def resample(minute, ms, native):
    groups={}
    for r in minute:
        groups.setdefault(r[0]//ms*ms,[]).append(r)
    out=dict(native)
    for t,rs in groups.items():
        if len(rs)==ms//60000 and rs[0][0]==t and rs[-1][0]==t+ms-60000:
            out.setdefault(t,[t,rs[0][1],max(r[2] for r in rs),min(r[3] for r in rs),rs[-1][4],sum(r[5] for r in rs)])
    return sorted(out.values())


def replay(mod, minute, timeframe, start, end, minimum=.0001, size_step=.0001, fee=.0006):
    b=dict(legs={},cash=300.,closed=0,cooldown=0)
    data={ms:(rows,[r[0] for r in rows]) for ms,rows in timeframe.items()}
    def hist(ms,t):
        rows,ts=data[ms]
        i=bisect.bisect_left(ts,t//ms*ms)
        return rows[max(0,i-200):i]
    previous=None
    sig=None
    trades=[]
    reasons=Counter()
    modes=Counter()
    peak=300.
    maxdd=0.
    maxopen=0
    def close(key,v,price,reason,t):
        sign=1 if v["side"]=="long" else -1
        entry=v["entry"]
        fees=v["qty"]*fee*(entry+price)
        pnl=v["qty"]*sign*(price-entry)-fees
        trades.append(dict(side=v["side"],entry=entry,exit=price,opened=v["opened"],closed=t,
                           reason=reason,net=pnl,fees=fees,trigger=v["trigger"]))
        b["cash"]+=pnl
        b["closed"]+=1
        del b["legs"][key]
        if reason!="TP":
            b["cooldown"]=max(b["cooldown"],t/1000+(3600 if reason=="SL" else 900))
    for r in minute:
        t,price=r[:2]
        if t<start:
            previous=r
            continue
        if t>=end:
            break
        bar=(t//300000-1)*300000
        if sig is None or sig["bar"]!=bar:
            sig=mod.indicators(hist(300000,t),hist(900000,t),hist(3600000,t),t)
            modes[sig["regime"]]+=1
        # Only prior minute's extrema; new trades cannot benefit from a prior bar.
        for key,v in list(b["legs"].items()):
            sign=1 if v["side"]=="long" else -1
            lo,hi=(previous[3],previous[2]) if previous and previous[0]>=v["opened"] else (price,price)
            stop=lo<=v["sl"] if sign==1 else hi>=v["sl"]
            take=hi>=v["tp"] if sign==1 else lo<=v["tp"]
            if stop:
                close(key,v,min(price,v["sl"]) if sign==1 else max(price,v["sl"]),"SL",t)
            elif take:
                close(key,v,v["tp"],"TP",t)
            elif mod.reversal(v["side"],sig):
                close(key,v,price,"STRUCTURE",t)
        if hasattr(mod,"arm"):
            mod.arm(b,sig,price)
        elif not b["legs"] and (b.get("bar")!=sig["bar"] or b.get("model")!="M5_RSI_TURN"):
            b.update(model="M5_RSI_TURN",anchor=sig["mid"],step=sig["step"],bar=sig["bar"],last=price)
        if t/1000<b["cooldown"]:
            pick,reason=None,"COOLDOWN"
        elif hasattr(mod,"entry_check"):
            pick,reason=mod.entry_check(b,sig,price)
        else:
            pick=mod.candidate(b,sig,price)
            reason="READY" if pick else "WAIT"
        b["last"]=price
        if pick:
            key,v=pick
            turn=sig["trigger"] in getattr(mod,"TURN_TRIGGERS",("OS_REBOUND","OB_REJECTION"))
            if turn and not hasattr(mod,"arm"):
                b["turn_bar"]=sig["bar"]
            lev=20
            equity=b["cash"]+sum((price-x["entry"])*x["qty"]*(1 if x["side"]=="long" else -1) for x in b["legs"].values())
            free=equity-sum(x["qty"]*x["entry"]/lev for x in b["legs"].values())
            # Bitget BTCUSDT price precision 0.1 and amount increment 0.0001.
            entry=round(v["level"],1)
            v["tp"],v["sl"]=round(v["tp"],1),round(v["sl"],1)
            sign=1 if v["side"]=="long" else -1
            risk=abs(entry-v["sl"])+entry*.0016
            base=min(20*lev/entry,free*.9*lev/entry,equity*mod.RISK/risk)
            qty=float((D(str(max(0,base)))/D(str(size_step))).to_integral_value(rounding=ROUND_DOWN)*D(str(size_step)))
            if not (sign*(v["tp"]-entry)>0 and sign*(entry-price)>=-1e-9 and sign*(price-v["sl"])>0):
                reason="PRICE_OUTSIDE_ENTRY"
            elif qty<minimum or qty*entry<5:
                reason="SIZE_BELOW_MINIMUM"
            else:
                b["legs"][key]=dict(v,qty=qty,entry=price,opened=t,trigger=sig["trigger"])
                if turn:
                    b["turn_bar"]=sig["bar"]
                b["first_entry_bar"]=sig["bar"]
                reason="ENTRY"
        reasons[reason]+=1
        equity=b["cash"]+sum((price-v["entry"])*v["qty"]*(1 if v["side"]=="long" else -1) for v in b["legs"].values())
        peak=max(peak,equity)
        maxdd=max(maxdd,(peak-equity)/peak)
        maxopen=max(maxopen,len(b["legs"]))
        previous=r
    if previous is None:
        raise ValueError("no minute data")
    equity=b["cash"]+sum((previous[4]-v["entry"])*v["qty"]*(1 if v["side"]=="long" else -1) for v in b["legs"].values())
    def metrics(ts):
        gains=sum(x["net"] for x in ts if x["net"]>0)
        losses=-sum(x["net"] for x in ts if x["net"]<0)
        return dict(closed=len(ts),wins=sum(x["net"]>0 for x in ts),losses=sum(x["net"]<0 for x in ts),
                    win_rate=round(100*sum(x["net"]>0 for x in ts)/len(ts),2) if ts else None,
                    net=round(gains-losses,4),pf=round(gains/losses,3) if losses else None,
                    fees=round(sum(x["fees"] for x in ts),4),
                    exit_reasons=dict(Counter(x["reason"] for x in ts)),triggers=dict(Counter(x["trigger"] for x in ts)))
    half=start+(end-start)//2
    return dict(**metrics(trades),cash=round(b["cash"],4),equity=round(equity,4),dd_pct=round(maxdd*100,4),
                open=len(b["legs"]),max_open=maxopen,modes=dict(modes),minute_reasons=dict(reasons),
                by_trigger={trigger:metrics([x for x in trades if x["trigger"]==trigger]) for trigger in sorted({x["trigger"] for x in trades})},
                first_half=metrics([x for x in trades if x["closed"]<half]),
                second_half=metrics([x for x in trades if x["closed"]>=half]))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--start",type=int,required=True)
    p.add_argument("--end",type=int,required=True)
    p.add_argument("--baseline")
    args=p.parse_args()
    minute=sorted(read(args.data,"1m").values())
    expected=list(range(args.start//3600000*3600000,args.end,60000))
    if [r[0] for r in minute]!=expected:
        raise ValueError("minute data incomplete or wrong range")
    tfs={ms:resample(minute,ms,read(args.data,tf)) for tf,ms in [("5m",300000),("15m",900000),("1H",3600000)]}
    out={"start":args.start,"end":args.end,"minute_bars":len(minute),"v1_1":replay(current,minute,tfs,args.start,args.end)}
    if args.baseline:
        spec=importlib.util.spec_from_file_location("trading.grid_baseline",args.baseline)
        old=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        out["v1_0"]=replay(old,minute,tfs,args.start,args.end)
    print(json.dumps(out,indent=2))
if __name__=="__main__":
    main()
