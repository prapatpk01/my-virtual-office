"""Single-symbol conservative OHLC research harness, no exchange calls.
Usage: PYTHONPATH=app python scripts/quant_backtest.py BTC_15m.csv --start-ms 1790000000000
CSV columns: timestamp (UTC epoch ms),open,high,low,close,volume.
Signals/fills observed only at bar closes; stop wins ambiguity, gap adverse.
Not a tick-level reproduction; run different contiguous out-of-sample files.
"""
import argparse
import asyncio
import csv
import json
from unittest.mock import patch
from trading.strategies.sentinel_quant_strategy import Bar, TF, FEE, EXEC_RESERVE
from trading.strategies import sentinel_quant_strategy as v22, sentinel_quant_v21_reference as v21
from trading.strategies.base import SignalType

def aggregate_hour(bars):
    groups={}
    for b in bars:
        groups.setdefault(b.timestamp//(4*TF)*4*TF,[]).append(b)
    return [Bar(t,v[0].open,max(b.high for b in v),min(b.low for b in v),v[-1].close,sum(b.volume for b in v))
            for t,v in sorted(groups.items()) if len(v)==4 and all(b.timestamp==t+i*TF for i,b in enumerate(v))]

def run(bars,start_ms=0,fee_multiplier=1.,symbol="CSV",version="2.2"):
    model=v21 if version=="2.1" else v22
    bars=sorted(bars,key=lambda b:b.timestamp)
    if len({b.timestamp for b in bars})!=len(bars):
        raise ValueError("Duplicate timestamps")
    h=aggregate_hour(bars)
    st=model.SentinelQuantStrategy(symbol)
    cash=peak=1000.; dd=0.; trades=[]; pos=None
    fee=FEE*fee_multiplier
    def book(px,amount):
        nonlocal cash
        pnl=(px-pos["entry"])*amount*pos["sign"]-(pos["entry"]+px)*amount*fee-EXEC_RESERVE*pos["entry"]*amount
        cash+=pnl;pos["pnl"]+=pnl;pos["amount"]-=amount
    for i,b in enumerate(bars):
        now=b.timestamp+TF+2000
        if now<start_ms:continue
        with patch("trading.strategies.sentinel_quant_strategy.time.time",return_value=now/1000):
            if pos:
                sign=pos["sign"]
                sl,tp=pos["sl"],pos["tp"]
                stop=b.low<=sl if sign==1 else b.high>=sl
                target=b.high>=tp if sign==1 else b.low<=tp
                reason=None
                if stop:
                    px=min(sl,b.open) if sign==1 else max(sl,b.open);reason="SL"
                else:
                    # For expansion, never credit the whole size at TP2
                    # if TP1 would have already taken half. Stop first on
                    # ambiguous OHLC paths, including a new lock.
                    t1=pos.get("tp1")
                    partial_due = t1 is not None and not st._tp1_done and (b.high>=t1 if sign==1 else b.low<=t1)
                    if partial_due:
                        u=st.tick_open_position(t1)
                        if u and u.action=="partial_tp":
                            book(t1,pos["amount"]*u.close_pct)
                            pos["sl"]=u.new_sl
                            if (b.low<=u.new_sl if sign==1 else b.high>=u.new_sl):
                                px=u.new_sl;reason="LOCKED_SL"
                    if not reason and target:
                        px=tp;reason="TP"
                    elif not reason and not partial_due:
                        u=st.tick_open_position(b.close)
                        if u and u.action=="close":px=b.close;reason=u.reason
                        elif u and u.action=="move_sl":pos["sl"]=u.new_sl
                if reason:
                    book(px,pos["amount"])
                    trades.append(dict(module=pos["module"],pnl_usd=pos["pnl"],pnl_r=pos["pnl"]/pos["risk"],reason=reason))
                    st.record_closed_trade(px,reason);pos=None
            hs=[x for x in h if x.timestamp+4*TF<=now-1500][-100:]
            sig=asyncio.run(st.analyze(bars[max(0,i-299):i+1],b.close,{"1h":hs}))
            if not pos and sig.type!=SignalType.HOLD:
                m=sig.metadata;side="long" if sig.type==SignalType.BUY else "short"
                e,sl,tp=m["limit_price"],m["stop_loss"],m["take_profit"]
                rr=model.net_rr(e,sl,tp,side,m.get("tp1_price"),fee=fee,trim=m.get("tp1_close_pct",.5))
                a=model.risk_size(e,sl,cash,cash,20,fee)
                if a<=0 or rr<model.min_net_rr(m["selected_strategy"]):
                    st.cancel_pending_entry();continue
                pos=dict(entry=e,sl=sl,tp=tp,tp1=m.get("tp1_price"),amount=a,sign=1 if side=="long" else -1,module=m["selected_strategy"],risk=a*abs(e-sl),pnl=0.)
                st.attach_existing_position(side,e,sl,tp)
                st.restore_quant_position(dict(module=pos["module"],ts=now,sl=sl,tp1=m.get("tp1_price"),risk_price=abs(e-sl),tp1_hit=False,tp1_close_pct=m.get("tp1_close_pct")))
            equity=cash+((b.close-pos["entry"])*pos["amount"]*pos["sign"]-(pos["entry"]+b.close)*pos["amount"]*fee if pos else 0)
            peak=max(peak,equity);dd=max(dd,(peak-equity)/peak)
    from trading.sentinel_stats import metrics,group
    return {"mode":"OHLC_SINGLE_SYMBOL_RESEARCH","version":version,"bars":len(bars),"fee_multiplier":fee_multiplier,
            "closed":metrics(trades),"by_module":group(trades,lambda t:t["module"]),
            "cash":cash,"max_drawdown_pct":dd*100,"open_at_end":bool(pos)}

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv");parser.add_argument("--start-ms",type=int,default=0)
    parser.add_argument("--symbol",default="CSV")
    parser.add_argument("--version", choices=["2.1","2.2","compare"],default="compare")
    parser.add_argument("--fee-multiplier",type=float,default=1.)
    args=parser.parse_args()
    if args.fee_multiplier<1:parser.error("fee multiplier must be >=1")
    with open(args.csv,newline="") as f:
        data=[Bar(int(r["timestamp"]),*[float(r[k]) for k in ("open","high","low","close","volume")]) for r in csv.DictReader(f)]
    versions=["2.1","2.2"] if args.version=="compare" else [args.version]
    print(json.dumps({v:run(data,args.start_ms,args.fee_multiplier,args.symbol,v) for v in versions},indent=2))
