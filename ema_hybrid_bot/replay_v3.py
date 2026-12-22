"""Research-only OHLCV replay; no exchange client/network/order calls.

Input Bitget public history-candles JSON arrays, sorted internally.
Use completed candles, enter next open, conservative stop-first intrabar policy.
Reports closed trades only and remaining open positions separately.
"""
import argparse
import json
import importlib.util
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"hma_bot"))
spec = importlib.util.spec_from_file_location("_ema_replay_strategy", Path(__file__).with_name("strategy.py"))
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
EMAHybridProStrategy = module.EMAHybridProStrategy
from adaptive_v2 import quote_ok
from adaptive_v31b import quote_distance_limit
from adaptive_v22 import execution_quality
from fx_session import fx_entry_session

FEE = 0.0006


def read(path):
    raw = json.loads(path.read_text())
    d = pd.DataFrame([r[:6] for r in raw], columns=["ts","open","high","low","close","volume"]).astype(float)
    d.index = pd.to_datetime(d.pop("ts"), unit="ms", utc=True)
    return d.sort_index()[~d.sort_index().index.duplicated(keep="last")]


def replay(args):
    directory, sym, variant, bars, cutoff = args
    version = "V3.0" if variant=="V3.0+OBV" else variant
    from adaptive_v3 import AdaptiveV3Router
    original_volume=AdaptiveV3Router._volume_score
    if variant=="V3.0+OBV":
        def ablation(self,frame,rv,side):
            obv=(np.sign(frame.close.diff().fillna(0))*frame.volume).cumsum()
            signal=obv.ewm(span=20,adjust=False).mean()
            align=(obv.iloc[-1]>signal.iloc[-1]) if side=="long" else (obv.iloc[-1]<signal.iloc[-1])
            base=15 if rv>=1.5 else 10 if rv>=1 else 5 if rv>=.7 else 0
            return round(base*2/3)+5*int(align)
        AdaptiveV3Router._volume_score=ablation
    os.environ["EMA_STRATEGY_VERSION"] = version
    s = EMAHybridProStrategy()
    # Vectorize the identical unique-extreme centered pivot comparison for replay speed.
    # Verify against the production function on each asset before replay.
    from smc_ict import SMCICTPlanner
    original = SMCICTPlanner._pivots
    cached_frame, cached_result = None, None
    def cached(self, frame):
        nonlocal cached_frame, cached_result
        if cached_frame is frame:
            return cached_result
        cached_frame = frame
        n=self.swing
        highs,lows=[],[]
        if len(frame)>2*n:
            for name, out, reducer in (("high",highs,np.max),("low",lows,np.min)):
                arr=frame[name].to_numpy(dtype=float)
                w=np.lib.stride_tricks.sliding_window_view(arr,2*n+1)
                center=w[:,n]
                mask=(center==reducer(w,axis=1)) & ((w==center[:,None]).sum(axis=1)==1)
                out.extend((int(i+n),float(center[i])) for i in np.flatnonzero(mask))
        cached_result=highs,lows
        return cached_result
    SMCICTPlanner._pivots = cached
    d, h = read(directory/f"{sym}_15m.json"), read(directory/f"{sym}_1H.json")
    d=d.loc[d.index+pd.Timedelta(minutes=15)<=pd.Timestamp(cutoff)]
    h=h.loc[h.index+pd.Timedelta(hours=1)<=pd.Timestamp(cutoff)]
    probe = SMCICTPlanner()
    sample = d.iloc[:300]
    assert cached(probe,sample)==original(probe,sample), "pivot equivalence failed"
    state, pos = {}, None
    trades, blocks, setups = [], Counter(), Counter()
    cooldown = pd.Timestamp(0, tz="UTC")
    start = max(300, len(d)-bars)
    for i in range(start, len(d)):
        now, b = d.index[i], d.iloc[i]
        if pos is None and now >= cooldown and (sym not in {"XAUUSDT","CLUSDT"} or fx_entry_session(now.to_pydatetime()).entries_allowed):
            m15, h1 = d.iloc[i-300:i].copy(), h.loc[h.index+pd.Timedelta(hours=1)<=now].tail(300)
            m15.attrs["symbol"] = sym
            s.bind_v22_state(sym,state)
            sig = s.generate_entry(h1,h1,m15,m15)
            status = s.last_engine_status
            blocks[status.get("arbitration","UNKNOWN")] += 1
            if sig is not None:
                side = sig.side.value.lower()
                sign = 1 if side == "long" else -1
                entry, stop = float(b.open), float(sig.stop_loss)
                orig, atr = float(sig.entry_price), float(sig.atr15)
                if version == "V1":
                    stop = entry-sign*abs(orig-stop)
                elif not quote_ok(entry,orig,status["ema13" if version in {"V2.2","V3.0","V3.1B"} else "ema9"],atr,stop,side,ema_distance=quote_distance_limit(status.get("trigger")) if version=="V3.1B" else .8):
                    blocks["QUOTE_BLOCK"] += 1
                    continue
                risk = sign*(entry-stop)
                if risk <= 0:
                    continue
                if version in {"V2.2","V3.0","V3.1B"}:
                    _, reason = execution_quality({"bid":entry*0.9999,"ask":entry*1.0001},entry,stop,side,FEE)
                    if reason != "PASS":
                        blocks[reason] += 1
                        continue
                    if version in {"V3.0","V3.1B"}: state["consumed_event"]=status["event"]
                    else: state["consumed_wave"] = status["wave"]
                setups[status.get("trigger","LEGACY")]+=1
                pos = dict(side=side,sign=sign,entry=entry,stop=stop,risk=risk,qty=400/entry,tid=False,pnl=-400*FEE)
        if pos is None:
            continue
        e, k, sg, risk = pos["entry"],pos["stop"],pos["sign"],pos["risk"]
        tp1, tp2 = e+sg*1.22*risk, e+sg*1.68*risk
        adverse, favorable = (b.low,b.high) if sg==1 else (b.high,b.low)
        def exit_qty(px, ratio):
            qty = pos["qty"]*ratio
            pos["pnl"] += qty*(sg*(px-e)-px*FEE)
        # Stop first if bar can hit both; gap beyond stop filled at open.
        closed = False
        if sg*(adverse-k)<=0:
            px = float(b.open) if sg*(b.open-k)<0 else k
            exit_qty(px,0.3 if pos["tid"] else 1.0)
            closed=True
        else:
            if not pos["tid"] and sg*(favorable-tp1)>=0:
                exit_qty(tp1,0.7)
                pos.update(tid=True,stop=e+sg*0.15*risk)
            if sg*(favorable-tp2)>=0:
                exit_qty(tp2,0.3)
                closed=True
            elif pos["tid"] and sg*(adverse-pos["stop"])<=0:
                # Conservative possible same-bar reversal after TP1.
                exit_qty(pos["stop"],0.3)
                closed=True
        if closed:
            trades.append(pos["pnl"])
            close_time=now+pd.Timedelta(minutes=15)
            state["last_close"]={"side":pos["side"],"time_ms":int(close_time.timestamp()*1000)}
            state.pop("pending",None)
            cooldown=close_time+pd.Timedelta(minutes=30)
            pos=None
    SMCICTPlanner._pivots = original
    AdaptiveV3Router._volume_score=original_volume
    equity=np.r_[0.,np.cumsum(trades)]
    drawdown=float(np.max(np.maximum.accumulate(equity)-equity))
    return dict(symbol=sym,version=variant,from_utc=str(d.index[start]),to_utc=str(d.index[-1]+pd.Timedelta(minutes=15)),
                trades=len(trades),wins=sum(x>0 for x in trades),net=round(sum(trades),4),
                gross_wins=round(sum(x for x in trades if x>0),4),gross_losses=round(-sum(x for x in trades if x<0),4),
                closed_trade_dd=round(drawdown,4),open=int(pos is not None),decisions=dict(blocks),setups=dict(setups))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--bars",type=int,default=400)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--cutoff",required=True)
    p.add_argument("--versions",nargs="+",default=["V1","V2.2","V3.0","V3.0+OBV"])
    args=p.parse_args()
    jobs=[(args.directory,s,v,args.bars,args.cutoff) for s in ("BTCUSDT","SOLUSDT","XAUUSDT","CLUSDT") for v in args.versions]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(replay,jobs):
            print(json.dumps(result),flush=True)
