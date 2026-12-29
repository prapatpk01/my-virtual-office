"""PAPER-only Trend Hunter Primary candidate and independent dual shadow ledger."""
from __future__ import annotations
import json, math, os, time
import pandas as pd
from primary_selective import evaluate_primary_selective, evaluate_first_valid
from trend_hunter_v22.core import Candle

VERSION = "DUAL_FIRST_VALID_PAPER"
SELECTIVE_VERSION = "DUAL_SELECTIVE_PAPER"

def configured_version():
    policy=os.getenv("EMA_DUAL_POLICY","FIRST_VALID").strip().upper()
    if policy not in ("FIRST_VALID","SELECTIVE"):
        raise ValueError("EMA_DUAL_POLICY must be FIRST_VALID or SELECTIVE")
    return SELECTIVE_VERSION if policy=="SELECTIVE" else VERSION

def is_selective(bot):
    return getattr(bot,"active_policy",VERSION)==SELECTIVE_VERSION

SHADOW_FEE = .0007  # per-side fee + execution reserve; funding not modeled

def root(symbol):
    return symbol.upper().split('/')[0].removesuffix('USDT')

def closed_candles(frame, minutes, as_of):
    return [Candle(int(t.timestamp())+minutes*60,float(row.open),float(row.high),
                   float(row.low),float(row.close))
            for t,row in frame.iterrows() if int(t.timestamp())+minutes*60 <= as_of]

def quote(ticker):
    try:
        x,b,a = (float(ticker[k]) for k in ('last','bid','ask'))
        if all(math.isfinite(i) for i in (x,b,a)) and 0<b<=a and x>0:
            return x,b,a
    except (KeyError, TypeError, ValueError): pass
    return None

def plan(entry, risk, side, tp2_r=1.68):
    d = 1 if side == 'long' else -1
    sl, tp1, tp2 = entry-d*risk,entry+d*1.22*risk,entry+d*tp2_r*risk
    if not all(math.isfinite(i) and i>0 for i in (entry,risk,sl,tp1,tp2)):
        raise ValueError('invalid TH geometry')
    return sl,tp1,tp2

async def frames(bot,symbol):
    native15,_,native1h,_ = await bot._entry_frames(symbol)
    if root(symbol)=='CL':
        import asyncio
        hbars,hctx=await asyncio.gather(bot._frame(symbol,'30m',30,300),bot._frame(symbol,'2h',120,300))
        return native15,native1h,hbars,hctx,30,120
    return native15,native1h,native15,native1h,15,60

def evaluate(bot,symbol,data,ticker,as_of,st,secondary):
    m,h,b,c,step,ctx=data
    px,bid,ask=quote(ticker)
    evaluator=evaluate_primary_selective if is_selective(bot) else evaluate_first_valid
    return evaluator(bot.strat,symbol,h,m,closed_candles(b,step,as_of),
        closed_candles(c,ctx,as_of),as_of=as_of,price=px,bid=bid,ask=ask,
        native_state=st.get('v31b'),hunter_state=st.get('hunter'),
        allow_secondary=secondary)

def _number(value, places=2):
    """Display only; missing or non-finite values are never shown as zero."""
    try:
        x=float(value)
        return f"{x:,.{places}f}" if math.isfinite(x) else "N/A"
    except (TypeError, ValueError, OverflowError):
        return "N/A"

def scan_details(result, data, q, as_of, selective=False):
    """Use the already evaluated closed-bar diagnostics, without rescanning."""
    from datetime import datetime, timezone
    hs=getattr(result, 'hunter_status', None) or {}
    signal=getattr(result, 'hunter_signal', None)
    h=hs.get('diagnostics') or getattr(signal, 'diagnostics', None) or {}
    n=getattr(result, 'native_status', None) or {}
    nv,hv=result.votes
    side=lambda v: {1:'LONG', -1:'SHORT', 0:'NEUTRAL'}.get(v, 'N/A')
    num=_number
    val=lambda d,k,places=2: num(d.get(k),places)
    flag=lambda v: ('YES' if v else 'NO') if v is not None else 'N/A'
    step,ctx=data[4:6]
    stamp=datetime.fromtimestamp(as_of,timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    px,bid,ask=q
    score=val(h,'quality_score',0)
    return (
        f"{stamp} | Px={num(px,4)} | Spread={(ask-bid)/px*10000:.2f}bps | CLOSED bars | TH={step}M/{ctx//60}H EMA=15M/1H",
        f"V2.2 PRIORITY | Bias={side(hv.bias)} | Candidate={side(hv.candidate)} | ContextStrong={flag(hv.strong)} | Ready={flag(hv.ready)} | Reason={hs.get('reason','N/A')} | "
        f"Context EMA21/55={val(h,'context_ema21',4)}/{val(h,'context_ema55',4)} | EMA9/30/50={val(h,'ema_fast',4)}/{val(h,'ema_exit',4)}/{val(h,'ema_signal',4)} | "
        f"ADX={val(h,'adx')}/{20 if step==30 else 16} | ATR={val(h,'atr',4)} | BOS={side(h.get('bos_direction'))} | "
        f"Pullback={flag(h.get('pullback_candidate'))} | Score={score}/80 | RSI={val(h,'rsi14')} | "
        f"CHOP={val(h,'chop')} | CostR={val(h,'cost_r',3)}/0.25 | DistATR={val(h,'ema30_distance_atr')}/1.20",
        f"V3.1B {'SELECTIVE/VETO' if selective else 'INDEPENDENT'} | Bias={side(nv.bias)} | Strong={flag(nv.strong)} | Ready={flag(nv.ready)} | EntryVote={side(nv.candidate)} | "
        f"Status={n.get('arbitration','N/A')} | Trigger={n.get('trigger','N/A')} | Score={val(n,'score',0)}/75 | SetupMin={val(n,'threshold',0)} | "
        f"WMA10/20={val(n,'wma10_1h',4)}/{val(n,'wma20_1h',4)} | EMA13={val(n,'ema13',4)} | "
        f"ADX={val(n,'adx')}/22 | CHOP={val(n,'chop')}/55 | DI+/-={val(n,'pdi')}/{val(n,'mdi')} | "
        f"ROC={val(n,'roc',3)}% | RVOL={val(n,'rvol')}x | Structure={n.get('structure','N/A')} | OB={flag(n.get('ob_near'))}",
    )

class ShadowLedger:
    """Separate hypothetical portfolio, never touches host balances or client orders.
    Uses observed last quotes, estimated costs, no funding; misses intra-poll moves.
    """
    def __init__(self,path):
        self.path=path
        try:
            with open(path) as f:self.data=json.load(f)
            if self.data.get('version')!=1:raise ValueError('shadow schema')
        except FileNotFoundError:
            self.data=dict(version=1,balance=300.,positions={},states={},closed=[],started=int(time.time()))
    def save(self):
        os.makedirs(os.path.dirname(self.path),exist_ok=True)
        tmp=self.path+'.tmp'
        with open(tmp,'w') as f:json.dump(self.data,f,allow_nan=False)
        os.replace(tmp,self.path)
    def state(self,s):return self.data['states'].setdefault(s,{})
    def mark(self,s,px,now):
        p=self.data['positions'].get(s)
        if not p:return
        d=p['d'];r=p['risk']
        def sell(q):
            # Market exits at the observed quote (not idealized target price).
            gain=q*(d*(px-p['entry'])-SHADOW_FEE*px)
            self.data['balance']+=gain;p['net']+=gain;p['remain']-=q
        sl_hit=d*(px-p['sl'])<=0
        changed=False
        if not sl_hit and not p['trim'] and d*(px-p['tp1'])>=0:
            sell(p['qty']*.7);p['trim']=True;p['sl']=p['entry']+d*.15*r;changed=True
        if sl_hit or d*(px-p['tp2'])>=0:
            sell(p['remain'])
            self.data['closed'].append(dict(symbol=s,engine=p['engine'],entry=p['entry'],exit=px,net=p['net'],ts=now,reason='TP2' if not sl_hit else 'LOCK' if p['trim'] else 'SL'))
            del self.data['positions'][s]
            st=self.state(s);st['last_exit']=now
            if p['engine']=='TH_V22':st.setdefault('hunter',{})['last_exit_ts']=now
            self.save();return
        if changed:self.save()
    def open(self,s,engine,entry,sl,tp1,tp2,d,now,event):
        if s in self.data['positions'] or len(self.data['positions'])>=2:return False
        # Conservative cash-based available margin; no cross-margin floating profit.
        if self.data['balance'] < 20*(len(self.data['positions'])+1)+400*SHADOW_FEE:return False
        st=self.state(s)
        if now-st.get('last_exit',0)<1800:return False
        q=400/entry;fee=400*SHADOW_FEE
        self.data['balance']-=fee
        self.data['positions'][s]=dict(engine=engine,entry=entry,sl=sl,tp1=tp1,tp2=tp2,d=d,risk=abs(entry-sl),qty=q,remain=q,net=-fee,trim=False,opened=now)
        if engine=='EMA_V31B':st.setdefault('v31b',{})['consumed_event']=event
        else:st.setdefault('hunter',{})['last_entry_ts']=now
        self.save();return True
    def summary(self):
        rows=self.data['closed'];wins=sum(x['net']>0 for x in rows);net=sum(x['net'] for x in rows)
        ema=[x for x in rows if x['engine']=='EMA_V31B']
        return (f"SHADOW: TH + Selective EMA (separate $300 ledger)\n"
                f"Open {len(self.data['positions'])} | Closed {len(rows)} | Wins {wins} | Net closed {net:+.2f}\n"
                f"EMA secondary: {len(ema)} closes | Net {sum(x['net'] for x in ema):+.2f}\n"
                f"Wallet {self.data['balance']:.2f} | estimated fee/slippage, funding not modeled; not primary stats.")
