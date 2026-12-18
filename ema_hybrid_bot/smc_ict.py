"""SMC/ICT planner using 15M structure, POI, sweep and MSS analysis."""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class SMCPlan:
    side: str
    entry: float
    stop: float
    target: float
    atr: float
    bias: str
    poi: str
    trigger: str
    reason: str
    poi_age_bars: int


class SMCICTPlanner:
    """15M swing structure + fresh 15M POI + 15M sweep/MSS -> OTE LIMIT."""
    def __init__(self, swing=3, atr_len=14, ote_low=0.62, ote_high=0.79,
                 sl_buffer_atr=0.20, max_poi_age=80):
        self.swing = max(2, int(swing))
        self.atr_len = max(5, int(atr_len))
        self.ote_low, self.ote_high = float(ote_low), float(ote_high)
        self.sl_buffer_atr = float(sl_buffer_atr)
        self.max_poi_age = max(10, int(max_poi_age))

    @staticmethod
    def _valid(df, minimum=30):
        return df is not None and len(df) >= minimum and {"open","high","low","close"}.issubset(df.columns)

    def _pivots(self, df):
        highs, lows = [], []
        n = self.swing
        for i in range(n, len(df)-n):
            wh, wl = df.high.iloc[i-n:i+n+1].astype(float), df.low.iloc[i-n:i+n+1].astype(float)
            hi, lo = float(df.high.iloc[i]), float(df.low.iloc[i])
            if hi >= float(wh.max()) and int((wh == hi).sum()) == 1: highs.append((i,hi))
            if lo <= float(wl.min()) and int((wl == lo).sum()) == 1: lows.append((i,lo))
        return highs,lows

    def _structure_bias(self, m15):
        """Determine HH/HL or LH/LL structure exclusively from closed 15M candles."""
        highs,lows=self._pivots(m15)
        if len(highs)<2 or len(lows)<2: return None
        h0,h1v=float(highs[-2][1]),float(highs[-1][1])
        l0,l1v=float(lows[-2][1]),float(lows[-1][1])
        close=float(m15.close.iloc[-1])
        if h1v>h0 and l1v>l0 and close>l1v: return "long"
        if h1v<h0 and l1v<l0 and close<h1v: return "short"
        return None

    @staticmethod
    def _atr(df,n):
        h,l,c=df.high.astype(float),df.low.astype(float),df.close.astype(float)
        pc=c.shift()
        tr=pd.concat([h-l,(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1)
        v=tr.ewm(alpha=1/n,adjust=False,min_periods=n).mean().iloc[-1]
        return float(v) if pd.notna(v) else 0.0

    def _poi(self,m15,side,current,atr):
        """Find fresh, unmitigated 15M order blocks and fair-value gaps only."""
        candidates=[]
        for name,df in (("15M",m15),):
            start=max(2,len(df)-self.max_poi_age)
            for i in range(start,len(df)-1):
                o,c=float(df.open.iloc[i]),float(df.close.iloc[i])
                nxt=df.iloc[i+1]
                bull=float(nxt.close)>float(nxt.open) and float(nxt.close)>float(df.high.iloc[i-1])
                bear=float(nxt.close)<float(nxt.open) and float(nxt.close)<float(df.low.iloc[i-1])
                if (side=="long" and c<o and bull) or (side=="short" and c>o and bear):
                    lo,hi=min(o,c),max(o,c)
                    later=df.iloc[i+2:]
                    touched=len(later)>0 and ((later.low.astype(float)<=hi)&(later.high.astype(float)>=lo)).any()
                    if not touched: candidates.append((i,name,"OB",lo,hi))
            for i in range(start,len(df)):
                if side=="long": lo,hi=float(df.high.iloc[i-2]),float(df.low.iloc[i])
                else: lo,hi=float(df.high.iloc[i]),float(df.low.iloc[i-2])
                if hi<=lo: continue
                later=df.iloc[i+1:]
                touched=len(later)>0 and ((later.low.astype(float)<=hi)&(later.high.astype(float)>=lo)).any()
                if not touched: candidates.append((i,name,"FVG",lo,hi))
        nearby=[]
        for item in candidates:
            lo,hi=item[3],item[4]
            dist=0.0 if lo<=current<=hi else min(abs(current-lo),abs(current-hi))
            if dist<=2.0*atr: nearby.append((item,dist))
        if not nearby: return None
        item,_=min(nearby,key=lambda p:(p[1],-p[0][0]))
        return item

    def _sweep_and_mss(self,m15,side):
        """15M liquidity sweep followed by a later confirmed 15M MSS displacement."""
        if not self._valid(m15,35): return None
        highs,lows=self._pivots(m15)
        if not highs or not lows: return None
        window=min(24,len(m15)-(2*self.swing+2))
        start=max(2*self.swing+2,len(m15)-window)
        sweep_idx=sweep_extreme=None
        for i in range(len(m15)-1,start-1,-1):
            prior=m15.iloc[:i]
            ph,pl=self._pivots(prior)
            bar=m15.iloc[i]
            if side=="long" and pl:
                hit=next((v for v in sorted({v for _,v in pl[-6:]},reverse=True) if float(bar.low)<v and float(bar.close)>v),None)
                if hit is not None: sweep_idx,sweep_extreme=i,float(bar.low); break
            if side=="short" and ph:
                hit=next((v for v in sorted({v for _,v in ph[-6:]}) if float(bar.high)>v and float(bar.close)<v),None)
                if hit is not None: sweep_idx,sweep_extreme=i,float(bar.high); break
        if sweep_idx is None or len(m15)-sweep_idx>19: return None
        post=m15.iloc[sweep_idx+1:].reset_index(drop=True)
        if len(post)<2*self.swing+3: return None
        ph,pl=self._pivots(post)
        atr=self._atr(m15,self.atr_len)
        if side=="long":
            if not ph: return None
            idx,level=ph[-1]
            if idx>=len(post)-1: return None
            last=post.iloc[-1]; body=float(last.close)-float(last.open)
            if not (float(post.close.iloc[-2])<=level<float(last.close) and body>0 and atr>0 and body>=0.20*atr): return None
            return sweep_extreme,"SELLSIDE_SWEEP_THEN_15M_MSS_DISPLACEMENT"
        if not pl: return None
        idx,level=pl[-1]
        if idx>=len(post)-1: return None
        last=post.iloc[-1]; body=float(last.open)-float(last.close)
        if not (float(post.close.iloc[-2])>=level>float(last.close) and body>0 and atr>0 and body>=0.20*atr): return None
        return sweep_extreme,"BUYSIDE_SWEEP_THEN_15M_MSS_DISPLACEMENT"

    def build(self,h1,m15):
        if not self._valid(m15,35): return None
        bias=self._structure_bias(m15)
        current=float(m15.close.iloc[-1])
        atr=self._atr(m15,self.atr_len)
        if atr<=0: return None
        candidates=[bias,"short" if bias=="long" else "long"] if bias else ["long","short"]
        side=trigger=None
        for candidate in candidates:
            found=self._sweep_and_mss(m15,candidate)
            if found is not None: side,trigger=candidate,found; break
        if side is None: return None
        reversal=bias is not None and side!=bias
        poi=self._poi(m15,side,current,atr)
        if poi is None: return None
        _,tf_name,poi_name,poi_low,poi_high=poi
        sweep_extreme,trigger_name=trigger
        impulse_end=float(m15.close.iloc[-1])
        impulse=abs(impulse_end-sweep_extreme)
        if impulse<=0: return None
        retrace=(self.ote_low+self.ote_high)/2
        raw_entry=impulse_end-impulse*retrace if side=="long" else impulse_end+impulse*retrace
        entry=min(max(raw_entry,poi_low),poi_high)
        if abs(entry-raw_entry)>2.5*atr: return None
        sl=sweep_extreme-self.sl_buffer_atr*atr if side=="long" else sweep_extreme+self.sl_buffer_atr*atr
        risk=abs(entry-sl)
        if risk<=0 or risk/entry<0.001 or risk/entry>0.02: return None
        target=entry+(1.68*risk if side=="long" else -1.68*risk)
        poi_age_bars = max(0, len(m15) - 1 - int(poi[0]))
        return SMCPlan(side,float(entry),float(sl),float(target),float(atr),
            f"15M_STRUCTURE={bias or 'MIXED'}; {'REVERSAL' if reversal else 'ALIGNED' if bias==side else 'MSS'}",
            f"{tf_name} {poi_name} [{poi_low:.8g}-{poi_high:.8g}]",trigger_name,
            f"SMC_ICT|LIMIT|{side.upper()}|{tf_name}_{poi_name}|OTE_62_79|{trigger_name}|TF=15M",
            int(poi_age_bars))

    def status_text(self,h1,m15):
        if not self._valid(m15,35):
            return "WARMUP: requires 35 closed 15M candles"
        bias=self._structure_bias(m15)
        atr=self._atr(m15,self.atr_len)
        if atr<=0: return "BLOCK: 15M ATR invalid"
        found=None
        for side in ([bias,"short" if bias=="long" else "long"] if bias else ["long","short"]):
            trigger=self._sweep_and_mss(m15,side)
            if trigger:
                found=(side,trigger); break
        if not found:
            return f"15M_STRUCTURE={bias or 'MIXED'} | WAIT 15M SWEEP THEN MSS"
        side,trigger=found
        poi=self._poi(m15,side,float(m15.close.iloc[-1]),atr)
        if not poi: return f"{side.upper()} | FRESH 15M POI NOT FOUND"
        _,tf,name,lo,hi=poi
        reversal=bias is not None and side!=bias
        return f"{side.upper()} | 15M_STRUCTURE={bias or 'MIXED'} | {tf} {name} PASS | {trigger[1]} PASS | {'REVERSAL' if reversal else 'STRUCTURE'}"
