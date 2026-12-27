"""Independent, read-only XAUUSD V1.1 alert scanner.

No exchange client, position manager, journal, order method, or strategy router.
Only a dedicated HTTPS market-data GET and the existing outbound Telegram callbacks.
Default fail-closed: no verified spot feed configured => no signal.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler

import numpy as np
import pandas as pd

RR = 1.35
VERSION = "XAU CHALLENGE V1.1 — SIGNAL ONLY"
BAR_SECONDS = 900
MAX_ALERT_AGE = 180
MIN_HISTORY = 800
LOG = logging.getLogger("xau_challenge_signal")


class FeedError(ValueError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise FeedError("FEED_REDIRECT_REFUSED")


def _timestamp(v):
    if not isinstance(v, str):
        raise FeedError("INVALID_TIMESTAMP")
    try:
        t = pd.Timestamp(v)
        if t.tzinfo is None:
            raise ValueError()
        return t.tz_convert("UTC")
    except (TypeError, ValueError, OverflowError):
        raise FeedError("INVALID_TIMESTAMP") from None


def _number(v):
    if isinstance(v, bool):
        raise FeedError("INVALID_NUMBER")
    try:
        f = float(v)
    except (ValueError, TypeError, OverflowError):
        raise FeedError("INVALID_NUMBER") from None
    if not math.isfinite(f):
        raise FeedError("INVALID_NUMBER")
    return f


def fetch_feed(url, token=""):
    """A user-configured read-only broker/spot feed. No default proxy."""
    target = urlsplit(url)
    if target.scheme != "https" or not target.hostname or target.username or target.password:
        raise FeedError("HTTPS_FEED_REQUIRED")
    headers = {"Accept": "application/json", "User-Agent": "XAU-Challenge-Signal/1.1"}
    if token:
        headers["Authorization"] = "Bearer " + token
    try:
        with build_opener(_NoRedirect()).open(Request(url, headers=headers, method="GET"), timeout=12) as r:
            raw = r.read(2_000_001)
        if len(raw) > 2_000_000:
            raise FeedError("FEED_RESPONSE_TOO_LARGE")
        payload = json.loads(raw)
    except FeedError:
        raise
    except Exception:
        # No secret, URL, response body, or token in logs.
        raise FeedError("FEED_REQUEST_FAILED") from None
    if not isinstance(payload, dict):
        raise FeedError("INVALID_FEED")
    return payload


@dataclass(frozen=True)
class Feed:
    venue: str
    volume_kind: str
    bars: pd.DataFrame
    bid: float
    ask: float
    quote_time: pd.Timestamp
    now: pd.Timestamp
    news_times: tuple


def decode_feed(payload, now=None):
    """Schema checks and fail closed for stale data, missing volume or calendar."""
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
    if payload.get("instrument") != "XAUUSD" or payload.get("price_basis") != "mid":
        raise FeedError("NOT_SPOT_XAUUSD_MID")
    venue = str(payload.get("venue", ""))
    # Disallow API markup/control characters in Telegram and logs.
    if not re.fullmatch(r"[A-Za-z0-9 .()/-]{2,60}", venue):
        raise FeedError("INVALID_VENUE")
    if payload.get("volume_kind") not in ("tick", "trade"):
        raise FeedError("MISSING_VALID_VOLUME")
    if payload.get("market_open") is not True:
        raise FeedError("MARKET_CLOSED")
    quote = payload.get("quote") or {}
    qt = _timestamp(quote.get("time"))
    if not -5 <= (now-qt).total_seconds() <= 90:
        raise FeedError("STALE_QUOTE")
    bid, ask = _number(quote.get("bid")), _number(quote.get("ask"))
    if bid <= 0 or ask < bid or ask == bid:
        raise FeedError("INVALID_BID_ASK")
    bars = payload.get("m15")
    if not isinstance(bars, list) or not MIN_HISTORY <= len(bars) <= 5000:
        raise FeedError("INSUFFICIENT_M15_HISTORY")
    data = []
    for row in bars:
        if not isinstance(row, dict) or row.get("complete") is not True:
            # Reject rather than accidentally include an unfinished bar.
            raise FeedError("UNCONFIRMED_CANDLE")
        t = _timestamp(row.get("time"))
        if t.value % (BAR_SECONDS * 1_000_000_000):
            raise FeedError("MISALIGNED_M15")
        close_time = t + pd.Timedelta(minutes=15)
        if close_time > now:
            raise FeedError("FUTURE_CANDLE")
        o,h,l,c,v = (_number(row.get(k)) for k in ("open","high","low","close","volume"))
        if l <= 0 or h < max(o,c,l) or l > min(o,c,h) or v <= 0:
            raise FeedError("INVALID_OHLCV")
        data.append((close_time,o,h,l,c,v))
    df = pd.DataFrame(data, columns=("close_time","open","high","low","close","volume")).set_index("close_time")
    if not df.index.is_monotonic_increasing or not df.index.is_unique:
        raise FeedError("UNSORTED_OR_DUPLICATE_M15")
    expected = now.floor("15min")
    if df.index[-1] != expected or (now-expected).total_seconds() > MAX_ALERT_AGE:
        raise FeedError("STALE_CLOSED_M15")
    # Need continuous current UTC-session volume, not arbitrary VWAP start.
    day = (df.index[-1] - pd.Timedelta(minutes=15)).normalize()
    required = pd.date_range(day + pd.Timedelta(minutes=15), expected, freq="15min")
    if not required.isin(df.index).all():
        raise FeedError("MISSING_SESSION_BARS")
    # Reject an implausibly constant / frozen feed and absurd quote-vs-candle disconnect.
    if df.close.tail(16).nunique() < 4 or abs((bid+ask)/2/df.close.iloc[-1]-1) > .02:
        raise FeedError("FROZEN_OR_DISCONNECTED_PRICE")
    cal = payload.get("calendar") or {}
    if not isinstance(cal.get("events"), list):
        raise FeedError("NEWS_CALENDAR_REQUIRED")
    start,end = _timestamp(cal.get("valid_from")),_timestamp(cal.get("valid_until"))
    # At least ±30 min coverage, and the calendar must be recently refreshed, not a stale historical static list.
    checked = _timestamp(cal.get("checked_at"))
    if not -5 <= (now-checked).total_seconds() <= 86400:
        raise FeedError("STALE_NEWS_CALENDAR")
    if start > now-pd.Timedelta(minutes=30) or end < now+pd.Timedelta(minutes=30):
        raise FeedError("INSUFFICIENT_NEWS_COVERAGE")
    news = []
    for event in cal["events"]:
        if event.get("currency") == "USD" and str(event.get("impact")).lower() == "high":
            news.append(_timestamp(event.get("time")))
    return Feed(venue,payload["volume_kind"],df,bid,ask,qt,now,tuple(news))


def session_allowed(t):
    return t.weekday() < 5 and 8 <= t.hour < 19


def _wilder(x,n):
    return x.ewm(alpha=1/n,adjust=False,min_periods=n).mean()


def _features(d):
    d=d.copy()
    p=d.close.shift()
    tr=pd.concat([d.high-d.low,(d.high-p).abs(),(d.low-p).abs()],axis=1).max(axis=1)
    d["atr"]=_wilder(tr,14)
    d["atr10"]=_wilder(tr,10)
    u=d.high.diff();v=-d.low.diff()
    plus=_wilder(u.where((u>v)&(u>0),0),14)/d.atr*100
    minus=_wilder(v.where((v>u)&(v>0),0),14)/d.atr*100
    d["adx"]=_wilder(100*(plus-minus).abs()/(plus+minus).replace(0,np.nan),14)
    d["chop"]=100*np.log10(tr.rolling(14).sum()/(d.high.rolling(14).max()-d.low.rolling(14).min()).replace(0,np.nan))/np.log10(14)
    for n in (9,21):
        d[f"e{n}"]=d.close.ewm(span=n,adjust=False,min_periods=n).mean()
    return d


def _supertrend(d,m=3):
    c=d.close.values;mid=(d.high.values+d.low.values)*.5;a=d.atr10.values
    up=mid+m*a;dn=mid-m*a;out=np.zeros(len(d),int)
    for i in range(1,len(d)):
        if not np.isfinite(up[i]):continue
        if not np.isfinite(up[i-1]):
            out[i]=1 if c[i]>=mid[i] else -1
            continue
        up[i]=up[i] if up[i]<up[i-1] or c[i-1]>up[i-1] else up[i-1]
        dn[i]=dn[i] if dn[i]>dn[i-1] or c[i-1]<dn[i-1] else dn[i-1]
        out[i]=1 if c[i]>up[i] else -1 if c[i]<dn[i] else out[i-1]
    return out


def _structure(d,k=2):
    # Pivots are visible only at their 2-right-bar confirmation time.
    h,l,c=[d[x].values for x in ("high","low","close")]
    highs=[];lows=[];strict=[];bias=[];legs={1:[],-1:[]};levels={1:[],-1:[]};last=0;age=999
    for i in range(len(d)):
        j=i-k
        if j>=k:
            if h[j]>max(h[j-k:j]) and h[j]>max(h[j+1:j+k+1]):highs.append((j,h[j]))
            if l[j]<min(l[j-k:j]) and l[j]<min(l[j+1:j+k+1]):lows.append((j,l[j]))
        hp=highs[-1] if highs else None;lp=lows[-1] if lows else None
        if hp and c[i]>hp[1] and i>0 and c[i-1]<=hp[1]:last=1;age=0
        elif lp and c[i]<lp[1] and i>0 and c[i-1]>=lp[1]:last=-1;age=0
        else:age+=1
        b=0
        if len(highs)>=2 and len(lows)>=2:
            if highs[-1][1]>highs[-2][1] and lows[-1][1]>lows[-2][1] and c[i]>lows[-1][1]:b=1
            elif highs[-1][1]<highs[-2][1] and lows[-1][1]<lows[-2][1] and c[i]<highs[-1][1]:b=-1
        strict.append(b);bias.append(b if b else last if age<=12 else 0)
        lp0=next((x for x in reversed(lows) if hp and x[0]<hp[0]),None)
        hp0=next((x for x in reversed(highs) if lp and x[0]<lp[0]),None)
        legs[1].append((lp0,hp) if lp0 and hp and hp[1]>lp0[1] else None)
        legs[-1].append((lp,hp0) if lp and hp0 and hp0[1]>lp[1] else None)
        for s,ls in ((1,highs),(-1,lows)):
            levels[s].append([v for j,v in ls[-18:] if i-j<=48])
    return np.array(strict),np.array(bias),legs,levels


def _fib_touch(d,leg,side,i):
    if leg is None:return None
    a,b=leg;w=b[1]-a[1];pivot=b[0] if side==1 else a[0]
    if w<=0 or i-pivot>32 or pivot>=i:return None
    zl,zh=(b[1]-.786*w,b[1]-.382*w) if side==1 else (a[1]+.382*w,a[1]+.786*w)
    k=max(pivot+1,i-4)
    lows=d.low.iloc[k:i+1].values;highs=d.high.iloc[k:i+1].values
    if side==1 and min(lows)<=a[1]:return None
    if side==-1 and max(highs)>=b[1]:return None
    return (float(zl),float(zh)) if np.any((lows<=zh)&(highs>=zl)) else None


def evaluate_setup(raw,news_times=()):
    """Pure closed-bar candidate calculation from the backtested preset #200.
    Returns (reason, proposal, enriched M15), without any execution capability.
    """
    d=_features(raw)
    # Input index is each M15 close time; aggregate to right-closed H1.
    h=raw.resample("1h",label="right",closed="right").agg(dict(open="first",high="max",low="min",close="last",volume="sum")).dropna()
    h=_features(h[h.index<=raw.index[-1]])
    day=(d.index-pd.Timedelta(minutes=15)).normalize()
    d["vwap"]=((d.high+d.low+d.close)/3*d.volume).groupby(day).cumsum()/d.volume.groupby(day).cumsum()
    if len(h)<150 or len(d)<MIN_HISTORY:
        return "INSUFFICIENT_WARMUP",None,d
    if d.index[-1]-h.index[-1]>pd.Timedelta("60min"):
        return "STALE_H1",None,d
    hs,hb,_,hl=_structure(h)
    ht=_supertrend(h)
    _,_,dl,_=_structure(d)
    # Evaluate current and previous bar separately to suppress consecutive qualifications.
    def at(i):
        t=d.index[i];j=h.index.searchsorted(t,side="right")-1
        if j<0 or not session_allowed(t):return None,"SESSION_CLOSED"
        if any(abs((t-n).total_seconds())<=1800 for n in news_times):return None,"USD_NEWS_BLACKOUT"
        x=h.iloc[j];q=d.iloc[i];prev=d.iloc[i-1]
        side=int(hb[j])
        if not side or side!=ht[j]:return None,"DOW_SUPERTREND_WAIT"
        if not(x.adx>=22 and x.chop<=55):return None,"ADX_CHOP_WAIT"
        zone=_fib_touch(d,dl[side][i],side,i)
        if zone is None:return None,"FIB_WAIT"
        ema=side*(q.e9-q.e21)>0;vwap=side*(q.close-q.vwap)>0
        if not(ema or vwap):return None,"EMA_VWAP_WAIT"
        near=q.low<=q.e9+.3*q.atr and q.high>=q.e9-.3*q.atr
        reclaim=(side*(prev.close-prev.e9)<=0) or near or side*(q.close-(prev.high if side==1 else prev.low))>0
        if not(side*(q.close-q.e9)>0 and side*(q.close-q.open)>0 and reclaim):
            return None,"REJECTION_WAIT"
        if not np.isfinite(q.atr) or q.atr<=0:return None,"ATR_WAIT"
        pull=d.low.iloc[i-3:i+1].min() if side==1 else d.high.iloc[i-3:i+1].max()
        stop=pull-side*.15*q.atr
        stop=min(stop,q.close-1.25*q.atr) if side==1 else max(stop,q.close+1.25*q.atr)
        ahead=[v for v in hl[side][j] if side*(v-q.close)>0]
        room=(min(ahead) if side==1 else max(ahead)) if ahead else side*1e9
        return dict(side=side,signal=float(q.close),sl=float(stop),atr=float(q.atr),room=float(room),
                    fib=zone,adx=float(x.adx),chop=float(x.chop),ema=bool(ema),vwap=bool(vwap),
                    dow="HH/HL" if hs[j]==1 else "LH/LL" if hs[j]==-1 else "BOS",
                    supertrend="LONG" if side==1 else "SHORT"),"CANDIDATE"
    proposal,reason=at(len(d)-1)
    if proposal is None:return reason,None,d
    before,_=at(len(d)-2)
    if before and before["side"]==proposal["side"]:
        return "DUPLICATE_SETUP",None,d
    return reason,proposal,d


def evaluate(feed):
    close=feed.bars.index[-1]
    if not session_allowed(close):
        return "SESSION_CLOSED",None,None
    if any(abs((feed.now-n).total_seconds())<=1800 or abs((close-n).total_seconds())<=1800 for n in feed.news_times):
        return "USD_NEWS_BLACKOUT",None,None
    reason,p,d=evaluate_setup(feed.bars,feed.news_times)
    if p is None:return reason,None,d
    side=p["side"]
    entry=(feed.ask if side==1 else feed.bid)+side*.10
    risk=side*(entry-p["sl"])
    spread=feed.ask-feed.bid
    if not .8*p["atr"]<=risk<=2.5*p["atr"]:return "STOP_RANGE",None,d
    if side*(entry-p["signal"])>.25*p["atr"]:return "ANTI_CHASE",None,d
    cost=(spread+.20+.07)/risk
    if cost>.10:return "COST_GATE",None,d
    if side*(p["room"]-entry)<.5*risk:return "STRUCTURE_ROOM",None,d
    p.update(entry=entry,tp=entry+side*RR*risk,risk=risk,cost_r=cost,
             close=close,expires=close+pd.Timedelta(minutes=15),venue=feed.venue,
             volume_kind=feed.volume_kind,bid=feed.bid,ask=feed.ask)
    return "SIGNAL",p,d


def chart(d,p):
    # Import optional charting only after a valid setup, never in the trading loop.
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Rectangle
    q=d.tail(60);x=np.arange(len(q))
    fig=Figure(figsize=(10,5.5),facecolor="#0d1726")
    FigureCanvasAgg(fig)
    ax=fig.subplots()
    try:
        ax.set_facecolor("#0d1726")
        for i,(_,r) in enumerate(q.iterrows()):
            color="#16c784" if r.close>=r.open else "#ef5350"
            ax.vlines(i,r.low,r.high,color=color,lw=1)
            ax.add_patch(Rectangle((i-.33,min(r.open,r.close)),.66,max(abs(r.close-r.open),.015),color=color))
        for col,color,label in (("e9","#f7b955","EMA9"),("e21","#60a5fa","EMA21"),("vwap","#c084fc","VWAP")):
            ax.plot(x,q[col],color=color,lw=1.1,label=label)
        if p.get("fib") is not None:ax.axhspan(*p["fib"],color="#a78bfa",alpha=.13,label="Fib .382–.786")
        for val,col,label in ((p["entry"],"#e2e8f0","ENTRY"),(p["sl"],"#ef5350","SL"),(p["tp"],"#16c784","TP 1.35R")):
            ax.axhline(val,color=col,ls="--",lw=1,label=f"{label} {val:.2f}")
        ax.set_title(p.get("chart_mode") or f"XAUUSD | {p['venue']} | M15 CLOSED | SIGNAL ONLY",color="white")
        ax.tick_params(colors="#cbd5e1");ax.grid(alpha=.15)
        ticks=list(range(0,len(q),10));ax.set_xticks(ticks,[q.index[i].strftime("%m/%d %H:%M") for i in ticks],rotation=25,ha="right")
        ax.legend(loc="best",fontsize=7,facecolor="#172337",labelcolor="white");fig.tight_layout()
        fd,path=tempfile.mkstemp(prefix="xau-challenge-",suffix=".png");os.close(fd)
        fig.savefig(path,dpi=140,facecolor=fig.get_facecolor());return path
    finally:fig.clear()


def caption(p):
    side="BUY" if p["side"]==1 else "SELL"
    return (
        f"🥇 XAU CHALLENGE V1.1 — SIGNAL ONLY / DEMO WATCH\n"
        f"XAUUSD {side} | {p['venue']} reference\n"
        f"Entry estimate: {p['entry']:.2f}\nSL: {p['sl']:.2f}\nTP: {p['tp']:.2f} (1.35R gross)\n"
        f"Bid/Ask: {p['bid']:.2f}/{p['ask']:.2f} | Est. cost: {p['cost_r']:.2f}R\n"
        f"H1 Dow {p['dow']} / Supertrend {p['supertrend']} | ADX {p['adx']:.1f} CHOP {p['chop']:.1f}\n"
        f"M15 Fib {p['fib'][0]:.2f}–{p['fib'][1]:.2f} | EMA {'PASS' if p['ema'] else 'WAIT'} | VWAP {'PASS' if p['vwap'] else 'WAIT'} ({p['volume_kind']} volume)\n"
        f"Closed: {p['close'].strftime('%H:%M UTC')} | Expires: {p['expires'].strftime('%H:%M UTC')}\n"
        "Reference only; verify MT5 entry/spread and recalculate TP from actual fill.\n"
        "Research/demo only. Risk guide 0.25%; manual account risk and positions are not tracked.\n"
        "No order • No EMA position • No EMA stats"
    )


class Scanner:
    """Only callbacks for notification; no trading object is passed in."""
    def __init__(self,state_dir,send_text,send_photo,*,url=None,token=None,enabled=None,fetcher=fetch_feed):
        self.url=os.getenv("XAU_CHALLENGE_FEED_URL","").strip() if url is None else url
        self.token=os.getenv("XAU_CHALLENGE_FEED_TOKEN","") if token is None else token
        self.enabled=(os.getenv("XAU_CHALLENGE_SIGNAL_ENABLED","true").lower() in ("true","1","yes","on")) if enabled is None else enabled
        self.send_text=send_text;self.send_photo=send_photo;self.fetcher=fetcher
        self.path=Path(state_dir)/"xau_challenge_alert_state.json"
        self.state={};self.state_ok=True
        try:
            with self.path.open() as f:self.state=json.load(f)
            if not isinstance(self.state,dict):raise ValueError()
        except FileNotFoundError:pass
        except Exception:self.state_ok=False
        self.latest="WAIT_FEED" if not self.url else "READY_FOR_VALID_FEED"
        self.last_log=None

    def status(self):
        return (VERSION+"\n"
                f"Enabled: {'YES' if self.enabled else 'NO'} | Feed: {'CONFIGURED' if self.url else 'WAIT_XAUUSD_FEED'}\n"
                f"Status: {self.latest}\nH1→M15 | TP 1.35R | No orders, positions or EMA stats\n"
                "Manual/demo alerts only; MT5 broker data and account rules must be verified.")

    def _log(self,reason,slot):
        self.latest=reason
        key=(reason,slot)
        if key!=self.last_log:
            LOG.info("[XAU CHALLENGE V1.1 | SIGNAL ONLY] %s | bar=%s | no order",reason,slot)
            self.last_log=key

    def _persist(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        tmp=self.path.with_suffix(".tmp")
        with tmp.open("w",encoding="utf-8") as f:
            json.dump(self.state,f);f.flush();os.fsync(f.fileno())
        os.replace(tmp,self.path)

    async def run_once(self,now=None):
        injected_now=now is not None
        now=pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now).tz_convert("UTC")
        slot=now.floor("15min").isoformat()
        if not self.enabled:self._log("DISABLED",slot);return
        if not self.state_ok:self._log("STATE_UNAVAILABLE",slot);return
        if not self.url:self._log("WAIT_XAUUSD_FEED",slot);return
        if not session_allowed(now.floor("15min")):self._log("SESSION_CLOSED",slot);return
        if self.state.get("last_evaluated")==slot:return
        if (now-now.floor("15min")).total_seconds()>MAX_ALERT_AGE:
            self._log("STALE_SIGNAL_WINDOW",slot);return
        try:
            payload=await asyncio.to_thread(self.fetcher,self.url,self.token)
            feed=decode_feed(payload,now)
            reason,p,d=await asyncio.to_thread(evaluate,feed)
        except FeedError as e:
            self._log(str(e),slot);return
        except Exception:
            self._log("UNEXPECTED_DATA_ERROR",slot);return
        self.state["last_evaluated"]=slot
        if p is not None:
            last=self.state.get("last_alert")
            count=int(self.state.get("daily_alerts",0)) if self.state.get("day")==now.date().isoformat() else 0
            if last and (now-_timestamp(last)).total_seconds()<1800:
                reason="ALERT_COOLDOWN";p=None
            elif count>=4:
                reason="ALERT_DAILY_LIMIT";p=None
            else:
                # At-most-once across restarts. No position/order state is written.
                self.state.update(last_alert=now.isoformat(),day=now.date().isoformat(),daily_alerts=count+1)
        try:self._persist()
        except Exception:
            self.state_ok=False;self._log("STATE_WRITE_FAILED",slot);return
        self._log(reason,slot)
        if p is None:return
        path=None
        try:
            try:path=await asyncio.to_thread(chart,d,p)
            except Exception:LOG.warning("[XAU CHALLENGE] chart unavailable")
            # Freshness recheck after rendering / HTTP before notifying.
            actual=now if injected_now else pd.Timestamp.now(tz="UTC")
            if actual>=p["expires"] or (actual-feed.quote_time).total_seconds()>90:
                self._log("EXPIRED_BEFORE_SEND",slot);return
            msg=caption(p)
            ok=await self.send_photo(path,msg) if path else await self.send_text(msg+"\nChart unavailable")
            self._log("ALERT_SENT" if ok else "ALERT_DELIVERY_UNCONFIRMED",slot)
        except Exception:
            self._log("ALERT_DELIVERY_UNCONFIRMED",slot)
        finally:
            if path:
                try:os.unlink(path)
                except OSError:pass

    async def run_forever(self):
        LOG.info("[XAU CHALLENGE V1.1] SIGNAL ONLY RR=1.35 | feed=%s | no order/positions/stats",
                 "CONFIGURED" if self.url else "WAIT_XAUUSD_FEED")
        while True:
            try:await self.run_once()
            except asyncio.CancelledError:raise
            except Exception:LOG.warning("[XAU CHALLENGE] isolated scanner iteration failed")
            # Retry missing closed candle during its 3-minute publication window.
            await asyncio.sleep(30)
