"""BTC virtual grid. One durable slot per level, native preset TP/SL on live IOC fills."""
import asyncio
from collections import Counter
from decimal import Decimal as D
import logging
import os
import time

from .grid_stats import record, stats, history, basket_positions
from .sentinel_live import Live, enabled, positive, verify_access, error_code

BTC = "BTC/USDT:USDT"
CAP = 5
TP_STEPS, SL_STEPS, RISK = 1.5, 2, .003
RULES = "TP 1.5 grids 100% | SL 2 grids | risk 0.3% | M5+M15 structure exit"
FEE = .0006
log = logging.getLogger("smart_grid")


def ema(values, n):
    v = values[0]
    for x in values[1:]:
        v += (x-v)*2/(n+1)
    return v


def dow(rows):
    # A swing needs two completed bars on either side.
    def pivots(col, sign):
        x = [sign*positive(r[col]) for r in rows]
        return [sign*x[i] for i in range(2,len(x)-2)
                if x[i]>max(x[i-2:i]) and x[i]>max(x[i+1:i+3])]
    hi,lo = pivots(2,1),pivots(3,-1)
    if min(len(hi),len(lo))<2:
        return "UNKNOWN"
    if hi[-1]>hi[-2] and lo[-1]>lo[-2] and rows[-1][4]>=lo[-1]:
        return "LONG"
    if hi[-1]<hi[-2] and lo[-1]<lo[-2] and rows[-1][4]<=hi[-1]:
        return "SHORT"
    return "RANGE"


def direction(hour,quarter,micro,fast,medium,slow,rsi):
    if "UNKNOWN" in (hour,quarter,micro):
        return "PAUSE"
    for side,stack,ok in (("LONG",fast>medium>slow,30<=rsi<=65),
                          ("SHORT",fast<medium<slow,35<=rsi<=70)):
        if (stack and ok and micro==side and side in (hour,quarter)
                and all(x in (side,"RANGE") for x in (hour,quarter))):
            return side
    return "PAUSE"


def wilder(values,n):
    avg = sum(values[:n])/n
    for v in values[n:]:
        avg += (v-avg)/n
    return avg


def rsi4(changes):
    gain = wilder([max(d,0) for d in changes],4)
    loss = wilder([max(-d,0) for d in changes],4)
    return 100*gain/(gain+loss) if gain+loss else 50


def setup(hour,quarter,micro,fast,medium,slow,previous,rsi,body):
    # Keep the original Dow and EMA filters on every reversal.
    if previous<=30 and previous<rsi<=50 and body>0:
        side = direction(hour,quarter,micro,fast,medium,slow,50)
        return ("LONG" if side=="LONG" else "PAUSE"),"OS_REBOUND"
    if previous>=70 and previous>rsi>=50 and body<0:
        side = direction(hour,quarter,micro,fast,medium,slow,50)
        return ("SHORT" if side=="SHORT" else "PAUSE"),"OB_REJECTION"
    if rsi<=30 or rsi>=70:
        return "PAUSE",("OS_WAIT" if rsi<=30 else "OB_WAIT")
    if (previous<=30 and rsi<=50) or (previous>=70 and rsi>=50):
        return "PAUSE","WAIT_CANDLE"
    return direction(hour,quarter,micro,fast,medium,slow,rsi),"PULLBACK"


def wt_text(s):
    price=f"{s['vwap']:,.1f}" if s.get("vwap") is not None else "—"
    return f"WT1 {s['wt']:.1f} WT2 {s['wt2']:.1f} VWAP {price}"


def closed(rows, period, now, count=200):
    end = now//period*period
    data = [r for r in rows if r[0] < end][-count:]
    if len(data)<60 or any(r[0]!=end-(len(data)-i)*period for i,r in enumerate(data)):
        raise ValueError("stale or missing bars")
    return data


def indicators(m,q,h,now,*,bias=None,entry_period=300000,context_periods=(900000,3600000)):
    m = closed(m,entry_period,now)
    quarter,hour = bias if bias is not None else (dow(closed(q,context_periods[0],now)),dow(closed(h,context_periods[1],now)))
    micro = dow(m)
    c = [positive(r[4]) for r in m]
    tr = [max(positive(r[2]),p)-min(positive(r[3]),p) for r,p in zip(m[1:],c)]
    atr = wilder(tr,14)
    changes = [b-a for a,b in zip(c,c[1:])]
    prev,rsi = rsi4(changes[:-1]),rsi4(changes)
    fast,medium,slow = [ema(c,n) for n in (9,21,55)]
    regime,trigger = setup(hour,quarter,micro,fast,medium,slow,prev,rsi,c[-1]-positive(m[-1][1]))
    detail = "READY"
    if regime == "PAUSE":
        if "UNKNOWN" in (hour,quarter,micro):
            detail = "STRUCTURE_UNKNOWN"
        elif hour == quarter == "RANGE":
            detail = "HTF_RANGE_NO_DIRECTION"
        elif hour != "RANGE" and quarter != "RANGE" and hour != quarter:
            detail = "HTF_CONFLICT"
        elif trigger in ("OS_WAIT","OB_WAIT","WAIT_CANDLE"):
            detail = trigger
        else:
            side = hour if hour != "RANGE" else quarter
            if trigger in ("OS_REBOUND","OB_REJECTION") and side != ("LONG" if trigger=="OS_REBOUND" else "SHORT"):
                detail = "RSI_TURN_OPPOSES_HTF"
            elif micro != side:
                detail = "M5_STRUCTURE_MISMATCH"
            elif not (fast>medium>slow if side=="LONG" else fast<medium<slow):
                detail = "EMA_STACK_MISMATCH"
            else:
                detail = "RSI_WINDOW"
    if atr<=0 or atr>.018*medium or tr[-1]>3*atr:
        regime,detail = "PAUSE","VOLATILITY_GUARD"
    step = max(medium*.004,atr*.85)
    # First pullback at EMA9, subsequent levels one grid step deeper.
    first = c[-1] if trigger in ("OS_REBOUND","OB_REJECTION") else fast
    mid = first + {"LONG":1,"SHORT":-1,"PAUSE":0}[regime]*step
    return dict(bar=m[-1][0],mid=mid,step=step,prev_rsi=prev,regime=regime,rsi=rsi,trigger=trigger,
                hour=hour,quarter=quarter,micro=micro,atr=atr,ema=(fast,medium,slow),detail=detail,bar_ms=entry_period)


def candidate(book, signal, price):
    legs = book["legs"]
    a, step = book["anchor"], book["step"]
    prev = book["last"]
    if len(legs) >= CAP or signal["regime"] == "PAUSE" or abs(price-a)>5.25*step:
        return
    if signal.get("trigger") in ("OS_REBOUND","OB_REJECTION") and book.get("turn_bar")==signal["bar"]:
        return
    for side, sign in (("long",1),("short",-1)):
        if signal["regime"] not in ("BOTH",side.upper()):
            continue
        if (signal["rsi"]-50)*sign > 15:
            continue
        for i in range(1,CAP+1):
            level = a-sign*i*step
            key = side+str(i)
            confirmed = (signal.get("trigger") in ("OS_REBOUND","OB_REJECTION")
                         and i==1 and not legs and book.get("turn_bar")!=signal["bar"])
            if key in legs or not ((confirmed or sign*(prev-level)>0) and 0 <= sign*(level-price) <= .25*step):
                continue
            return key,dict(side=side,level=level,tp=level+sign*TP_STEPS*step,
                            sl=level-sign*SL_STEPS*step,bar=signal["bar"])


def no_entry_reason(book, signal, price):
    if len(book["legs"])>=CAP:
        return "MAX_POSITIONS"
    if signal["regime"]=="PAUSE":
        return "SIGNAL_PAUSE:"+signal.get("detail",signal["trigger"])
    if abs(price-book["anchor"])>5.25*book["step"]:
        return "OUTSIDE_GRID"
    if signal.get("trigger") in ("OS_REBOUND","OB_REJECTION") and book.get("turn_bar")==signal["bar"]:
        return "TURN_ALREADY_USED"
    return "WAIT_GRID_TOUCH"


def reversal(side,signal):
    if not signal:
        return False
    opposite = "SHORT" if side=="long" else "LONG"
    fast,medium,_ = signal["ema"]
    crossed = fast<medium if side=="long" else fast>medium
    return crossed and signal["micro"]==signal["quarter"]==opposite


def reconcile(legs, positions, plans):
    # Only infer an exit when both attached plans disappear AND size agrees.
    actual = Counter()
    for r in positions:
        if r["symbol"] == "BTCUSDT" and D(r["total"]):
            if r["holdSide"] not in ("long","short") or r["posMode"] != "hedge_mode":
                raise ValueError("hedge mismatch")
            actual[r["holdSide"]] += D(r["total"])
    observed = Counter(((p.get("holdSide") or p.get("posSide")),p["planType"],
                        D(p["triggerPrice"]),D(p["size"])) for p in plans)
    expected = Counter()
    keep = {}
    for k,v in legs.items():
        qty = D(v["qty"])
        pair = [(v["side"],name,D(str(v[field])),qty)
                for name,field in (("profit_plan","tp"),("loss_plan","sl"))]
        if all(observed[p] == 1 for p in pair):
            for p in pair:
                del observed[p]
            expected[v["side"]] += qty
            keep[k] = v
    if observed or actual != expected:
        raise RuntimeError("BTC position or protection mismatch")
    return keep


class Grid(Live):
    def init_book(self):
        if not self.book:
            self.book.update(legs={},cash=300.,closed=0,cooldown=0)
            self.save()
        self.telegram = None
        self.chart_tasks = set()
        self.candles = []
        self.bias_cache = {}
        self.signal = None
        self.summary = "waiting for BTC data"

    async def entry_alert(self,v):
        key = next((k for k,x in self.book["legs"].items() if x is v),v["side"])
        mode = "PAPER" if self.conn.paper else "LIVE"
        snap = v.get("chart_signal") or self.signal
        is_m15=bool(snap and snap.get("bar_ms")==900000)
        entry_tf,context_tf=("M15","M30") if is_m15 else ("M5","M15")
        msg = (f"BTCUSDT {entry_tf} | {key.upper()} | {v['qty']} BTC\n"
               f"Entry {v['entry']:,.1f}   TP {v['tp']:,.1f}   SL {v['sl']:,.1f}")
        if not self.telegram or not snap:
            return await self.notify(msg)
        indicator=wt_text(snap) if "wt" in snap else f"MACD {snap['macd']:.2f} Hist {snap['hist']:+.2f}" if "macd" in snap else f"RSI4 {snap['rsi']:.1f}"
        msg += (f"\nH1 {snap['hour']} | {context_tf} {snap['quarter']} | {entry_tf} {snap['micro']}"
                f"\n{indicator} | ATR14 {snap['atr']:.1f} | Grid {self.book['step']:.1f}")
        task = asyncio.create_task(self.send_chart(msg,mode,key,dict(v),dict(snap),
                                                   self.candles,self.book["step"]))
        self.chart_tasks.add(task)
        task.add_done_callback(self.chart_tasks.discard)

    async def send_chart(self,msg,mode,key,v,s,rows,step):
        import tempfile
        try:
            from .grid_chart import render
            period=s.get("bar_ms",300000)
            tf="15m" if period==900000 else "5m"
            if not rows or rows[-1][0]!=s["bar"]:
                raw = await self.ex.fetch_ohlcv(BTC,tf,since=s["bar"]-199*period,limit=200)
                rows = closed(raw,period,s["bar"]+period)
            with tempfile.TemporaryDirectory() as folder:
                path = folder+"/sentinel-btc-"+tf+".png"
                await asyncio.to_thread(render,path,rows,v,s,mode,key,step)
                # TelegramNotifier already falls back to text on HTTP failure.
                await self.telegram._send_photo(path,"SENTINEL SMART GRID "+mode+"\n"+msg,parse_mode="HTML")
        except Exception as exc:
            log.warning("Signal chart unavailable: %s",type(exc).__name__)
            await self.notify(msg)

    async def paper_exits(self, price, low, high, now):
        b = self.book
        for key,v in list(b["legs"].items()):
            sign = 1 if v["side"]=="long" else -1
            stop = low<=v["sl"] if sign==1 else high>=v["sl"]
            take = high>=v["tp"] if sign==1 else low<=v["tp"]
            if not (stop or take or reversal(v["side"],self.signal)):
                continue
            out = (min(price,v["sl"]) if sign==1 else max(price,v["sl"])) if stop else (v["tp"] if take else price)
            pnl = float(v["qty"])*(sign*(out-v["entry"])-FEE*(out+v["entry"]))
            b["cash"] += pnl
            b["closed"] += 1
            reason = "SL" if stop else "TP" if take else "STRUCTURE"
            record(b,key,v,now,reason,out,pnl,float(v["qty"])*FEE*(out+v["entry"]))
            if reason != "TP":
                b["cooldown"] = max(b["cooldown"],now+(3600 if stop else 900))
            del b["legs"][key]
            self.save()
            await self.notify(f"{key} {reason} exit={out:.1f} net={pnl:+.2f} USDT")

    async def technical_close(self):
        # Hedge positions are aggregated by side. Close only reconciled BTC size.
        b = self.book
        for side in ("long","short"):
            legs = [v for v in b["legs"].values() if v["side"]==side]
            if not legs or not reversal(side,self.signal):
                continue
            if (await self.api("order/orders-pending",BTC))["entrustedList"]:
                raise RuntimeError("pending BTC orders")
            qty = sum(D(v["qty"]) for v in legs)
            state = dict(side=side,qty=format(qty,"f"),sl=legs[0]["sl"])
            b["structure_exit"] = state
            await self.close_position(BTC,state)
            await self.notify(f"STRUCTURE close submitted {side} qty={qty}")
            return True
        return False

    async def sync(self, now):
        b = self.book
        closing = b.get("structure_exit")
        if closing and closing.get("pending"):
            await self.settle(BTC,closing)
            if closing.get("pending"):
                return False
        for k,v in list(b["legs"].items()):
            if v.get("pending"):
                if BTC not in b:
                    await self.settle(BTC,v)
                if v.get("pending"):
                    if BTC in b:  # base executor's cancelled IOC marker
                        del b[BTC], b["legs"][k]
                        self.save()
                    return False
        rows = await self.api("position/all-position",marginCoin="USDT")
        plans = await self.plans(BTC)
        keep = reconcile(b["legs"],rows,plans)
        if closing:
            if any(v["side"]==closing["side"] for v in keep.values()):
                raise RuntimeError("structure exit not fully reconciled")
            del b["structure_exit"]
        gone = set(b["legs"])-set(keep)
        if gone:
            for key in sorted(gone):
                v = b["legs"][key]
                reason = "STRUCTURE" if closing and closing["side"]==v["side"] else "CLOSED"
                record(b,key,v,now,reason)
            b.update(legs=keep,closed=b["closed"]+len(gone),cooldown=now+900)
            self.save()
            await self.notify("BTC confirmed flat levels: "+", ".join(sorted(gone)))
        return True

    async def enter(self,key,v,price):
        b = self.book
        if len(b["legs"])>=CAP or key in b["legs"]:
            return "MAX_OR_DUPLICATE"
        lev = self.c["leverage"]
        if self.conn.paper:
            equity = b["cash"]
            for leg in b["legs"].values():
                equity += (price-leg["entry"])*float(leg["qty"])*(1 if leg["side"]=="long" else -1)
            free = equity-sum(float(l["qty"])*l["entry"]/lev for l in b["legs"].values())
        else:
            pending = await self.api("order/orders-pending",BTC)
            if pending["entrustedList"]:
                return "PENDING_ORDER"
            settings = await self.api("account/account",BTC,marginCoin="USDT")
            if settings["posMode"]!="hedge_mode":
                raise RuntimeError("hedge required")
            if not b["legs"]:
                await self.conn.setup_futures(BTC)
                settings = await self.api("account/account",BTC,marginCoin="USDT")
            self.leverage_for(settings)
            equity,free = float(settings["accountEquity"]),float(settings["available"])
        px = self.ex.price_to_precision(BTC,v["level"])
        entry = positive(px)
        for field in ("tp","sl"):
            v[field] = positive(self.ex.price_to_precision(BTC,v[field]))
        sign = 1 if v["side"]=="long" else -1
        if not (sign*(v["tp"]-entry)>0 and sign*(entry-price)>=0 and sign*(price-v["sl"])>0):
            return "PRICE_OUTSIDE_ENTRY"
        risk = abs(entry-v["sl"])+entry*.0016
        base = min(20*lev/entry,free*.9*lev/entry,equity*RISK/risk)
        market = self.ex.market(BTC)
        limits = market["limits"]
        minimum = (limits["amount"]["min"] or 0)*positive(market["contractSize"])
        if base<=0 or base<minimum:
            return "SIZE_BELOW_MINIMUM"
        qty = self.size(BTC,base)
        if float(qty)*entry < (limits["cost"]["min"] or 0):
            return "NOTIONAL_BELOW_MINIMUM"
        v["chart_signal"] = self.signal
        b["legs"][key] = v
        if self.conn.paper:
            v.update(qty=qty,entry=price)
            self.save()
            await self.entry_alert(v)
        else:
            await self.submit(BTC,v,"entry",qty,orderType="limit",force="ioc",price=px,
                              presetStopLossPrice=str(v["sl"]),presetStopSurplusPrice=str(v["tp"]))
            await self.sync(time.time())
        return "ENTRY_SUBMITTED"

    def interval(self,now):
        busy = self.book["legs"] or self.book.get("structure_exit")
        ready = self.signal and self.signal["regime"]!="PAUSE" and now>=self.book["cooldown"]
        return 15 if busy or ready else 60

    async def bias(self,tf,period,ms):
        bucket = ms//period
        cached = self.bias_cache.get(tf)
        if not cached or cached[0]!=bucket:
            rows = await self.ex.fetch_ohlcv(BTC,tf,limit=205)
            self.bias_cache[tf] = (bucket,dow(closed(rows,period,ms)))
        return self.bias_cache[tf][1]

    async def refresh(self,now):
        ms = int(now*1000)
        if self.signal and self.signal["bar"]==(ms//300000-1)*300000:
            return
        count=getattr(self,"m5_count",200)
        m = await self.ex.fetch_ohlcv(BTC,"5m",limit=count+5)
        q = await self.bias("15m",900000,ms)
        h = await self.bias("1h",3600000,ms)
        self.signal = indicators(m,None,None,ms,bias=(q,h))
        self.candles = closed(m,300000,ms,count)

    async def tick(self,now):
        b = self.book
        if not self.conn.paper and not await self.sync(now):
            self.summary = "awaiting exchange fill confirmation"
            return
        await self.refresh(now)
        s = self.signal
        if not self.conn.paper and await self.technical_close():
            self.summary = "STRUCTURE closing, awaiting Bitget confirmation"
            return
        price = positive((await self.ex.fetch_ticker(BTC))["last"])
        if self.conn.paper and b["legs"]:
            low = high = price
            start = int(b.get("sample",now)//60)*60000
            if start < int(now//60)*60000:
                bars = await self.ex.fetch_ohlcv(BTC,"1m",since=start,limit=200)
                for row in bars:
                    if row[0] > b["opened"]*1000:
                        low,high = min(low,row[3]),max(high,row[2])
            await self.paper_exits(price,low,high,now)
        if not b["legs"] and (b.get("bar")!=s["bar"] or b.get("model")!="M5_RSI_TURN"):
            b["model"]="M5_RSI_TURN"
            b.update(anchor=s["mid"],step=s["step"],bar=s["bar"],last=price)
        pick = candidate(b,s,price) if now>=b["cooldown"] and 0<=now-b.get("sample",0)<b.get("sample_limit",60) else None
        reason = ("READY" if pick else "COOLDOWN" if now<b["cooldown"] else
                  "WAIT_FRESH_SAMPLE" if s["regime"]!="PAUSE" and not 0<=now-b.get("sample",0)<b.get("sample_limit",60)
                  else no_entry_reason(b,s,price))
        b.update(last=price,sample=now,sample_limit=75 if self.interval(now)==60 else 60)
        if pick:
            if s["trigger"] in ("OS_REBOUND","OB_REJECTION"):
                b["turn_bar"] = s["bar"]
            b["opened"] = now
            reason = await self.enter(*pick,price) or "ENTRY_NOT_SUBMITTED"
        b["entry_reason"] = reason
        self.save()
        cash = f" paper cash={b['cash']:.2f}" if self.conn.paper else ""
        self.summary = (f"BTCUSDT {price:.1f} H1={s['hour']} M15={s['quarter']} M5={s['micro']} "
                        f"{s['regime']} {s['trigger']} EMA9/21/55={'/'.join(format(v,'.1f') for v in s['ema'])} ATR14={s['atr']:.1f} RSI4={s['rsi']:.1f} "
                        f"anchor={b['anchor']:.1f} step={b['step']:.1f} "
                        f"open={len(b['legs'])}/5 closed={b['closed']}{cash} | entry={reason}")
        if now<b["cooldown"]:
            self.summary += " cooldown"
        for k,v in b["legs"].items():
            self.summary += f"\n{k} entry={v.get('entry','pending')} TP={v['tp']} SL={v['sl']}"


async def run(config,telegram):
    # Experimental build is deliberately opt-in and cannot be invoked in LIVE.
    if config.get("paper") and os.getenv("SENTINEL_GRID_V11_PAPER","").strip().lower()=="true":
        from .smart_grid_v11 import run as run_experiment
        return await run_experiment(config,telegram)
    from .connectors.bitget_conn import BitgetConnector
    c = dict(config,btc_grid=True,max_positions=CAP,symbols=[BTC])
    paper = c["paper"]
    mode = "PAPER" if paper else "LIVE"
    if not paper and os.getenv("SENTINEL_BASKET_PAPER","true").lower()=="true":
        raise RuntimeError("E2 LIVE staged only; refusing legacy live fallback. Explicit review and integration required.")
    if not 0<c["leverage"]<=20 or (not paper and not enabled(c)):
        raise RuntimeError("invalid grid settings")
    conn = BitgetConnector(api_key=c["api_key"],api_secret=c["api_secret"],
                           passphrase=c["api_passphrase"],paper=paper,futures=True,
                           leverage=c["leverage"],hedge_mode=True,margin_mode="cross",
                           demo_trading=False,allow_live_trading=not paper)
    basket = paper is True and os.getenv("SENTINEL_BASKET_PAPER","true").lower()=="true"
    v33 = basket and os.getenv("SENTINEL_BASKET_V33_PAPER","false").lower()=="true"
    v34 = basket and os.getenv("SENTINEL_BASKET_V34_PAPER","false").lower()=="true"
    v35 = basket and os.getenv("SENTINEL_BASKET_V35_PAPER","false").lower()=="true"
    if v35:
        from .basket_grid_v35 import BasketGrid, RULE, analytics
    elif v34:
        from .basket_grid_v34 import BasketGrid, RULE, analytics
    elif v33:
        from .basket_grid_v33 import BasketGrid, RULE
    elif basket:
        from .basket_grid_e2 import BasketGrid, RULE
    prefix = (("SENTINEL BASKET V3.5 " if v35 else "SENTINEL BASKET V3.4.1 " if v34 else "SENTINEL BASKET V3.3 " if v33 else "SENTINEL E2 DYNAMIC AVG V3.2 ") if basket else "SENTINEL SMART GRID ")+mode+" | "
    async def notify(message):
        log.info("%s%s",prefix,message)
        if telegram:
            try:
                await telegram._send(prefix+message,parse_mode="")
            except Exception:
                log.warning("Telegram unavailable")
    try:
        ex = conn._exchange
        ex.has["fetchCurrencies"] = False
        await ex.load_markets()
        market = ex.market(BTC)
        if not market["linear"] or not market["swap"] or market["settle"]!="USDT":
            raise RuntimeError("incorrect contract")
        if not paper:
            await verify_access(ex,c)
        grid = Grid(c,conn,[],notify,"/data/btc_grid_"+mode+".json")
        if basket and grid.book.get("legs"):
            basket=False
            prefix="SENTINEL SMART GRID PAPER | "
            await notify("Legacy positions open, staying on V1 until flat and restarted")
        if basket:
            grid.lock.close()
            grid=BasketGrid(c,conn,[],notify,"/data/btc_basket_v35_PAPER.json" if v35 else "/data/btc_basket_v34_PAPER.json" if v34 else "/data/btc_basket_v33_PAPER.json" if v33 else "/data/btc_basket_v2_PAPER.json")
        grid.init_book()
        grid.telegram = telegram
        single_mode = basket and not (v33 or v34 or v35)
        if single_mode:
            from . import grid_report_e2 as report
        if telegram:
            async def status(text):
                cmd = text.split()[0].split("@")[0].lower()
                if single_mode:
                    now=time.time()
                    b=grid.book
                    sig=getattr(grid,"report_signal",None)
                    reports=None
                    if cmd=="/restats":
                        return await notify(await grid.request_restats(now))
                    if cmd=="/stats":
                        reports=report.pages(b,sig,now)
                    elif cmd in ("/engines","/setups"):
                        reports=[report.TITLE+"\n"+report.engines(b,sig)]
                    elif cmd=="/engines6":
                        reports=[report.TITLE+"\nระบบ 6E ยกเลิกแล้ว · ใช้ /engines สำหรับ E2"]
                    elif cmd=="/engine" or cmd[1:].upper() in report.ENGINES:
                        parts=text.split()
                        key=parts[1].upper() if cmd=="/engine" and len(parts)>1 else cmd[1:].upper()
                        reports=[report.engine_detail(b,key,sig)] if key in report.ENGINES else ["ใช้ /engine E2 หรือ /e2"]
                    elif cmd=="/overview":
                        reports=[report.overview(b,sig,now)]
                    elif cmd=="/positions":
                        reports=[report.TITLE+"\n"+report.positions(b,now)]
                    elif cmd=="/history":
                        reports=[report.TITLE+"\n"+report.history(b)]
                    elif cmd=="/balance":
                        reports=[report.TITLE+f"\n💰 Balance {b['cash']:.4f} USDT\nEquity ≈ {b['cash']+b.get('floating',0):.4f} USDT\nบัญชีจำลอง PAPER"]
                    if reports is not None:
                        if grid.summary.startswith("scan blocked"):
                            reports[0]="⚠️ "+grid.summary+"\n"+reports[0]
                        for page in reports:
                            for part in report.chunks(page):
                                await telegram._send(part,parse_mode="")
                        return
                if basket and (v35 or v34) and cmd=="/setups":
                    return await notify(analytics(grid.book))
                if basket and cmd=="/positions":
                    return await telegram._send(prefix.rstrip(" |")+"\n"+basket_positions(grid.book),parse_mode="")
                if cmd in ("/stats","/history"):
                    msg = history(grid.book) if cmd=="/history" else stats(grid.book,grid.signal,paper,time.time())
                    if grid.summary.startswith("scan blocked"):
                        msg = grid.summary+"\n"+msg
                    return await telegram._send(prefix.rstrip(" |")+"\n"+msg,parse_mode="")
                if cmd in ("/status","/positions","/balance","/logic","/help"):
                    msg = grid.summary
                    if cmd in ("/help","/logic"):
                        msg = "BTC only | Dow H1/M15 | M5 HH/HL or LH/LL + EMA9/21/55 RSI4 ATR14 | OS<=30 rebound / OB>=70 rejection + candle | hedge 5 total | " + RULES + " | /stats /history /positions /balance"
                        if basket:
                            msg=RULE+" | /stats /history /positions /balance"+(" /overview /engines /e2 /restats /status" if single_mode else "")
                    elif cmd=="/balance" and not paper:
                        account = await grid.api("account/account",BTC,marginCoin="USDT")
                        msg = f"USDT equity={account['accountEquity']} free={account['available']}"
                    await notify(msg)
            telegram._handle_command = status
            telegram.start_polling(asyncio.get_running_loop())
        if single_mode:
            await notify("START | BTCUSDT · Bitget | "+RULE+f" | leverage={c['leverage']}x | scan 60s idle / 15s active · log 5m | /stats /engines /e2 /positions /history /restats")
            if grid.reset_notice:
                await notify(grid.reset_notice)
            log.info("%s%s",prefix,report.engine_log(grid.book))
        else:
            await notify(RULE if basket else f"Bitget BTCUSDT only | hedge | cross {c['leverage']}x | max 5 total | {RULES} | idle 60s active 15s log 15m | M5 signal chart | stats 10")
        last = None
        failed = False
        log_period=300 if single_mode else 900
        while True:
            try:
                started = time.time()
                await grid.tick(started)
                if last is None or int(started)//log_period!=int(last)//log_period or failed:
                    log.info("%s%s | scan=%ss",prefix,grid.summary,grid.interval(started))
                    last = started
                failed = False
            except Exception as exc:
                grid.summary = f"scan blocked {type(exc).__name__} code={error_code(exc)}"
                if not failed:
                    await notify(grid.summary)
                failed = True
            # Wake just after entry-bar close, even when idle. Include API latency in cadence.
            now = time.time()
            cadence = 15 if failed else grid.interval(now)
            period = getattr(grid,"entry_bar_ms",300000)//1000
            boundary = (int(started)//period+1)*period+1
            await asyncio.sleep(max(1,min(started+cadence,boundary)-now))
    finally:
        await conn.close()
