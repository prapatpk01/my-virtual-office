"""BTC virtual grid. One durable slot per level, native preset TP/SL on live IOC fills."""
import asyncio
from collections import Counter
from decimal import Decimal as D
import logging
import time

from .grid_stats import record, stats, history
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


def market_bias(hour, quarter):
    if "UNKNOWN" in (hour, quarter):
        return "PAUSE"
    if hour == quarter == "RANGE":
        return "BOTH"
    for side in ("LONG", "SHORT"):
        if side in (hour, quarter) and all(x in (side, "RANGE") for x in (hour, quarter)):
            return side
    return "PAUSE"


def direction(hour,quarter,micro,fast,medium,slow,rsi):
    bias = market_bias(hour,quarter)
    if micro == "UNKNOWN" or bias == "PAUSE":
        return "PAUSE"
    if bias == "BOTH":
        # Range grid only when the entry TF is also ranging.
        return "BOTH" if micro == "RANGE" and 30 < rsi < 70 else "PAUSE"
    # EMA55 is context, not a mandatory third confirmation.
    aligned = fast > medium if bias == "LONG" else fast < medium
    ok = 30 < rsi <= 65 if bias == "LONG" else 35 <= rsi < 70
    if ok and aligned and micro in (bias,"RANGE"):
        return bias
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
    bias = market_bias(hour,quarter)
    if bias == "PAUSE" or micro == "UNKNOWN":
        return "PAUSE","HTF_CONFLICT_OR_UNKNOWN"
    for side,turn,confirmed in (
        ("LONG","OS_REBOUND",previous<=30 and previous<rsi<=50 and body>0),
        ("SHORT","OB_REJECTION",previous>=70 and previous>rsi>=50 and body<0),
    ):
        if not confirmed:
            continue
        opposite = "SHORT" if side=="LONG" else "LONG"
        aligned = fast>medium if side=="LONG" else fast<medium
        # RSI turn needs a closed rejection candle and HTF permission.
        # Do not insist on a fully formed new Dow/EMA55 trend after a pullback.
        permitted = bias in (side,"BOTH") and micro != opposite and (aligned or micro=="RANGE")
        return (side if permitted else "PAUSE"),turn
    if rsi<=30 or rsi>=70:
        return "PAUSE",("OS_WAIT" if rsi<=30 else "OB_WAIT")
    if (previous<=30 and rsi<=50) or (previous>=70 and rsi>=50):
        return "PAUSE","WAIT_CANDLE"
    side = direction(hour,quarter,micro,fast,medium,slow,rsi)
    if side in ("LONG","SHORT"):
        # Directional pullback needs a closed candle resuming the HTF move.
        # Do not buy a falling candle or sell a rising one just to fill the grid.
        turn = (35<=rsi<=60 and previous<rsi and body>0) if side=="LONG" else (40<=rsi<=65 and previous>rsi and body<0)
        if not turn:
            return "PAUSE","WAIT_PULLBACK_CONFIRM"
        return side,"PULLBACK_CONFIRM"
    return side,("RANGE_GRID" if side=="BOTH" else "PULLBACK")


def closed(rows, period, now):
    end = now//period*period
    data = [r for r in rows if r[0] < end][-200:]
    if len(data)<60 or any(r[0]!=end-(len(data)-i)*period for i,r in enumerate(data)):
        raise ValueError("stale or missing bars")
    return data


def indicators(m,q,h,now,*,bias=None):
    m = closed(m,300000,now)
    quarter,hour = bias if bias is not None else (dow(closed(q,900000,now)),dow(closed(h,3600000,now)))
    micro = dow(m)
    c = [positive(r[4]) for r in m]
    tr = [max(positive(r[2]),p)-min(positive(r[3]),p) for r,p in zip(m[1:],c)]
    atr = wilder(tr,14)
    changes = [b-a for a,b in zip(c,c[1:])]
    prev,rsi = rsi4(changes[:-1]),rsi4(changes)
    fast,medium,slow = [ema(c,n) for n in (9,21,55)]
    regime,trigger = setup(hour,quarter,micro,fast,medium,slow,prev,rsi,c[-1]-positive(m[-1][1]))
    if atr<=0 or atr>.018*medium or tr[-1]>3*atr:
        regime,trigger = "PAUSE","VOLATILITY_GUARD"
    step = max(medium*.004,atr*.85)
    # First pullback at EMA9, subsequent levels one grid step deeper.
    first = c[-1] if trigger in ("OS_REBOUND","OB_REJECTION","PULLBACK_CONFIRM") else fast
    mid = medium if regime == "BOTH" else first + {"LONG":1,"SHORT":-1,"PAUSE":0}[regime]*step
    return dict(bar=m[-1][0],mid=mid,step=step,regime=regime,rsi=rsi,trigger=trigger,
                hour=hour,quarter=quarter,micro=micro,atr=atr,ema=(fast,medium,slow))


MODEL = "SMART_GRID_V1_1"
ANCHOR_BARS = 6
TURN_TRIGGERS = ("OS_REBOUND", "OB_REJECTION", "PULLBACK_CONFIRM")


def arm(book, signal, price):
    """Retain a grid across M5 closes; replace only a flat, stale/new setup."""
    if book["legs"]:
        return
    regime = signal["regime"]
    if regime == "PAUSE":
        book["armed_regime"] = "PAUSE"
        if "anchor" not in book:
            book.update(anchor=signal["mid"],step=signal["step"],bar=signal["bar"])
        book.setdefault("last",price)
        return
    turn = signal["trigger"] in TURN_TRIGGERS
    new_turn = turn and book.get("armed_turn") != signal["bar"]
    expired = signal["bar"]-book.get("bar",0) >= ANCHOR_BARS*300000
    drift = abs(signal["mid"]-book.get("anchor",signal["mid"])) > 2*signal["step"]
    if (book.get("model") != MODEL or book.get("armed_regime") != regime
            or new_turn or expired or drift or "anchor" not in book):
        book.update(model=MODEL,anchor=signal["mid"],step=signal["step"],
                    bar=signal["bar"],armed_regime=regime,
                    armed_turn=signal["bar"] if turn else None)
    book.setdefault("last",price)


def entry_check(book, signal, price):
    """Return (candidate, explicit no-entry reason); never chase outside the grid."""
    legs = book["legs"]
    a, step = book["anchor"], book["step"]
    prev = book["last"]
    regime = signal["regime"]
    if len(legs) >= CAP:
        return None,"MAX_POSITIONS"
    if regime == "PAUSE":
        return None,"SIGNAL_PAUSE:"+signal.get("trigger","WAIT")
    if abs(price-a)>5.25*step:
        return None,"OUTSIDE_GRID"
    turn = signal.get("trigger") in TURN_TRIGGERS
    if turn and book.get("turn_bar")==signal["bar"]:
        return None,"TURN_ALREADY_USED"
    reason = "WAIT_GRID_TOUCH"
    for side, sign in (("long",1),("short",-1)):
        if regime not in ("BOTH",side.upper()):
            continue
        # A directional grid cannot silently become an opposite grid while exposed.
        if legs and book.get("armed_regime", "BOTH") not in ("BOTH",side.upper()):
            reason = "WAIT_EXISTING_GRID"
            continue
        if regime=="BOTH" and (signal["rsi"]-50)*sign > -5:
            reason = "WAIT_RANGE_RSI"
            continue
        if (signal["rsi"]-50)*sign > 15:
            reason = "WAIT_RSI"
            continue
        for i in range(1,CAP+1):
            level = a-sign*i*step
            key = side+str(i)
            if key in legs:
                continue
            confirmed = turn and i==1 and not legs
            # A confirmed closed-bar turn can be filled within a quarter grid,
            # even if price already started moving in the intended direction.
            if confirmed and abs(price-level)<=.25*step:
                level = price
            else:
                fresh = (i==1 and not legs and book.get("bar")==signal["bar"]
                         and book.get("first_entry_bar")!=signal["bar"])
                crossed = sign*(prev-level)>0
                if not ((fresh or crossed) and 0 <= sign*(level-price) <= .25*step):
                    continue
            return (key,dict(side=side,level=level,tp=level+sign*TP_STEPS*step,
                            sl=level-sign*SL_STEPS*step,bar=signal["bar"])),"READY"
    return None,reason


def candidate(book, signal, price):
    return entry_check(book,signal,price)[0]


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
        msg = (f"BTCUSDT M5 | {key.upper()} | {v['qty']} BTC\n"
               f"Entry {v['entry']:,.1f}   TP {v['tp']:,.1f}   SL {v['sl']:,.1f}")
        snap = v.get("chart_signal") or self.signal
        if not self.telegram or not snap:
            return await self.notify(msg)
        msg += (f"\nH1 {snap['hour']} | M15 {snap['quarter']} | M5 {snap['micro']}"
                f"\nRSI4 {snap['rsi']:.1f} | ATR14 {snap['atr']:.1f} | Grid {self.book['step']:.1f}")
        task = asyncio.create_task(self.send_chart(msg,mode,key,dict(v),dict(snap),
                                                   self.candles,self.book["step"]))
        self.chart_tasks.add(task)
        task.add_done_callback(self.chart_tasks.discard)

    async def send_chart(self,msg,mode,key,v,s,rows,step):
        import tempfile
        try:
            from .grid_chart import render
            if not rows or rows[-1][0]!=s["bar"]:
                raw = await self.ex.fetch_ohlcv(BTC,"5m",since=s["bar"]-199*300000,limit=200)
                rows = closed(raw,300000,s["bar"]+300000)
            with tempfile.TemporaryDirectory() as folder:
                path = folder+"/sentinel-btc-m5.png"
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
        m = await self.ex.fetch_ohlcv(BTC,"5m",limit=205)
        q = await self.bias("15m",900000,ms)
        h = await self.bias("1h",3600000,ms)
        self.signal = indicators(m,None,None,ms,bias=(q,h))
        self.candles = closed(m,300000,ms)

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
        arm(b,s,price)
        elapsed = now-b.get("sample",0)
        if now<b["cooldown"]:
            pick,reason = None,"COOLDOWN"
        elif not 0<=elapsed<b.get("sample_limit",60):
            # Do not infer old crossings over a reconnect. A fresh sample is
            # persisted below and the next scan can evaluate real price movement.
            pick,reason = None,"WAIT_FRESH_SAMPLE"
        else:
            pick,reason = entry_check(b,s,price)
        b.update(last=price,sample=now,sample_limit=75 if self.interval(now)==60 else 60)
        if pick:
            result = await self.enter(*pick,price)
            reason = result or "ENTRY_NOT_SUBMITTED"
            if result=="ENTRY_SUBMITTED":
                if s["trigger"] in TURN_TRIGGERS:
                    b["turn_bar"] = s["bar"]
                b["first_entry_bar"] = s["bar"]
                b["opened"] = now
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
    if config.get("paper") is not True:
        raise RuntimeError("V1.1 is experimental and PAPER-only")
    from .connectors.bitget_conn import BitgetConnector
    c = dict(config,btc_grid=True,max_positions=CAP,symbols=[BTC])
    paper = c["paper"]
    mode = "PAPER" if paper else "LIVE"
    if not 0<c["leverage"]<=20 or (not paper and not enabled(c)):
        raise RuntimeError("invalid grid settings")
    conn = BitgetConnector(api_key=c["api_key"],api_secret=c["api_secret"],
                           passphrase=c["api_passphrase"],paper=paper,futures=True,
                           leverage=c["leverage"],hedge_mode=True,margin_mode="cross",
                           demo_trading=False,allow_live_trading=not paper)
    prefix = "SENTINEL SMART GRID V1.1 "+mode+" | "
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
        grid = Grid(c,conn,[],notify,"/data/btc_grid_PAPER_V11.json")
        grid.init_book()
        grid.telegram = telegram
        if telegram:
            async def status(text):
                cmd = text.split()[0].split("@")[0].lower()
                if cmd in ("/stats","/history"):
                    msg = history(grid.book) if cmd=="/history" else stats(grid.book,grid.signal,paper,time.time())
                    if grid.summary.startswith("scan blocked"):
                        msg = grid.summary+"\n"+msg
                    return await telegram._send(prefix.rstrip(" |")+"\n"+msg,parse_mode="")
                if cmd in ("/status","/positions","/balance","/logic","/help"):
                    msg = grid.summary
                    if cmd in ("/help","/logic"):
                        msg = "V1.1 BTC only | H1/M15 directional or range | M5 Dow + EMA9/21 (EMA55 context) | RSI4 turns + closed candle | range grid RSI<=45/>=55 | persistent anchor 6 bars | hedge 5 total | " + RULES + " | /stats /history /positions /balance"
                    elif cmd=="/balance" and not paper:
                        account = await grid.api("account/account",BTC,marginCoin="USDT")
                        msg = f"USDT equity={account['accountEquity']} free={account['available']}"
                    await notify(msg)
            telegram._handle_command = status
            telegram.start_polling(asyncio.get_running_loop())
        await notify(f"Bitget BTCUSDT only | hedge | cross {c['leverage']}x | max 5 total | {RULES} | idle 60s active 15s log 15m | M5 signal chart | stats 10")
        last = None
        failed = False
        while True:
            try:
                started = time.time()
                await grid.tick(started)
                if last is None or int(started)//900!=int(last)//900 or failed:
                    log.info("%s%s | scan=%ss",prefix,grid.summary,grid.interval(started))
                    last = started
                failed = False
            except Exception as exc:
                grid.summary = f"scan blocked {type(exc).__name__} code={error_code(exc)}"
                if not failed:
                    await notify(grid.summary)
                failed = True
            # Wake just after M5 close, even when idle. Include API latency in cadence.
            now = time.time()
            cadence = 15 if failed else grid.interval(now)
            boundary = (int(started)//300+1)*300+1
            await asyncio.sleep(max(1,min(started+cadence,boundary)-now))
    finally:
        await conn.close()
