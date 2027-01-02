"""Presentation only: Sentinel 6E PAPER dashboard and Railway event log."""
from .grid_stats import stamp, color
from .basket_grid import COST, leg_values, DEFAULT_MAX_LEGS, SIX_MAX_LEGS
from .grid_engine_stats import averages, counts, classic_row, CAP6_START

TITLE = "SENTINEL GRID · V3.2 DYNAMIC HYBRID 6E · PAPER"
ENGINES = {
    "E1": "WaveTrend reversal", "E2": "EMA trend pullback", "E3": "SMC sweep",
    "E4": "VWAP 2σ reclaim", "E5": "BOS retest", "E6": "Volatility squeeze",
}
DIV = "━━━━━━━━━━━━━━━━"


def basket_cap(b):
    a=b.get("basket")
    return a.get("max_legs",DEFAULT_MAX_LEGS) if a else SIX_MAX_LEGS

DECISIONS = {
    "WAIT_SETUP": "ยังไม่มี Setup ที่ผ่านเงื่อนไข", "WAIT_H1": "โครงสร้าง H1 ยังไม่ชัด",
    "WAIT_NEW_BAR": "รอแท่ง M5 ใหม่", "VOLATILITY_GUARD": "ความผันผวนเกินเกณฑ์",
    "CONFLICT": "สัญญาณ LONG/SHORT ขัดแย้ง", "COOLDOWN": "พักหลัง SL",
    "SIZE_BELOW_MINIMUM": "ขนาดล็อตต่ำกว่าขั้นต่ำ", "HOLD": "ดูแล Basket ที่เปิดอยู่",
    "ADD_PAUSED": "เงื่อนไขเติมไม้ไม่ผ่าน", "SKIP_GAP": "ราคาเลยช่วง Grid ที่อนุญาต",
    "DATA_WAIT": "รอข้อมูลตลาด", "WAIT_DATA": "รอข้อมูลตลาด", "ADD": "เติมไม้ตามระดับ Grid",
    "PARTIAL_TP": "ทยอยปิดไม้กำไร", "CLOSE_TP": "ปิดรอบ TP", "CLOSE_SL": "ปิดรอบ SL",
    "CLOSE_STRUCTURE": "ปิดเมื่อโครงสร้างไม่สนับสนุน",
}
EXIT_NAMES = {
    "LEG_TARGET": "Net > 0.45R รายไม้", "VWAP_RETURN": "กลับถึง VWAP และสุทธิเป็นบวก",
    "MIXED_TP": "TP รายไม้ / VWAP", "BASKET_POSITIVE": "สุทธิไม้เปิด > 0",
    "STOP_PRICE": "แตะ Basket SL", "RISK_BUDGET": "ถึงงบขาดทุน Basket",
    "MIGRATION": "ย้ายระบบ 8E → 6E",
}


def num(x, digits=1):
    return "—" if x is None else f"{x:,.{digits}f}"


def signed(x, digits=4):
    return "—" if x is None else f"{x:+,.{digits}f}"


def direction(side):
    side = str(side or "").upper()
    return ("🟢 " if side == "LONG" else "🔴 " if side == "SHORT" else "⚪ ") + (side or "—")


def duration(start, end):
    if start is None or end is None or end < start:
        return "—"
    mins = int((end-start)//60)
    return f"{mins//60}h {mins%60:02}m" if mins >= 60 else f"{mins}m"


def percent(w, n):
    return f"{100*w/n:.1f}%" if n else "—"


def pf(g, l):
    return f"{g/l:.2f}" if l else "∞" if g else "—"


def bar_time(s):
    # Exchange OHLCV timestamps are the bar's OPEN, so display the close.
    t = (s or {}).get("bar") if (s or {}).get("trigger")!="DATA_WAIT" else None
    return stamp(t/1000+300) if t is not None else "—"


def performance(b):
    r = b.get("results", {})
    w, l, f = (r.get(k, 0) for k in ("w", "l", "flat"))
    g, loss = r.get("gains", 0.), r.get("losses", 0.)
    n = w+l+f
    return r, w, l, f, n, g, loss


def decision(event, s, b):
    s = s or {}
    a = b.get("basket") or {}
    if s.get("trigger") == "DATA_WAIT" and event in ("HOLD", "ADD_PAUSED", "SKIP_GAP"):
        return "ข้อมูลแท่งไม่พร้อม · ตรวจ TP/SL ด้วยราคาล่าสุด"
    if event.startswith("OPEN_"):
        return "เปิดรอบจาก " + event[5:]
    if event == "ADD_PAUSED":
        if a.get("e2_deep_m15_veto") and len(a.get("fills",[]))>=2 and s.get("quarter")==("SHORT" if a["d"]==1 else "LONG"):
            return "E2: M15 สวนทาง · งดเติมไม้ที่ 3–6"
        if a.get("engine") == "E5" and a.get("breakout_level") is not None:
            c = s.get("m5_close")
            if c is None or a["d"]*(c-a["breakout_level"]) <= 0:
                return "E5: M5 ยังไม่ยืนยันระดับ Breakout"
        if s.get("detail") == "VOLATILITY_GUARD":
            return "Volatility guard: งดเติมไม้"
        if s.get("hour") not in ("RANGE", "LONG" if a.get("d") == 1 else "SHORT"):
            return "H1 สวนทาง Basket"
    return DECISIONS.get(event, event)


def engine_hits(s):
    if not s or s.get("trigger")=="DATA_WAIT":
        return dict.fromkeys(ENGINES,"—")
    hits = s.get("patterns", [])
    return {k: "/".join(dict.fromkeys(x.rsplit("_", 1)[-1] for x in hits if x.startswith(k+"_"))) or "WAIT"
            for k in ENGINES}


def overview(b, s, now):
    r,w,l,f,n,g,loss = performance(b)
    a = b.get("basket") or {}
    cash = b["cash"]
    floating = b.get("floating", 0.)
    partial = a.get("realized", 0.)
    event = b.get("entry_reason", "WAIT_DATA")
    sample = b.get("sample")
    stale = sample is None or now-sample > 120
    s = s or {}
    status = "⚠️ STALE / WAIT DATA" if stale or not s or s.get("trigger") == "DATA_WAIT" else "🟢 SCANNING"
    lines = [
        TITLE, f"📊 OVERVIEW · BTCUSDT · BITGET · KST",
        f"{status} · อัปเดต {stamp(sample)}",
        f"Stats since {stamp(b.get('stats_since'))} KST · Initial {num(b.get('starting_cash'),2)} USDT",
        DIV,
        f"Balance       {cash:,.4f} USDT",
        f"Equity ≈      {cash+floating:,.4f} USDT",
        f"{color(g-loss+partial)} Realized PnL {signed(g-loss+partial)} USDT",
        f"{color(floating)} Open Net PnL {signed(floating)} USDT",
        f"Basket max {basket_cap(b)} ไม้"+(f" · รอบถัดไป {SIX_MAX_LEGS}" if basket_cap(b)!=SIX_MAX_LEGS else ""),
        "",
        "📈 PERFORMANCE · รอบที่บันทึกไว้ทั้งหมด",
        f"Closed {b.get('closed', 0)} · W {w} / L {l} / BE {f}",
        f"WR {percent(w,n)} · PF {pf(g,loss)}",
        f"Net closed {signed(g-loss)} · Expectancy {signed((g-loss)/n if n else None)} / รอบ",
        f"Sum wins {signed(g)} · Sum losses {signed(-loss)} (net)",
        f"Avg win {signed(g/w if w else None)} · Avg loss {signed(-loss/l if l else None)}",
        f"ต้นทุนจำลองรอบปิด {num(r.get('fees',0),4)} USDT (หักแล้ว)",
        f"TP {r.get('TP',0)} · SL {r.get('SL',0)} · Migration {r.get('MIGRATION',0)}",
    ]
    current=cap6_total(b)
    if current["n"]:
        lines.extend(["", "📌 6 ไม้ · อิง History ที่ยังอยู่ + รอบใหม่",
                      f"Closed {current['n']} · WR {percent(current['w'],current['n'])} · PF {pf(current['gain'],current['loss'])} · Net {signed(current['gain']-current['loss'])}"])
    other = n-r.get("TP",0)-r.get("SL",0)-r.get("MIGRATION",0)
    if other > 0:
        lines.append(f"Other exits {other}")
    if n != b.get("closed", 0):
        lines.append(f"คำนวณ WR/PF จาก {n} รายการที่มีผล PnL")
    lines.extend(["", "📡 MARKET & DECISION · M5 CLOSED",
                  f"Market {num(b.get('last'))} · M5 close {bar_time(s)} KST",
                  f"H1 {direction(s.get('hour'))} · M15 {direction(s.get('quarter'))} · M5 {direction(s.get('micro'))}",
                  f"WT {num(s.get('wt'))} / {num(s.get('wt2'))} · VWAP {num(s.get('vwap'))}",
                  f"ATR14 {num(s.get('atr'))} · EMA9/21/55 " + "/".join(num(x) for x in s.get("ema", (None,None,None))),
                  f"Signal {s.get('trigger','WAIT_DATA')}",
                  f"Action {event} · {decision(event,s,b)}"])
    if s.get("market_regime"):
        lines.append(f"Market regime {s['market_regime']} · Dynamic selection")
    if s.get("blocked_patterns"):
        lines.append("Filtered: "+", ".join(s["blocked_patterns"]))
    if b.get("restats_pending"):
        lines.append("🟠 RESTATS pending · รอปิด Basket เดิม")
    if b.get("cooldown",0)>now:
        lines.append(f"🟠 Cooldown ถึง {stamp(b['cooldown'])} KST")
    return "\n".join(lines)


def engine_lines(row, prefix="   "):
    n,w,l,f,u = counts(row)
    g,loss = row.get("gain",0.),row.get("loss",0.)
    aw,al = averages(row)
    lines=[f"{prefix}{color(g-loss)} N {n} · WR {percent(w,n)} · PF {pf(g,loss)} · Net {signed(g-loss)}",
           f"{prefix}W {w} · L {l} · BE {f}"+(f" · ไม่ทราบ {u}" if u else ""),
           f"{prefix}Avg Win {signed(aw)} · Avg Loss {signed(al)} USDT",
           f"{prefix}Expectancy {signed((g-loss)/n if n else None)} / รอบ"]
    if u:
        lines.append(prefix+"Avg Loss ไม่คำนวณเมื่อจำนวนรอบขาดทุนเก่ายังไม่ครบ")
    return lines


def cap6_total(b):
    rows=b.get("cap6_stats",{}).values()
    keys=("n","w","l","flat","unknown_nonwins","gain","loss")
    return {k:sum(r.get(k,0) for r in rows) for k in keys}


def engines(b, s=None, *, cap6_only=False):
    hits = engine_hits(s)
    a = b.get("basket") or {}
    title="⚙️ ENGINE PERFORMANCE · E1–E6"
    scope="ระบบ 6 ไม้ · จาก History ที่ยังเก็บไว้ + รอบใหม่" if cap6_only else "รอบ Classic ที่ระบุ Engine ได้ · สุทธิ USDT"
    lines=[title,scope]
    for k,name in ENGINES.items():
        row = b.get("cap6_stats" if cap6_only else "engines",{}).get(k,{})
        active = " · ACTIVE" if a.get("engine")==k else ""
        hit=hits[k]
        shown=direction(hit) if hit in ("LONG","SHORT") else hit
        lines.append(f"{k} {name}{active} · Signal {shown}")
        lines.extend(engine_lines(row))
        if not cap6_only:
            current=b.get("cap6_stats",{}).get(k,{})
            if current.get("n",0) and current.get("n",0)!=row.get("n",0):
                lines.append(f"   6 ไม้: N {current['n']} · WR {percent(current['w'],current['n'])} · Net {signed(current['gain']-current['loss'])}")
    if cap6_only:
        lines.extend(["",f"ตั้งแต่รุ่น 6 ไม้ {stamp(CAP6_START)} KST · ข้อมูลก่อนอัปเดตอิง History ที่เหลือ"])
        return "\n".join(lines)
    total=sum(b.get("engines",{}).get(k,{}).get("n",0) for k in ENGINES)
    legacy=b.get("eight_stats",{})
    legacy_n=sum(row.get("n",0) for row in legacy.values())
    legacy_net=sum(row.get("gain",0)-row.get("loss",0) for row in legacy.values())
    if legacy_n:
        lines.append(f"Legacy 8E (แยก) · {legacy_n} ไม้ · Net {signed(legacy_net)}")
    other=b.get("closed",0)-total-legacy_n
    if other>0:
        lines.append(f"ประวัติเก่าไม่ระบุ Engine {other} รายการ")
    lines.append("Overview รวมประวัติเดิม; Engine ใช้เฉพาะรอบที่ระบุเจ้าของได้")
    lines.append("ดูราย Engine: /e1 – /e6 · เฉพาะระบบ 6 ไม้: /engines6")
    return "\n".join(lines)


def engine_detail(b,key,s=None):
    row=b.get("engines",{}).get(key,{})
    curr=b.get("cap6_stats",{}).get(key,{})
    lines=[TITLE,f"⚙️ {key} · {ENGINES[key]}",DIV,"Classic · รอบทั้งหมดที่บันทึก Engine"]
    lines.extend(engine_lines(row,prefix=""))
    lines.append("ระบบ 6 ไม้ (History ที่เก็บไว้ + รอบใหม่)")
    lines.extend(engine_lines(curr,prefix=""))
    lines.extend(["",history(b,engine=key)])
    return "\n".join(lines)


def engine_log(b):
    parts=[]
    for k in ENGINES:
        r=b.get("engines",{}).get(k,{})
        n,w,l,f,u=counts(r);aw,al=averages(r)
        current=b.get("cap6_stats",{}).get(k,{})
        g,loss=r.get("gain",0.),r.get("loss",0.)
        parts.append(f"{k} N={n} W={w} L={l} BE={f} unknown={u} WR={percent(w,n)} PF={pf(g,loss)} net={signed(g-loss)} avg_win={signed(aw)} avg_loss={signed(al)} cap6_n={current.get('n',0)} cap6_net={signed(current.get('gain',0)-current.get('loss',0))}")
    return "ENGINE_METRICS | "+" | ".join(parts)


def positions(b, now):
    # The only independent-leg format is the existing 8E migration state.
    if b.get("eight"):
        from .grid_stats import basket_positions
        return basket_positions(b)
    a = b.get("basket")
    lines = ["📍 OPEN POSITIONS · BTCUSDT · PAPER", f"{stamp(b.get('sample'))} KST · Market {num(b.get('last'))}", DIV]
    if not a:
        return "\n".join(lines+[f"⚪ FLAT · 0/{SIX_MAX_LEGS} ไม้", "ยังไม่มี Position เปิดอยู่", "", "Σ BASKET SUMMARY", "Avg Entry — · Total Qty 0.0000 BTC", "Open Net PnL +0.0000 USDT"])
    fills, q, d = a["fills"], a["unit"], a["d"]
    n, p, stop = len(fills), b["last"], a["stop"]
    cap=basket_cap(b)
    avg = sum(fills)/n
    qty = q*n
    side = "LONG" if d==1 else "SHORT"
    be = (d+COST)*avg/(d-COST)
    totals = [leg_values(a,e,p) for e in fills]
    total_net = sum(x[0] for x in totals)
    sl_net = sum(leg_values(a,e,stop)[0] for e in fills)
    realized = a.get("realized",0.)
    times = a.get("times") or []
    vwap_rule=f"VWAP เมื่อสุทธิ > {a['vwap_min_r']:.2f}R" if a.get("vwap_min_r") else "VWAP เมื่อมีกำไร"
    lines.extend([f"{direction(side)} · {n}/{cap} ไม้ · {a.get('engine') or 'LEGACY'}",
                  f"Setup {a.get('setup') or '—'} · {b.get('entry_reason','—')}",
                  f"Opened {stamp(a.get('opened'))} KST · อายุ {duration(a.get('opened'),now)}",
                  f"Exit · รายไม้สุทธิ > 0.45R / {vwap_rule}" if n<=2 else "Exit · ปิดพร้อมกันเมื่อสุทธิไม้เปิด > 0"])
    for i,(e,(net,risk,tp)) in enumerate(zip(fills,totals),1):
        t=times[i-1] if i<=len(times) else None
        lines.extend(["", f"POSITION #{i} · {direction(side)} · {color(net)} {'PROFIT' if net>0 else 'LOSS' if net<0 else 'FLAT'}",
                      f"Entry {num(e)} · Qty {q:.4f} BTC",
                      f"Opened {stamp(t)} KST · {duration(t,now)}",
                      (f"TP ≈ {num(tp)}" if n<=2 else f"Basket BE ≈ {num(be)}")+f" · SL {num(stop)}",
                      f"Net {signed(net)} USDT · {signed(net/risk if risk else None,2)}R · Risk {num(risk,4)} USDT"])
    lines.extend(["", DIV, f"Σ BASKET SUMMARY · {direction(side)} · {n}/{cap}",
                  f"Avg Entry {num(avg)} · Total Qty {qty:.4f} BTC",
                  f"Notional {num(qty*p,2)} USDT · Basket BE ≈ {num(be)}",
                  f"{color(total_net)} Open Net PnL {signed(total_net)} USDT",
                  f"Partial realized {signed(realized)} ({a.get('partials',0)} ครั้ง)",
                  f"{color(total_net+realized)} Round Net ≈ {signed(total_net+realized)} USDT",
                  f"Basket SL {num(stop)} · งบเสี่ยง {num(a['risk'],4)} USDT",
                  f"Net ไม้เปิดที่ SL ≈ {signed(sl_net)} USDT",
                  f"Grid spacing {num(b.get('step'))}"])
    plan=a.get("grid_plan")
    if plan:
        lines.append(f"Entry regime {plan['regime']} · spacing driver {plan['spacing_driver']} · Entry ATR {num(plan['entry_atr'])}")
        lines.append("Grid / SL คงที่จนจบรอบ")
    if cap!=SIX_MAX_LEGS:
        lines.append(f"รอบเดิม {cap} ไม้ · รอบใหม่ใช้ {SIX_MAX_LEGS} ไม้")
    if n<cap:
        lines.append(f"Next grid ≈ {num(fills[0]-d*n*b['step'])} (เมื่อเงื่อนไขผ่าน)")
    else:
        lines.append(f"Grid เต็ม {cap}/{cap}")
    if a.get("breakout_level") is not None:
        lines.append(f"E5 breakout reference {num(a['breakout_level'])}")
    if a.get("e2_deep_m15_veto"):
        lines.append("E2 · ไม้ 3–6 งดเติมเมื่อ M15 สวนทางเท่านั้น")
    vwap = b.get("wt_vwap")
    if n<=2 and a.get("wt") and vwap is not None and d*(vwap-fills[0])>0:
        lines.append(f"VWAP exit reference {num(vwap)} ({vwap_rule})")
    lines.append("PnL หลังต้นทุนจำลอง · ไม่ใช่ Fill จริงจาก Exchange")
    return "\n".join(lines)


def history(b,engine=None):
    if engine:
        rows=b.get("engine_history",{}).get(engine)
        if rows is None:
            rows=[r for r in b.get("history",[]) if classic_row(r,engine)]
        rows=rows[:10]
    else:
        rows=b.get("history",[])[:10]
    title=f"🧾 HISTORY{(' · '+engine) if engine else ''} · {len(rows)}/10 ล่าสุด · KST · USDT"
    lines=[title,DIV]
    for i,r in enumerate(rows,1):
        net=r.get("net")
        engine=r.get("engine") or "LEGACY"
        # Independent 8E rows have keys such as E2-1 rather than basket2.
        legacy=str(r.get("key","")).startswith(tuple(k+"-" for k in (*ENGINES,"E7","E8")))
        if legacy:
            engine+=" (8E)"
        count=r.get("count") or "—"
        reason=r.get("reason","—")
        detail=EXIT_NAMES.get(r.get("exit_detail")) or EXIT_NAMES.get(reason)
        lines.extend([f"{i:02} · {direction(r.get('side'))} ×{count} · {engine}",
                      f"   {color(net) if net is not None else '⚪'} {reason} · Net {signed(net)} · {stamp(r.get('closed'))}",
                      f"   Avg {num(r.get('entry'))} → {num(r.get('exit'))} · {num(float(r['qty']),4) if r.get('qty') is not None else '—'} BTC",
                      f"   Cost {num(r.get('fee'),4)} · Hold {duration(r.get('opened'),r.get('closed'))}",
                      f"   Setup {r.get('setup') or '—'}"])
        if detail:
            lines.append(f"   Exit: {detail}"+(f" > {r['vwap_min_r']:.2f}R" if r.get("exit_detail")=="VWAP_RETURN" and r.get("vwap_min_r") else ""))
        if r.get("grid_plan"):
            lines.append(f"   Entry regime {r['grid_plan']['regime']} · {r['grid_plan']['kind']}")
        if r.get("partials"):
            lines.append(f"   รวม partial {r['partials']} ครั้ง {signed(r.get('partial_net'))}")
        lines.append("")
    if not rows:
        lines.append("ยังไม่มีรอบปิด")
    lines.append("Avg/Qty ณ ปิดรอบ · Net รวม partial แล้ว · "+("History ย้อนหลังจากรายการที่ยังเก็บไว้" if engine else "8E = ไม้ระบบเดิม"))
    return "\n".join(lines)


def pages(b,s,now):
    return [overview(b,s,now)+"\n\n"+engines(b,s), TITLE+"\n"+positions(b,now), TITLE+"\n"+history(b)]


def chunks(message, limit=3900):
    """Keep Telegram messages under its UTF-16 limit, preserving line boundaries."""
    def size(t): return len(t.encode("utf-16-le"))//2
    out=[]
    part=""
    for line in message.splitlines():
        while size(line)>limit:
            # Conservative character slicing also handles supplementary Unicode.
            end=limit//2
            if part:
                out.append(part)
                part=""
            out.append(line[:end])
            line=line[end:]
        candidate=part+"\n"+line if part else line
        if size(candidate)>limit:
            out.append(part)
            part=line
        else:
            part=candidate
    if part:
        out.append(part)
    return out


def scan_log(b,s,p,event):
    s=s or {}
    a=b.get("basket") or {}
    n=len(a.get("fills",[]))
    cap=basket_cap(b)
    floating=b.get("floating",0.)
    hits=engine_hits(s)
    candidates=" ".join(f"{k}={v}" for k,v in hits.items())
    _,w,l,f,count,g,loss=performance(b)
    line=(f"SCAN | BTCUSDT | M5 close={bar_time(s)} KST | px={p:.1f} | "
          f"H1={s.get('hour','—')} M15={s.get('quarter','—')} M5={s.get('micro','—')} | "
          f"WT={num(s.get('wt'))}/{num(s.get('wt2'))} VWAP={num(s.get('vwap'))} ATR={num(s.get('atr'))} | "
          f"{candidates} | setups={','.join(s.get('patterns',[])) or '—'} signal={s.get('trigger','WAIT_DATA')} action={event} | "
          f"reason={decision(event,s,b)} | positions={n}/{cap}")
    if s.get("market_regime"):
        line+=f" | regime={s['market_regime']} policy={s.get('hybrid_policy','—')} blocked={','.join(s.get('blocked_patterns',[])) or '—'}"
    if n:
        avg=sum(a["fills"])/n
        if n<=2:
            target="tp_legs="+"/".join(num(leg_values(a,e,p)[2]) for e in a["fills"])
        else:
            target="basket_be="+num((a['d']+COST)*avg/(a['d']-COST))
        next_grid=num(a["fills"][0]-a["d"]*n*b["step"]) if n<cap else "FULL"
        if a.get("grid_plan"):
            plan=a["grid_plan"]
            line+=f" entry_regime={plan['regime']} spacing={num(b.get('step'))} spacing_driver={plan['spacing_driver']}"
        line+=(f" owner={a.get('engine','LEGACY')} side={'LONG' if a['d']==1 else 'SHORT'} qty={n*a['unit']:.4f}"
               f" avg={num(avg)} {target} sl={num(a['stop'])} next_grid={next_grid}"
               f" open_net={signed(floating)} round_net={signed(floating+a.get('realized',0.))}")
    return line+f" | balance={b['cash']:.4f} equity={b['cash']+floating:.4f} | closed={b.get('closed',0)} WR={percent(w,count)} PF={pf(g,loss)} net_closed={signed(g-loss)}"


def trade_log(b,event):
    p=b.get("last")
    a=b.get("basket") or {}
    if event.startswith("CLOSE_"):
        r=b["history"][0]
        metrics=b.get("engines",{}).get(r.get("engine"),{})
        n,w,l,f,u=counts(metrics)
        aw,al=averages(metrics)
        g,loss=metrics.get("gain",0.),metrics.get("loss",0.)
        return (f"TRADE | {stamp(b.get('sample'))} KST | {event} | {r.get('engine','LEGACY')} {r['side'].upper()} ×{r.get('count','—')} | "
                f"setup={r.get('setup','—')} reason={r.get('exit_detail',r['reason'])} | "
                f"avg={num(r['entry'])} exit={num(r['exit'])} qty={r['qty']:.4f} | "
                f"net={signed(r['net'])} cost={num(r['fee'],4)} partial={signed(r.get('partial_net',0))} | "
                f"hold={duration(r.get('opened'),r.get('closed'))} balance={b['cash']:.4f} | "
                f"engine_N={n} WR={percent(w,n)} PF={pf(g,loss)} engine_net={signed(g-loss)} avg_win={signed(aw)} avg_loss={signed(al)}")
    n=len(a["fills"])
    cap=basket_cap(b)
    side="LONG" if a["d"]==1 else "SHORT"
    base=f"TRADE | {stamp(b.get('sample'))} KST | {'OPEN' if event.startswith('OPEN_') else event} | {a.get('engine','LEGACY')} {side} | setup={a.get('setup','—')} | "
    avg=sum(a["fills"])/n
    if event=="PARTIAL_TP":
        x=b["last_partial"]
        base+=f"reason={x.get('exit_detail','TP')} entry={num(x['entry'])} exit={num(x['exit'])} qty={a['unit']:.4f} net={signed(x['net'])} | "
    else:
        base+=f"entry={num(a['fills'][-1])} qty={a['unit']:.4f} | "
    if n<=2:
        # Each leg has its own target, not a shared basket TP.
        target="tp_legs="+"/".join(num(leg_values(a,e,p)[2]) for e in a["fills"])
    else:
        target="basket_be="+num((a['d']+COST)*avg/(a['d']-COST))
    return base+f"positions={n}/{cap} avg={num(avg)} {target} sl={num(a['stop'])} risk={num(a['risk'],4)} | open_net={signed(b.get('floating',0))} balance={b['cash']:.4f}"
