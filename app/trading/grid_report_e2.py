"""Dedicated E2 single-grid Telegram reports and Railway telemetry."""
from . import basket_grid_e2 as e2
from . import grid_report_six as legacy
from . import grid_live_gate as live_gate
from .grid_stats import stamp,color
from .grid_engine_stats import averages,counts
from .grid_report_six import num,signed,percent,pf,duration,direction,chunks

TITLE="SENTINEL · E2 DYNAMIC AVG V3.2 · PAPER"
DIV="━━━━━━━━━━━━━━━━"
ENGINES={"E2":"EMA Pullback + MACD"}

def perf(b):
    r=b.get("results",{});w,l,f=(r.get(k,0) for k in ("w","l","flat"))
    return r,w,l,f,w+l+f,r.get("gains",0.),r.get("losses",0.)

def overview(b,s,now):
    s=s or {};r,w,l,f,n,g,loss=perf(b);a=b.get("basket") or {};floating=b.get("floating",0.)
    status="MIGRATING LEGACY · no new/add" if e2.old_round(b) else "SCANNING" if b.get("sample") and now-b["sample"]<=120 else "WAIT DATA"
    entry_tf,context_tf=("M5","M15") if e2.old_round(b) else ("M15","M30")
    lines=[TITLE,"📊 OVERVIEW · BTCUSDT · BITGET · KST",
        f"{status} · {stamp(b.get('sample'))} KST",
        f"Stats since {stamp(b.get('stats_since'))} · Initial {num(b.get('starting_cash'),2)} USDT",DIV,
        f"Balance {b['cash']:.4f} · Equity ≈ {b['cash']+floating:.4f} USDT",
        f"{color(g-loss)} Net closed {signed(g-loss)} · Open {signed(floating)}",
        f"Closed {n} · W {w} / L {l} / BE {f} · WR {percent(w,n)} · PF {pf(g,loss)}",
        f"Avg Win {signed(g/w if w else None)} · Avg Loss {signed(-loss/l if l else None)}",
        f"Total wins {signed(g)} · Total losses {signed(-loss)}",
        f"Expectancy {signed((g-loss)/n if n else None)} / รอบ · Cost {num(r.get('fees',0),4)}",
        f"TP {r.get('TP',0)} · SL {r.get('SL',0)} · Migration {r.get('MIGRATION',0)}",
        "", f"📡 E2 SIGNAL · {entry_tf} CLOSED",
        f"H1 {direction(s.get('hour'))} · {context_tf} {direction(s.get('quarter'))}",
        "EMA9/21/55 "+" / ".join(num(x) for x in s.get("ema",(None,None,None))),
        f"MACD {num(s.get('macd'),2)} · Signal {num(s.get('signal_line'),2)} · Hist {signed(s.get('hist'),2)}",
        f"ATR {num(s.get('atr'))} · VWAP entry filter {s.get('vwap_mode',e2.ENTRY_VWAP_MODE).upper()}",
        f"EMA {'✓' if s.get('ema_confirm') else '—'} · MACD {'✓' if s.get('macd_confirm') else '—'}",
        f"Signal {s.get('trigger','WAIT_DATA')} · Action {b.get('entry_reason','WAIT_DATA')}",
        f"1 active basket × 5 weighted positions · {e2.SIZING_MODE.upper()} 1/1/1/2/2 USDT · TP > 1.20R (1) / 0.80R (2) / 0.65R (3) / 0.50R (4) / 0.30R (5)",
        "ADD gates -0.30/-0.40/-0.55/-0.72R · minimum delay 5/5/15/15m"]
    quality=live_gate.review(b,now)
    lines.extend(["",f"LIVE REVIEW 20 JAN KST · {'ELIGIBLE FOR MANUAL REVIEW' if quality['eligible'] else 'PAPER TEST'}",
                  f"Rounds {quality['closed']}/{live_gate.MIN_ROUNDS} · PF target ≥ {live_gate.MIN_PF:.2f} · Max DD {num(quality['dd']*100 if quality['dd'] is not None else None,2)}% / 5.00%",
                  "LIVE manual activation only · no automatic order routing"])
    if b.get("restats_pending"):lines.append("🟠 RESTATS pending · รอปิดรอบเดิม")
    if b.get("cooldown",0)>now:lines.append(f"Cooldown ถึง {stamp(b['cooldown'])} KST")
    return "\n".join(lines)

def engines(b,s=None,**kw):
    row=b.get("engines",{}).get("E2",{})
    return "\n".join(["⚙️ E2 PERFORMANCE · EMA Pullback + MACD",*legacy.engine_lines(row,prefix=""),
                      "ระบบใหม่เปิดเฉพาะ E2 · ประวัติก่อน reset อาจรวม E2 รุ่นเดิม"])

def engine_detail(b,key,s=None):
    return TITLE+"\n"+engines(b,s)+"\n\n"+history(b,engine="E2")

def positions(b,now):
    if e2.old_round(b):
        return "🟠 LEGACY DRAIN · ไม่เปิด/เติมไม้ใหม่\n"+legacy.positions(b,now)
    a=b.get("basket")
    lines=["📍 POSITIONS · E2 · BTCUSDT · PAPER",f"Market {num(b.get('last'))} · {stamp(b.get('sample'))} KST",DIV]
    if not a:return "\n".join(lines+["⚪ FLAT · 0/5","รอ EMA Pullback + MACD"])
    p=b["last"];n=len(a["fills"]);v=e2.values(a,p);side="LONG" if a["d"]==1 else "SHORT"
    qs=e2.qtys(a)
    lines.extend([f"{direction(side)} · {n}/5 · {a['setup']}",
                  f"Opened {stamp(a['opened'])} KST · {duration(a['opened'],now)}",
                  f"ปิดพร้อมกันทั้งหมดเมื่อ Net Basket > {e2.target(a):.2f}R",
                  f"Model {a['entry_model']} · TP ladder "+ " / ".join(f"{x:.2f}R" for x in a.get("target_schedule",[e2.target(a)]))])
    recovery=a.get("entry_model") in e2.RECOVERY_MODELS
    if recovery and n<5:
        info=e2.next_add(a,p,now)
        lines.extend([f"Next #{info['next_leg']} · {info['status']} · Grid {num(info['grid'])}",
                      f"Loss ≤ -{info['gate']:.2f}R · effective price {num(info['threshold'])} · wait {info['wait']:.0f}s"])
    for i,level in enumerate(a["levels"]):
        q=qs[i]
        allocation=(f"Target {a['sizing_mode'].upper()} {a['amounts'][i]:.0f} USDT · Margin {num(a['margin_levels'][i],4)} · SL risk {num(a['risk_levels'][i],4)}" if a.get("amounts") else "Legacy equal sizing")
        if i<n:
            entry=a["fills"][i];net=q*(a["d"]*(p-entry)-e2.COST*(entry+p))
            if recovery:
                allocation=f"Margin {num(q*entry/a['leverage'],4)} · SL risk {num(e2.weighted.leg_risk(entry,a['stop'],q),4)} USDT (actual)"
            lines.extend(["",f"POSITION #{i+1} · {direction(side)} · {color(net)} FILLED",
                f"Entry {num(entry)} · Qty {q:.4f} BTC · {stamp(a['times'][i])} KST",allocation,
                f"Net {signed(net)} USDT · Basket TP {num(v['tp'])} · SL {num(a['stop'])}"])
        else:
            label="Grid trigger" if recovery else "Limit"
            lines.extend(["",f"GRID #{i+1} · ⏳ WAITING",f"{label} {num(level)} · Qty cap {q:.4f} BTC",allocation])
            if recovery:lines.append(f"Loss ≤ -{a['add_gates'][i-1]:.2f}R · delay ≥ {a['add_delays'][i-1]//60}m")
    lines.extend(["",DIV,"Σ WEIGHTED BASKET SUMMARY",
        f"Weighted Avg Entry {num(v['avg'])} · Total Qty {v['qty']:.4f} BTC",
        f"Notional {num(v['qty']*p,2)} USDT · Net {signed(v['net'])} USDT",
        f"Net R {signed(v['r'],3)}R / Target > +{e2.target(a):.2f}R",
        f"Active risk {num(v['risk'],4)} · Full grid budget {num(a['risk'],4)} USDT",
        f"Target net > {num(e2.target(a)*v['risk'],4)} USDT",
        f"Margin active {num(sum(q*entry/a['leverage'] for q,entry in zip(qs,a['fills'])) if a.get('leverage') else None,4)} · Full plan {num(a.get('planned_margin'),4)} USDT · {num(a.get('leverage'),0)}x",
        f"Basket TP ≈ {num(v['tp'])} · SL {num(a['stop'])}",
        f"Fixed spacing {num(b.get('step'))} · {a.get('spacing_driver','LEGACY')}",
        "Grid price/SL คงที่ · TP คำนวณใหม่เมื่อเติมไม้",
        ("PAPER sampled-price recovery · PnL หลังต้นทุนจำลอง" if recovery else "PAPER limit simulation · PnL หลังต้นทุนจำลอง")])
    return "\n".join(lines)

def history(b,engine=None):
    rows=b.get("engine_history",{}).get(engine,[]) if engine else b.get("history",[])
    rows=rows[:10]
    lines=[f"🧾 HISTORY · {len(rows)}/10 ล่าสุด · KST · USDT",DIV]
    for i,r in enumerate(rows,1):
        lines.extend([f"{i:02} {direction(r['side'])} ×{r.get('count','—')} · {r.get('engine','LEGACY')} · {r['reason']}",
                      f"{color(r.get('net') or 0)} Net {signed(r.get('net'))} · {signed(r.get('net_r'),3)}R / TP {num(r.get('target_r'),2)}R · {stamp(r['closed'])}",
                      f"Avg {num(r['entry'])} → {num(r.get('exit'))} · Qty {num(r['qty'],4)} BTC",
                      f"Cost {num(r.get('fee'),4)} · {r.get('exit_detail','—')} · {duration(r.get('opened'),r['closed'])}",
                      f"Model {r.get('entry_model','LEGACY')} · {r.get('entry_filter','—')}"])
    if not rows:lines.append("ยังไม่มีรอบปิด")
    return "\n".join(lines)

def pages(b,s,now):
    return [overview(b,s,now)+"\n\n"+engines(b,s),TITLE+"\n"+positions(b,now),TITLE+"\n"+history(b)]

def engine_log(b):
    row=b.get("engines",{}).get("E2",{});n,w,l,f,u=counts(row);aw,al=averages(row);g,loss=row.get("gain",0.),row.get("loss",0.)
    return f"ENGINE_METRICS | E2 N={n} W={w} L={l} BE={f} WR={percent(w,n)} PF={pf(g,loss)} net={signed(g-loss)} avg_win={signed(aw)} avg_loss={signed(al)}"

def scan_log(b,s,p,event):
    a=b.get("basket");n=len(a["fills"]) if a else 0
    r,w,l,f,count,g,loss=perf(b)
    close=stamp((s["bar"]+s.get("bar_ms",e2.ENTRY_BAR_MS))/1000) if s.get("bar") is not None and s.get("trigger")!="DATA_WAIT" else "—"
    msg=(f"SCAN | E2 DYNAMIC AVG V3.2 | BTCUSDT | M15 close={close} KST | px={p:.1f} | "
         f"H1={s.get('hour','—')} M30={s.get('quarter','—')} EMA={s.get('ema_confirm',False)} "
         f"MACD={num(s.get('macd'),2)}/{num(s.get('signal_line'),2)} hist={signed(s.get('hist'),2)} VWAP_FILTER={s.get('vwap_mode',e2.ENTRY_VWAP_MODE).upper()} "
         f"signal={s.get('trigger','WAIT_DATA')} action={event} | positions={n}/5")
    if a:
        v=e2.values(a,p)
        msg+=f" | avg={num(v['avg'])} qty={v['qty']:.4f} qty_plan={','.join(f'{q:.4f}' for q in e2.qtys(a))} sizing={a.get('sizing_mode','legacy_equal')} grid={','.join(num(x) for x in a['levels'])} next={num(a['levels'][n]) if n<5 else 'FULL'} TP={num(v['tp'])} SL={num(a['stop'])} net={signed(v['net'])} R={signed(v['r'],3)}/{e2.target(a):.2f}"
        if a.get("entry_model") in e2.RECOVERY_MODELS and n<5:
            info=e2.next_add(a,p,b.get("sample",0))
            msg+=f" | add_status={info['status']} add_R=-{info['gate']:.2f} add_px={num(info['threshold'])} wait={info['wait']:.0f}s"
    return msg+f" | balance={b['cash']:.4f} equity={b['cash']+b.get('floating',0):.4f} closed={count} WR={percent(w,count)} PF={pf(g,loss)} net_closed={signed(g-loss)}"

def trade_log(b,event):
    if event.startswith("CLOSE_"):
        r=b["history"][0]
        return (f"TRADE | E2 {event} | {r['side'].upper()} ×{r['count']} | avg={num(r['entry'])} exit={num(r['exit'])} "
                f"net={signed(r['net'])} R={signed(r.get('net_r'),3)} target={num(r.get('target_r'),2)} cost={num(r['fee'],4)} | reason={r['exit_detail']} | "+engine_log(b))
    a=b["basket"];v=e2.values(a,b["last"])
    return f"TRADE | E2 {event} | {a['entry_model']} | fill={num(a['fills'][-1])} qty={e2.qtys(a)[len(a['fills'])-1]:.4f} | {'LONG' if a['d']==1 else 'SHORT'} {len(a['fills'])}/5 | avg={num(v['avg'])} TP={num(v['tp'])} SL={num(a['stop'])} | Grid {', '.join(num(x) for x in a['levels'])} | net={signed(v['net'])} R={signed(v['r'],3)}/{e2.target(a):.2f}"
