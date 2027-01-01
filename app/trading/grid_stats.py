"""Bounded close journal and cumulative, fee-adjusted PAPER results."""
from datetime import datetime, timezone, timedelta

KST = timezone(timedelta(hours=9))


def stamp(ts):
    return datetime.fromtimestamp(ts,KST).strftime("%d/%m %H:%M") if ts else "—"


def record(b,key,v,now,reason,out=None,net=None,fee=None):
    rows=b.setdefault("history",[])
    rows.insert(0,dict(key=key,side=v["side"],entry=v["entry"],qty=v["qty"],
                       closed=now,reason=reason,exit=out,net=net,fee=fee))
    del rows[10:]
    if net is None:
        return
    a=b.setdefault("results",dict(w=0,l=0,flat=0,gains=0.,losses=0.,fees=0.,
                                   TP=0,SL=0,STRUCTURE=0))
    a["w" if net>0 else "l" if net<0 else "flat"]+=1
    a["gains"]+=max(net,0)
    a["losses"]+=max(-net,0)
    a["fees"]+=fee
    a[reason]=a.get(reason,0)+1


def history(b):
    if b.get("v2"):
        return basket_history(b)
    rows=b.get("history",[])
    lines=[f"🧾 ปิดล่าสุด {len(rows)}/10 ไม้ · ใหม่ → เก่า · KST"]
    if not rows:
        lines.append("ยังไม่มีรายการปิดที่บันทึกไว้")
    for i,r in enumerate(rows,1):
        net=r["net"]
        result="รอยืนยัน" if net is None else f"{net:+.3f} USDT"
        out="—" if r["exit"] is None else f"{r['exit']:,.1f}"
        icon="⚪" if not net else "🟢" if net>0 else "🔴"
        lines.extend([f"{i:02} {icon} {r['key'].upper()} · {r['reason']} · {result}",
                      f"   {stamp(r['closed'])}  {r['entry']:,.1f} → {out}"])
        if r.get("partials"):
            lines.append(f"   รวมปิดบางส่วน {r['partials']} ครั้ง +{r['partial_net']:.4f} USDT")
    if rows and any(r["net"] is None for r in rows):
        lines.append("LIVE เวลาเป็นเวลาตรวจพบการปิด · — ไม่มีข้อมูลยืนยัน")
    return "\n".join(lines)


def stats(b,s,paper,now):
    if paper and b.get("v2"):
        return basket_stats(b,s,now)
    price=b.get("last")
    legs=b["legs"]
    lines=[f"📊 BTCUSDT · M5 · {stamp(b.get('sample'))} KST"]
    if price:
        lines.append(f"ราคา {price:,.1f} · Grid {b['step']:,.1f} · Anchor {b['anchor']:,.1f}")
    if s:
        lines.extend([f"H1 {s['hour']}  |  M15 {s['quarter']}  |  M5 {s['micro']}",
                      f"{s['regime']} · {s['trigger']} · RSI4 {s['rsi']:.1f} · ATR14 {s['atr']:.1f}"])
    if b.get("entry_reason"):
        lines.append("Entry: "+b["entry_reason"])
    if b["cooldown"]>now:
        lines.append("พักเปิดไม้ถึง "+stamp(b["cooldown"])+" KST")
    open_lines=[]
    floating=0.
    for k,v in sorted(legs.items()):
        if not price or v.get("pending") or not v.get("qty"):
            open_lines.append(k.upper()+" · รอยืนยัน")
            continue
        pnl=(price-v["entry"])*float(v["qty"])*(1 if v["side"]=="long" else -1)
        floating+=pnl
        open_lines.extend([f"{k.upper()} · {v['qty']} BTC · {pnl:+.3f} USDT",
                           f"เข้า {v['entry']:,.1f} · TP {v['tp']:,.1f} · SL {v['sl']:,.1f}"])
    lines.extend(["",f"💰 ปิดสะสม {b['closed']} ไม้"])
    if paper:
        a=b.get("results",{})
        w,l,f=[a.get(k,0) for k in ("w","l","flat")]
        n=w+l+f
        g,d=a.get("gains",0),a.get("losses",0)
        wr=f"{100*w/n:.1f}%" if n else "—"
        pf=f"{g/d:.2f}" if d else ("∞" if g else "—")
        lines.extend([f"Balance {b['cash']:,.2f} · Equity ≈ {b['cash']+floating:,.2f} USDT",
                      f"สุทธิ {g-d:+.3f} · หักค่าธรรมเนียมแล้ว {a.get('fees',0):.3f} USDT",
                      f"ชนะ {w} · แพ้ {l} · เสมอ {f} | WR {wr} · PF {pf}",
                      f"TP {a.get('TP',0)} · SL {a.get('SL',0)} · Structure {a.get('STRUCTURE',0)}"])
        if n!=b["closed"]:
            lines.append(f"ผลคำนวณจาก {n} ไม้ที่มีรายละเอียด")
    else:
        lines.append("ยอดบัญชี /balance · ไม่ประมาณกำไรปิดจากราคาตลาด")
    lines.extend(["",f"📌 เปิด {len(legs)}/5 · PnL ก่อนค่าธรรมเนียม",*(open_lines or ["ไม่มีไม้เปิด"]),"",history(b)])
    return "\n".join(lines)


def color(value):
    return "🟢" if value>0 else "🔴" if value<0 else "⚪"


def basket_history(b):
    rows=b.get("history",[])[:10]
    lines=[f"🧾 HISTORY · {len(rows)}/10 รอบล่าสุด · KST · USDT"]
    if not rows:
        return lines[0]+"\nยังไม่มีรอบที่ปิดครบ"
    for i,r in enumerate(rows,1):
        net=r["net"]
        count=r.get("count") or r["key"].replace("basket","")
        lines.append(f"{i:02} {color(net)} {r['side'].upper()} ×{count} · {r['reason']} · {net:+.4f}")
        lines.append(f"{stamp(r['closed'])} · Avg {r['entry']:,.1f} → {r['exit']:,.1f}")
        lines.append(f"{float(r['qty']):.4f} BTC · ต้นทุน {r['fee']:.4f} · {r.get('setup') or '—'}")
        if r.get("partials"):
            lines.append(f"รวมทยอยปิด {r['partials']} ครั้ง {r['partial_net']:+.4f}")
    lines.append("Avg และขนาด ณ ปิดรอบ · สุทธิรวมทยอยปิดแล้ว")
    return "\n".join(lines)


def basket_positions(b):
    if b.get("eight"):
        from .basket_grid_eight import pnl
        legs=b["legs"]
        lines=[f"POSITIONS · {len(legs)}/8 · BTCUSDT PAPER"]
        for key,v in legs.items():
            lines.append(f"{key} {v['side'].upper()} · {stamp(v['opened'])} KST · {v['setup']}\n"
                         f"Entry {v['entry']:,.1f} × {v['qty']:.4f} BTC · TP {v['tp']:,.1f} · SL {v['sl']:,.1f}\n"
                         f"Risk {v['risk']:.2f} USDT · TP {v['target']:.2f}R · net {pnl(v,b['last']):+.4f}")
        for side in ("long","short"):
            group=[v for v in legs.values() if v["side"]==side]
            if group:
                qty=sum(v["qty"] for v in group)
                avg=sum(v["entry"]*v["qty"] for v in group)/qty
                lines.append(f"Σ {side.upper()} Avg Entry {avg:,.1f} · {qty:.4f} BTC")
        return "\n".join(lines)
    from .basket_grid import leg_values
    a=b.get("basket")
    v33=(a or {}).get("version")=="3.3"
    v34=(a or {}).get("version")=="3.4"
    if v34:
        from .basket_grid_v34 import leg_values
    elif v33:
        from .basket_grid_v33 import leg_values
    p=b.get("last")
    lines=[f"📍 POSITIONS · BTCUSDT · {stamp(b.get('sample'))} KST"]
    if not a:
        cap=6 if b.get("six") else 5
        return "\n".join(lines+[f"ไม่มีไม้เปิด · 0/{cap}"])
    cap=a.get("max_legs",5)
    n=len(a["fills"])
    q=a["unit"]
    side="LONG" if a["d"]==1 else "SHORT"
    total_qty=n*q
    avg=sum(entry*q for entry in a["fills"])/total_qty
    realized=a.get("realized",0)
    v=next(iter(b["legs"].values()))
    d=a["d"]
    times=a.get("times") or [None]*n
    lines.extend([f"{side} · {n}/{cap} ไม้ · {b.get('entry_reason','—')}",
                  f"Market {p:,.1f} · Setup {a.get('setup') or '—'}",
                  (f"Exit: TP {a['target']:.2f}R · Trail 0.35R gap 0.15R" if n<=2 else f"Exit: Basket ≥ {a['basket_r']:.2f}R") if v34 else
                  ("Exit: รายไม้เมื่อสุทธิ > 0.45R" if n<=2 else "Exit: ปิดทั้งชุดเมื่อสุทธิไม้เปิด > 0") if not v33 else
                  f"Exit: รายไม้ {a.get('target',.60):.2f}R · Trail 0.45R (ระยะ 0.15R)" if n<=2 else "Exit: ปิดทั้งชุดเมื่อสุทธิไม้เปิด ≥ 0.15R"])
    total_net=0.0
    if a.get("wt") and n<=2:
        lines.append("หรือกลับถึง VWAP เมื่อไม้กำไรสุทธิ" + (f" · {b['wt_vwap']:,.1f}" if b.get("wt_vwap") else ""))
    for i,entry in enumerate(a["fills"]):
        net,risk,tp=leg_values(a,entry,p)
        total_net+=net
        when=stamp(times[i] if i<len(times) else None)
        status="PROFIT" if net>0 else "LOSS" if net<0 else "FLAT"
        lines.extend(["",
                      f"{color(net)} POSITION #{i+1} · {side} · {status}",
                      f"Entry {entry:,.1f} · Qty {q:.4f} BTC",
                      f"Opened {when} KST" if when!="—" else "Opened —",
                      f"TP ≈ {tp:,.1f} · SL {a['stop']:,.1f}" if n<=2 else f"Basket exit ≈ {v['tp']:,.1f} · SL {a['stop']:,.1f}",
                      f"Net PnL {net:+.4f} USDT · {net/risk:+.2f}R"])
    lines.extend(["","━━━━━━━━━━━━━━━━",
                  f"Σ BASKET SUMMARY · {side} · {n}/{cap}",
                  f"Avg Entry {avg:,.1f}",
                  f"Total Qty {total_qty:.4f} BTC · Notional {total_qty*p:,.2f} USDT",
                  f"{color(total_net)} Open Net PnL {total_net:+.4f} USDT",
                  f"ทยอยปิด {realized:+.4f} · รวมรอบ ≈ {realized+total_net:+.4f} USDT",
                  f"Basket SL {a['stop']:,.1f} · งบเสี่ยง {a['risk']:.4f} USDT",
                  f"ระยะ Grid {b['step']:,.1f}"+(f" · ระดับถัดไป {a['fills'][0]-d*n*b['step']:,.1f}" if n<cap else " · เต็มแล้ว")])
    if n>=3:
        if v34:
            lines.append(f"Basket TP ≈ {v['tp']:,.1f} · สุทธิ ≥ {a['basket_r']:.2f}R")
        elif not v33:
            lines.append(f"Basket Breakeven ≈ {v['tp']:,.1f} · ต้องสุทธิ > 0")
        else:
            lines.append(f"Basket TP ≈ {v['tp']:,.1f} · สุทธิ ≥ 0.15R")
    else:
        lines.append("TP แยกรายไม้ตามที่แสดงด้านบน")
    lines.append("PnL สุทธิหลังต้นทุนจำลอง ณ ราคาล่าสุด")
    return "\n".join(lines)


def basket_stats(b,s,now):
    a=b.get("results",{})
    w,l,f=[a.get(k,0) for k in ("w","l","flat")]
    total=w+l+f
    gains,losses=a.get("gains",0),a.get("losses",0)
    wr=f"{100*w/total:.1f}%" if total else "—"
    pf=f"{gains/losses:.2f}" if losses else ("∞" if gains else "—")
    partial=(b.get("basket") or {}).get("realized",0)
    lines=["📊 OVERVIEW · BTCUSDT · PAPER · USDT",
           f"Balance {b['cash']:.4f} · Equity ≈ {b['cash']+b.get('floating',0):.4f}",
           f"รับรู้แล้ว {gains-losses+partial:+.4f} · รอบปิด {gains-losses:+.4f}",
           f"กำไรรวม +{gains:.4f} · ขาดทุนรวม -{losses:.4f}",
           f"ต้นทุนจำลองรอบปิด {a.get('fees',0):.4f} (หักแล้ว)",
           f"ปิด {b['closed']} รอบ · ชนะ {w} แพ้ {l} เสมอ {f}",
           f"WR {wr} · PF {pf} · TP {a.get('TP',0)} SL {a.get('SL',0)} RSI {a.get('RSI',0)}"]
    if b.get("macd_mode") or b.get("wt_mode"):
        lines[-1]=lines[-1].split(" RSI ")[0]
    if "engines" in b:
        lines.append("สถิติแยก E1–E6 · /engines" if b.get("six") else "สถิติแยก E1–E8 · /engines" if b.get("eight") else "สถิติแยก E1–E5 · /engines")
    if b.get("setups"):
        lines.append(f"Structure exits {a.get('STRUCTURE',0)} · /setups")
    if b.get("sample") and now-b["sample"]>120:
        lines.append("⚠️ ข้อมูลเกิน 2 นาที")
    if s:
        from .smart_grid import wt_text
        indicator=wt_text(s) if "wt" in s else f"MACD {s['macd']:.2f} · Signal {s['signal_line']:.2f} · Hist {s['hist']:+.2f}" if "macd" in s else f"RSI4 {s['rsi']:.1f}"
        lines.extend([f"H1 {s['hour']} · M15 {s['quarter']} · M5 {s['micro']}",
                      f"{indicator} · ATR {s['atr']:.1f} · {s['trigger']}"])
    if not b.get("basket"):
        lines.append(f"ราคาล่าสุด {b['last']:,.1f} · {b.get('entry_reason','—')}" if b.get("last") else "รอราคา")
    if b["cooldown"]>now:
        lines.append("พักถึง "+stamp(b["cooldown"])+" KST")
    return "\n".join(lines+["",basket_positions(b),"",basket_history(b)])
