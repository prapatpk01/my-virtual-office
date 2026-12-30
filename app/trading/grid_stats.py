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
    a[reason]+=1


def history(b):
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
    if b.get("v2"):
        lines=[line.replace("ไม้","รอบ") for line in lines]
    return "\n".join(lines)


def stats(b,s,paper,now):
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
    if b.get("v2"):
        n=len((b.get("basket") or {}).get("fills",[]))
        lines=[line.replace("ปิดสะสม "+str(b["closed"])+" ไม้",f"ปิดสะสม {b['closed']} รอบ")
               .replace("หักค่าธรรมเนียมแล้ว","หักต้นทุนจำลองแล้ว")
               .replace("Structure 0",f"RSI {a.get('RSI',0)}")
               .replace(f"เปิด {len(legs)}/5",f"ถัว {n}/5 ไม้") for line in lines]
        if n:
            basket=b["basket"]
            lines.insert(1,f"ปิดบางส่วนรอบนี้ {basket.get('realized',0):+.4f} USDT · รวมใน Balance แล้ว")
            lines.insert(1,"เกณฑ์ปิดรายไม้ >0.45R" if n<=2 else "ปิดรวมเมื่อสุทธิ >0")
            lines.insert(1,f"Open Net ≈ {b['floating']:+.4f} USDT | Avg {next(iter(legs.values()))['entry']:,.1f}")
    return "\n".join(lines)
