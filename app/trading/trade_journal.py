"""Read-only views on the existing position ledger. Never infer exchange triggers."""
import json,math
from datetime import datetime,timezone,timedelta
from collections import Counter
from .aegis import candle

def snapshot(bar,ops,decision,shock,emergency,inds,rows,cap=None,adverse=None):
    try:
        fields="tss_bias structure_bias structure amd_phase trigger quality_score long_signal short_signal bias_4h ema9 ema21 atr atr_1h adx chop rvol rsi sk sk_signal macro bos choch ifvg_low ifvg_high sl poc val vah vwap profile_bars rejection engulf top bottom squeeze".split()
        def scalar(v):
            if hasattr(v,"item"):v=v.item()
            if isinstance(v,str):return v[:100]
            if isinstance(v,(float,int)) and math.isfinite(v):return v
        data={k:{f:scalar(d[f]) for f in fields if f in d and scalar(d[f]) is not None}
              for k,d in inds.items() if isinstance(d,dict)}
        result=dict(version=1,bar=int(bar),decision=decision.action,reason=decision.reason,
            support=decision.support,opposing=decision.opposing,independent=decision.independent,
            votes=[dict(engine=o.version,family=o.family,side=o.side,fresh=bool(o.fresh),
                        candidate=bool(o.candidate),strong=bool(o.strong)) for o in ops],
            market=emergency.mode,aegis=int(shock.score),shock_side=shock.direction,
            range_ratio=float(shock.range_ratio),volume_ratio=float(shock.volume_ratio),
            displacement=float(shock.displacement_ratio),structure_break=bool(shock.structure_break),
            indicators=data,m5=list(candle(rows[-1])),risk_cap=cap,adverse=None if adverse is None else bool(adverse))
        return json.loads(json.dumps(result,allow_nan=False,default=str))
    except Exception as exc:
        return dict(unavailable=type(exc).__name__)

def fmt(x):
    return f"{x:.8g}" if isinstance(x,(int,float)) else "—"

def when(t):
    return datetime.fromtimestamp(t,timezone(timedelta(hours=9))).strftime("%Y-%m-%d %H:%M:%S") if t else "—"

def groups(events):
    by={}
    for e in events:
        pid=e.get("position_id")
        if not pid or e.get("mode")!="LIVE":continue
        g=by.setdefault(pid,{"legs":[]})
        if e["event"]=="PARTIAL":g["legs"].append(e)
        elif e["event"] in ("OPEN","CLOSE"):g[e["event"]]=e
    result=[]
    for pid,g in by.items():
        o=g.get("OPEN",{});c=g.get("CLOSE",{});a=o or c
        if not a:continue
        engine=o.get("council_origin") or c.get("council_origin") or "UNKNOWN"
        v=c.get("exchange_round_trip") or {}
        result.append(dict(g,pid=pid,engine=engine,info=a,v=v,time=c.get("timestamp") or a.get("timestamp",0)))
    return sorted(result,key=lambda x:x["time"],reverse=True)

def summary(events):
    gs=groups(events)
    lines=["📊 Adaptive LIVE · Engine ผู้ส่งสัญญาณ","เฉพาะไม้ปิดที่ Bitget ยืนยัน · USDT"]
    for name in sorted({g["engine"] for g in gs}):
        rows=[g for g in gs if g["engine"]==name]
        done=[g for g in rows if g["v"].get("net_pnl") is not None]
        pnls=[g["v"]["net_pnl"] for g in done]
        win=sum(x>0 for x in pnls);loss=sum(x<0 for x in pnls)
        n=len(done);opened=sum("CLOSE" not in g for g in rows)
        reasons=Counter(g["CLOSE"].get("reason") or "UNKNOWN" for g in rows if "CLOSE" in g)
        lines.extend(["",name,f"{n} closed · {win}W/{loss}L/{n-win-loss}BE · WR "+(f"{100*win/n:.1f}%" if n else "—"),
            f"Net {sum(pnls):+.4f} · Fees {sum(g['v']['fees_usdt'] for g in done):.4f}",
            f"Open {opened} · Pending {len(rows)-n-opened}",
            " · ".join(f"{k} ×{v}" for k,v in reasons.items())])
    buckets={}
    for g in gs:
        d=g.get("OPEN",{}).get("decision_context") or {}
        pnl=g["v"].get("net_pnl")
        if pnl is None or not d.get("regime"):continue
        side=g["info"].get("direction")
        supporters="+".join(v["engine"] for v in d.get("votes",[]) if v["fresh"] and v["side"]==side)
        key=(g["info"]["symbol"].split("/")[0],g["engine"],d["regime"],supporters)
        buckets.setdefault(key,[]).append(pnl)
    if buckets:lines.append("Bitget · 10 กลุ่มล่าสุดตามสินทรัพย์ / เจ้าของ / ภาวะตลาด / เสียงสนับสนุน")
    for key,pnls in list(buckets.items())[:10]:
        lines.append(" ".join(key)+f" · {sum(x>0 for x in pnls)}/{len(pnls)}W · {sum(pnls):+.3f}")
    return "\n".join(lines+["/trades · /trade 1"])

def detail(events,cmd,args):
    gs=groups(events)
    if cmd=="/engines":return summary(events)
    if not gs:return "ยังไม่มีประวัติ LIVE ในช่วงนี้"
    if cmd=="/trades":
        lines=["📒 Adaptive LIVE · 10 ไม้ล่าสุด · KST"]
        for i,g in enumerate(gs[:10],1):
            a=g["info"];c=g.get("CLOSE",{})
            lines.append(f"{i}. {when(g['time'])} {a['symbol'].split('/')[0]} {a['direction']} · {g['engine']}\n{c.get('reason','OPEN')} · "+(fmt(g['v'].get('net_pnl')) if g["v"] else "รอยืนยัน" if c else "กำลังถือ"))
        return "\n".join(lines+["/trade 1 ดูรายละเอียดไม้ล่าสุด"])
    index=int(args[0]) if args and args[0].isascii() and args[0].isdigit() and len(args[0])<6 else 1 if not args else 0
    if not 1<=index<=len(gs):return f"เลือก /trade 1 ถึง /trade {len(gs)}"
    g=gs[index-1];a=g["info"];o=g.get("OPEN",{});c=g.get("CLOSE",{});v=g["v"]
    lines=[f"📒 {a['symbol']} {a['direction']} · {g['engine']}",g["pid"],
        f"เข้า {when(a.get('opened_at'))} KST",str(a.get("trigger") or "—"),
        f"Signal {fmt(o.get('signal_entry'))} · Fill {fmt(a.get('actual_entry_price') or a.get('entry'))}",
        f"Qty {fmt(o.get('size') or c.get('initial_size'))} · SL {fmt(o.get('sl'))} · TP {fmt(o.get('tp2'))}",
        f"Risk {fmt(a.get('initial_risk_usdt'))} USDT · Cost R {fmt(o.get('cost_r'))} · Net RR {fmt(o.get('net_rr'))}"]
    lines.append(f"Margin {fmt(o.get('margin_usdt'))} · Value {fmt(o.get('position_value'))} · Leverage {fmt(o.get('exchange_leverage'))}x · Quality {fmt(o.get('quality_score'))}")
    if o.get("entry_fill_verified") is False:lines.append("ราคาเข้าอยู่ระหว่างตรวจสอบ Fill")
    if c and a.get("opened_at"):lines.append(f"ถือ {(g['time']-a['opened_at'])/60:.1f} นาที")
    def evidence(e):
        d=e.get("decision_context") or {}
        if not d.get("votes"):return ["ไม่มีข้อมูลโหวตย้อนหลัง"]
        result=[f"{d['reason']} · independent {d['independent']} · AEGIS {d['aegis']} {d['market']}",
            " | ".join(x["engine"]+"/"+x["family"]+" "+(x["side"] if x["fresh"] else "STALE")+("*" if x["candidate"] else "") for x in d["votes"]),
            f"M5 O/H/L/C/V {' / '.join(map(fmt,d['m5'][1:]))}",
            f"Range {d['range_ratio']:.2f}x · Vol {d['volume_ratio']:.2f}x · Break {d['structure_break']}"]
        if d.get("regime"):result.append(f"Bitget · {d['regime']} · TP {d['reward_r']:.2f}R")
        return result
    lines.extend(evidence(o))
    for leg in g["legs"]:
        lines.append(f"ลด {fmt(leg.get('size'))} @ {fmt(leg.get('price'))} · {leg.get('reason')} {leg.get('council_reason','')}")
    if c:
        lines.extend([f"ปิด {when(c.get('timestamp'))} KST · {c.get('reason')} {c.get('council_reason','')}",
            f"Exit avg {fmt(v.get('close_price'))} · MFE {fmt(c.get('mfe_r'))}R · MAE {fmt(c.get('mae_r'))}R"])
        if c.get("reason")=="EXCHANGE_CLOSED":lines.append("Bitget ยืนยันปิดแล้ว · ยังระบุไม่ได้ว่า SL/TP หรือปิดเอง")
        if c.get("decision_context"):lines.extend(evidence(c))
        lines.append(f"Gross {fmt(v.get('gross_pnl'))} · Fee {fmt(v.get('fees_usdt'))} · Funding {fmt(v.get('funding_usdt'))}\nNet {fmt(v.get('net_pnl'))} USDT" if v else "รอ Bitget ยืนยันยอดสุทธิ")
    else:lines.append("กำลังถือ")
    for name,values in (o.get("decision_context") or {}).get("indicators",{}).items():
        if values:lines.append(name+" "+" · ".join(f"{k}={x}" for k,x in values.items()))
    return "\n".join(lines)[:3800]
