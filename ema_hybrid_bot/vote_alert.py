"""Reporting only. Never recalculate signals or send exchange orders."""
from council_policy import entry_required
from engine_v52 import VERSIONS
LABELS={k:VERSIONS[k] for k in ('EMA_V31B','TH_V22','REGIME','FIB','SMC')}
DIR={1:'🟢 LONG',-1:'🔴 SHORT',0:'⚪ NEUTRAL'}

def lines(votes,plans,pair):
    n=pair.native_status or {}
    h=pair.hunter_status or {}
    basis={'TH_V22':'EMA21/55','EMA_V31B':'WMA10/20','REGIME':'แนวโน้ม H1',
           'FIB':'EMA20/50 H1','SMC':'โครงสร้าง M15'}
    setup={'TH_V22':'Pullback + BOS','EMA_V31B':n.get('trigger') or 'Momentum',
           'REGIME':'Trend / Range setup','FIB':'Fib + EMA200 + reclaim','SMC':'Sweep + retest'}
    counts=list(votes.values()).count
    out=[f'Long {counts(1)}/5   Short {counts(-1)}/5   Neutral {counts(0)}/5']
    for key,label in LABELS.items():
        side=votes[key]
        if key in plans:
            why=f'★ {setup[key]} · {counts(side)}/5 (need {entry_required(key)})'
        else:
            why=basis[key]+(' ไม่ชัด' if not side else ' ขึ้น' if side==1 else ' ลง')
            if key=='TH_V22':why+=' · '+str(h.get('reason') or '')[:32]
            if key=='EMA_V31B':why+=' · '+str(n.get('arbitration') or '')[:32]
        e=(getattr(plans,'journal_diagnostics',{}) or {}).get(key,{})
        if e.get('quality_reason'):
            why=e['quality_reason']+(' · '+f'{counts(side)}/5 (need {entry_required(key)})' if key in plans else '')
        out.append(f'{DIR[side]}  {label} · {why}')
    return '\n'.join(out)

def report(votes,plans,pair,d,ts):
    import datetime as dt
    stamp=dt.datetime.fromtimestamp(ts,dt.timezone.utc).strftime('%d %b %H:%M UTC')
    rows=[dict(engine=label,direction={1:'LONG',-1:'SHORT',0:'NEUTRAL'}[votes[k]],
               candidate=k in plans,selected=k==getattr(d,'selected',None) and d.action=='ENTER')
          for k,label in LABELS.items()]
    return dict(vote_text=lines(votes,plans,pair),vote_time=stamp,vote_rows=rows,
                vote_action=d.action,vote_reason=getattr(d,'reason',''),
                vote_result=(f'PASS {LABELS.get(d.selected,d.selected)} · ต้อง {entry_required(d.selected)}/5 · รอตรวจความเสี่ยง' if d.action=='ENTER' else 'WAIT · '+d.reason),
                vote_label=' / '.join(f'{LABELS[k]} {DIR[votes[k]]}' for k in plans))

def caption(symbol,p,event,tf,entry,source,fmt):
    target=(f"TP {fmt(p.get('tp2'))}" if p.get('single_tp') else f"TP1 {fmt(p.get('tp1'))} · TP2 {fmt(p.get('tp2'))}")
    if event=='CANDIDATE VOTE':
        head=['📡 EMA HYBRID · CANDIDATE / WATCH',f"{symbol} · {p['vote_time']}",
              'ยังไม่ได้เปิด Position · NO ORDER PLACED',p['vote_label'],p['vote_result'],
              f"ราคาปิด {fmt(p['reference'])}"]
    elif p.get('entry_warning'):
        status='ยืนยัน SL ไม่ได้ · ตรวจ Bitget ทันที' if p.get('sl_unverified') else 'SL verified'
        head=[f"⚠️ ENTRY FILL · {symbol} · {p['side'].upper()}",
              f"{p['entry_warning']} · {status}",
              f"Fill {fmt(entry)} · {source} · Qty {p['qty']}",
              f"SL {fmt(p['sl'])} · {target}"]
    elif p.get('emergency_exit'):
        head=[f"⚠️ ENTRY FILL · {symbol} · {p['side'].upper()}",
              f"{p['emergency_reason']} · กำลังปิดฉุกเฉิน",
              f"Fill {fmt(entry)} · {source} · Qty {p['qty']}",f"SL ตามแผน {fmt(p['sl'])}"]
    else:
        head=[f"✅ EMA HYBRID · ENTRY FILL · {p['side'].upper()}",f"{symbol} · รอบโหวต {p['vote_time']}",
              f"{p.get('engine_version') or LABELS.get(p['engine'],p['engine'])} · Qty {p['qty']}",
              f"Fill {fmt(entry)} · {source}",f"SL {fmt(p['sl'])} ✓ · {target}",
              f"ความเสี่ยงประมาณ {fmt(p.get('fill_risk_usdt'))} USDT"]
    if event=='ENTRY FILL' and not p.get('emergency_exit') and p.get('single_tp'):
        head.append(f"เป้า TP {float(p.get('tp2_r',0)):.2f}R × 100% · SL structure +0.20 ATR")
    elif event=='ENTRY FILL' and not p.get('emergency_exit') and p.get('tp1_share')=='0.60':
        head.append('เป้า TP1 1.22R × 60% · TP2 2R × 40% · BE +0.15R')
    footer=('Closed '+tf+' · EMA10/50/200 · RSI14 · Volume' if event=='ENTRY FILL'
            else 'เฉพาะมุมมองจากแท่งปิด '+tf+' · ไม่ใช่ราคา Fill')
    return '\n'.join(head+[p['vote_text'],footer])
