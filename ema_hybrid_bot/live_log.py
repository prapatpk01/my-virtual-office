"""Presentation only. All timestamps refer to candle close unless noted."""
from datetime import datetime, timezone, timedelta
from math import isfinite
from council_policy import entry_required

class Plans(dict):
    details=()

def num(x,n=2):
    try:return f'{float(x):.{n}f}' if isfinite(float(x)) else '-'
    except (TypeError,ValueError,OverflowError):return '-'

def details(symbol,pair,rd,fd,trace,reasons,filters,plans,gaps):
    ns=pair.native_status or {}
    hs=pair.hunter_status or {}
    h=hs.get('diagnostics') or getattr(pair.hunter_signal,'diagnostics',None) or {}
    precision=2 if symbol in ('BTCUSDT','XAUUSDT') else 3
    price=lambda x:num(x,precision)
    def zone(a,b):return '-' if a is None or b is None else price(a)+'–'+price(b)
    def status(k):
        if k in plans:return 'CANDIDATE'
        if k in filters:return filters[k][0]
        return reasons[k] or '-'
    th='30M/2H' if symbol=='CLUSDT' else '15M/1H'
    lines=[
        ('TH_V22',f"TH {th} · {status('TH_V22')} | score {num(h.get('quality_score'),0)} · ADX {num(h.get('adx'))} · ATR {price(h.get('atr'))}"),
        ('EMA_V31B',f"EMA 15M/1H · {status('EMA_V31B')} | {ns.get('trigger') or '-'} · score {num(ns.get('score'),0)} · ADX {num(ns.get('adx'))} · CHOP {num(ns.get('chop'))}"),
        ('REGIME',f"Regime 15M/1H · {status('REGIME')} | {rd.get('regime') or '-'} · ADX {num(rd.get('adx'))} · zone {zone(rd.get('zone_low'),rd.get('zone_high'))}"),
        ('FIB',f"Fib 15M/1H · {status('FIB')} | EMA200 {price(fd.get('ema200'))} · zone {zone(fd.get('fib_low'),fd.get('fib_high'))} · retest {int(bool(fd.get('retest')))} · reclaim {int(bool(fd.get('reclaim')))}"),
        ('SMC',f"SMC 5M/15M/1H/4H · {status('SMC')} | sweep {trace.get('sweep','-')} · break {trace.get('displaced_break','-')} · retest {trace.get('retest','-')}")]
    return lines,gaps,filters

def position_health_badge(risk_label, sl_state):
    """Display only: paper risk labels plus explicit exchange SL status."""
    if sl_state!='VERIFIED':
        return '🔴 AT RISK · SL UNVERIFIED'
    if risk_label in ('HIGH','CRITICAL'):
        return '🔴 AT RISK'
    if risk_label=='LOW':
        return '🟢 HEALTHY'
    return '🟠 WATCH' if risk_label=='CAUTION' else '🟠 DATA PENDING'

def vote_health_badge(decision):
    if decision.action=='EXIT':
        return '🔴 EXIT'
    if decision.action=='HOLD' and decision.reason=='SUPPORTED':
        return '🟢 HEALTHY'
    return '🟠 WATCH'

def scan(kind,symbol,ts,q,d,votes,plans):
    root=symbol.split('/')[0].removesuffix('USDT')
    stamp=datetime.fromtimestamp(ts,timezone.utc).astimezone(timezone(timedelta(hours=9)))
    count=list(votes.values()).count
    action='SETUP '+('LONG' if d.side==1 else 'SHORT') if d.action=='ENTER' else d.action
    reason='NO_CANDIDATE' if d.reason=='NO_CONFIRMED_MAJORITY' and not plans else d.reason
    badge=vote_health_badge(d)+' · ' if kind in ('HEALTH VOTE','SHOCK VOTE') else ''
    tf='5M' if kind=='SHOCK VOTE' else '15M'
    rows=[f"[EMA {kind} {tf}] {badge}{root} · {action} · {stamp:%H:%M} KST",
          f"LONG {count(1)} · SHORT {count(-1)} · NEUTRAL {count(0)} | {reason}",
          f"Px {num(q[0],2 if root in ('BTC','XAU') else 3)} · spread {num(10000*(q[2]-q[1])/q[0])} bps · closed bars"]
    if plans:
        if kind in ('HEALTH VOTE','SHOCK VOTE'):
            rows.append('Candidates '+', '.join(plans)+' | exit quorum 3/5')
        else:
            rows.append('Candidates '+', '.join(f'{k} {count(votes[k])}/5 (need {entry_required(k)})' for k in plans)
                        +' | selected '+(d.selected or '-'))
    if plans.details:
        lines,gaps,filters=plans.details
        for k,line in lines:
            suffix=''
            if k in filters:
                why,val=filters[k]
                suffix=(' · score ' if why=='NEED_4_OF_5' else ' · net RR ')+num(val,0 if why=='NEED_4_OF_5' else 3)
            rows.append({1:'🟢 L',-1:'🔴 S',0:'⚪ N'}[votes[k]]+' '+line+suffix)
        if any(gaps):rows.append('Gaps 15M/1H '+ '/'.join('UNEXPECTED' if x<0 else str(x) for x in gaps))
    return '  │  '.join(rows)
