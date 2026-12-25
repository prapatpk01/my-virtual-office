"""Presentation-only Railway log format for Sentinel Structure.

Stable strategy keys, ledger schemas, risk decisions and cadence are unchanged.
Every event is one physical log record for Railway mobile.
"""
from math import isfinite
from . import sentinel_v6_config as v6cfg

MODULE_SHORT = {
    "BB_TRENDLINE": "BB/TL",
    "OB_STRUCTURE_VWAP": "OB/VWAP",
    "FIB_TRENDLINE_PROFILE": "FIB/VP",
    v6cfg.MODULE: "EMA/STRUCTURE",
}


def label(version):
    return f"SENTINEL V{str(version).removeprefix('STRUCTURE')}"


def symbol_short(symbol):
    return str(symbol).split("/")[0]


def _value(x, spec=".2f"):
    try:
        val = float(x)
        return format(val, spec) if isfinite(val) else "N/A"
    except (ValueError, TypeError):
        return "N/A"


def _counts(counts):
    return ", ".join(f"{key}={value}" for key,value in sorted(counts.items())) or "none"


def scan(version, symbol, price, closed_at, kind, signal_type, reason, q, module):
    if str(version)==v6cfg.VERSION:
        if reason=="POST_EXIT_COOLDOWN":
            return f"[{label(version)} | {kind}] {symbol_short(symbol)} {closed_at} | HOLD: POST_EXIT_COOLDOWN | Remaining={q.get('cooldown_remaining_min','N/A')}m | Px={_value(price,'.6g')}"
        return " | ".join([f"[{label(version)} | {kind}] {symbol_short(symbol)} {closed_at}",
            f"{signal_type}: {reason}", f"Px={_value(price,'.6g')}",
            f"1H={q.get('regime','N/A')} {q.get('structure','N/A')} EMA9/21={_value(q.get('ema9_1h'),'.6g')}/{_value(q.get('ema21_1h'),'.6g')}",
            f"15M EMA9/21={_value(q.get('ema9_15m'),'.6g')}/{_value(q.get('ema21_15m'),'.6g')} Zone={_value(q.get('zone_low'),'.6g')}-{_value(q.get('zone_high'),'.6g')}",
            f"Touch={'YES' if q.get('touches') else 'WAIT'} MicroBOS={'PASS' if q.get('micro_bos') else 'WAIT'} ADX1H={_value(q.get('adx'))} RVOL15M={_value(q.get('rvol'))}",
            f"SL={_value(q.get('sl_pct'))}% NetRR={_value(q.get('net_rr'))} (min {v6cfg.MIN_NET_RR}) V6 TP1={v6cfg.TP1_R}R TP2={v6cfg.TP2_R}R"])
    statuses=q.get("modules") or {}
    parts=[f"[{label(version)} | {kind}] {symbol_short(symbol)} {closed_at}",
           f"{signal_type}: {reason}", f"Px={_value(price,'.6g')}",
           f"Context={q.get('regime','N/A')}",
           module_summary(q) if str(version)=="STRUCTURE3.2" else " ".join(f"{short}={statuses.get(raw,'-')}" for raw,short in MODULE_SHORT.items() if raw!=v6cfg.MODULE),
           f"Veto={q.get('veto','N/A')}"]
    if q.get("shock_ratios"):
        ratios=q["shock_ratios"]
        parts.append(f"TR/ATR 15M={_value(ratios.get('15M'))} 1H={_value(ratios.get('1H'))} (limit 3.5)")
    if module and module!="NONE":
        parts.append(f"Selected={MODULE_SHORT.get(module,module)}")
    for side,p in sorted((q.get("veto_candidates") or {}).items()):
        parts.append(f"{side.upper()} {MODULE_SHORT.get(p.get('module'),p.get('module','?'))}"
                     f"{' WATCH' if p.get('watch') else ''} Q={_value(p.get('score'))} RR={_value(p.get('net_rr'))}")
    return " | ".join(parts)


def replay(version, symbol, checked, setups, vetoes, reasons):
    modules=" ".join(f"{short}={setups.get(raw,0)}" for raw,short in MODULE_SHORT.items() if raw!=v6cfg.MODULE)
    return (f"[{label(version)} | REPLAY] {symbol_short(symbol)} | {checked} closed 15M bars | "
            f"Setups={sum(setups.values())} ({modules}) | Veto P/S/H={vetoes.get('PASS',0)}/{vetoes.get('SOFT_VETO',0)}/{vetoes.get('HARD_VETO',0)}"
            f" | Wait: {_counts(reasons)} | " + ("Historical direct/staged setups; no pending-watch or fills/PnL" if version=="STRUCTURE3.2" else "Historical same-bar setups only; no pending-watch or fills/PnL"))


def heartbeat(version, paper, elapsed, delay, interval, positions, status):
    return (f"[{label(version)} | HEARTBEAT 30M] {'PAPER' if paper else 'LIVE'} | "
            f"{status} | Open={positions} | Cycle={elapsed:.1f}s | Next={delay:.0f}s | Exec={interval}s")


def activity(version, counts, rejects):
    scans={k.removeprefix("SCAN:"):v for k,v in counts.items() if k.startswith("SCAN:")}
    candidates={k.removeprefix("CANDIDATE:").upper():v for k,v in counts.items() if k.startswith("CANDIDATE:")}
    return (f"[{label(version)} | ACTIVITY] Since start | Scan records={sum(scans.values())} | "
            f"Reasons: {_counts(scans)} | Candidates: {_counts(candidates)} | Entry blocks: {_counts(rejects)}")


def stats(version, snapshot):
    p=snapshot["structure_v6_view" if version==v6cfg.VERSION else "structure_v3_view"]
    series="V6" if version==v6cfg.VERSION else "V3 series"
    return (f"[{label(version)} | STATS] PAPER {series} | "
            f"Closed={p['trades']} | W/L/BE={p['wins']}/{p['losses']}/{p['breakeven']} | "
            f"Net={p['net_pnl']:+.2f} USDT | Open(account)={snapshot['open_positions']}")


def module_details(version, symbol, closed_at, q):
    """One compact, searchable line per module; counts aren't probabilities."""
    details=q.get("details") or {}
    statuses=q.get("modules") or {}
    global_block=q.get("reason") if q.get("regime") in ("SHOCK","WARMUP","WAIT_DATA") else None
    result=[]
    for raw,short in MODULE_SHORT.items():
        if raw==v6cfg.MODULE:continue
        d=details.get(raw)
        tag=f"[{label(version)} | MODULE] {symbol_short(symbol)} {closed_at} {short}"
        if not d:
            result.append(f"{tag} | NOT_EVALUATED | {global_block or q.get('diagnostic_error') or 'DIAGNOSTICS_UNAVAILABLE'}")
            continue
        status=f"BLOCKED:{global_block}" if global_block else statuses.get(raw,"WAIT")
        values=d["values"]
        # Keep meaningful required thresholds alongside actual observations.
        units={"GapATR":"ATR","TLgapATR":"ATR","BBgapATR":"ATR","BOSgapATR":"ATR","BodyATR":"ATR","OBgapATR":"ATR","OBfarGapATR":"ATR",
               "VWAPgapATR":"ATR","ImpulseATR":"ATR","VPgapATR":"ATR","FibPct":"%","ClosePct":"%"}
        rendered=[]
        for k,val in values.items():
            spec=".2f" if k in units else ".0f" if k in ("BOSage","SwingAge") else ".6g"
            rendered.append(f"{k}={_value(val,spec)}{units.get(k,'') if val is not None else ''}")
        # When a setup is globally blocked do not mistake a complete checklist
        # for an executable signal; the explicit status precedes all metrics.
        line=(f"{tag} | {status} | Watch={d['side']} {d['setup']} | Checks={d['passed']}/{d['total']}"
              f" | Missing={','.join(d['missing']) or 'none'} | "+" ".join(rendered))
        risk=d.get("risk")
        if risk:
            line+=(f" | Risk={risk['reason']} SL={_value(risk['sl_pct'])}%/{_value(risk['sl_atr'])}ATR"
                   f" NetRR={_value(risk['net_rr'])} (min 1.15) Q={_value(risk.get('score'))} Entry={_value(risk['entry'],'.6g')}")
        result.append(line)
    return result


def module_summary(q):
    """Three short parts in the same symbol scan event, not three log records."""
    chunks=[]; details=q.get('details') or {}; watches=q.get('watches') or {}; statuses=q.get('modules') or {}
    fields={'BB_TRENDLINE':('GapATR','TLgapATR','BBgapATR'),
            'OB_STRUCTURE_VWAP':('BOSage','OBgapATR','VWAPgapATR'),
            'FIB_TRENDLINE_PROFILE':('FibPct','TLgapATR','VPgapATR')}
    global_block=q.get('reason') if q.get('regime') in ('SHOCK','WARMUP','WAIT_DATA') else None
    for raw,short in MODULE_SHORT.items():
        if raw==v6cfg.MODULE:continue
        d=details.get(raw) or {}; w=watches.get(raw); state=statuses.get(raw,'WAIT')
        if global_block: chunks.append(f'{short}=BLOCK:{global_block}'); continue
        if not d: chunks.append(f'{short}={state}'); continue
        vals=(w or d).get('values') or {}; missing=(w or d).get('missing') or []
        metrics=' '.join(f'{key}={_value(vals[key])}{"%" if key=="FibPct" else ""}' for key in fields[raw] if vals.get(key) is not None)
        side=str((w or d).get('side','?')).upper(); checks=f'{d.get("passed",0)}/{d.get("total",0)}' if not w else 'staged'
        line=f'{short}={state} {side} {checks}'
        if missing: line+=' wait:'+','.join(missing)
        if w and w.get("preview_risk") not in (None,"PASS"): line+=f' risk:{w["preview_risk"]}'
        if metrics: line+=' '+metrics
        r=d.get('risk')
        if r: line+=f' risk:{r["reason"]} SL={_value(r["sl_pct"])}% RR={_value(r["net_rr"])}'
        chunks.append(line)
    return ' | '.join(chunks)
