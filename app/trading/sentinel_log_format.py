"""Presentation-only Railway log format for Sentinel Structure.

Stable strategy keys, ledger schemas, risk decisions and cadence are unchanged.
Every event is one physical log record for Railway mobile.
"""
from math import isfinite, floor, log10
from . import sentinel_v51_config as v51cfg

MODULE_SHORT = {
    "BB_TRENDLINE": "BB/TL",
    "OB_STRUCTURE_VWAP": "OB/VWAP",
    "FIB_TRENDLINE_PROFILE": "FIB/VP",
    v51cfg.MODULE: "DONCHIAN",
    v51cfg.FIB_MODULE: "EMA/FIB",
    v51cfg.HUNTER_MODULE: "SMC HUNTER",
    v51cfg.HYBRID_MODULE: "HYBRID REGIME V1.1",
}


def label(version):
    return f"SENTINEL V{str(version).removeprefix('STRUCTURE').removeprefix('MOMENTUM')}"


def symbol_short(symbol):
    return str(symbol).split("/")[0]


def format_price(x):
    """Display a price without scientific notation or needless rounding."""
    try:
        val = float(x)
        if not isfinite(val):
            return "N/A"
        if val == 0:
            return "0"
        magnitude = abs(val)
        places = 2 if magnitude >= 1000 else 4 if magnitude >= 1 else max(4, 3 - floor(log10(magnitude)))
        return f"{val:,.{places}f}".rstrip("0").rstrip(".")
    except (ValueError, TypeError, OverflowError):
        return "N/A"


def _value(x, spec=".2f"):
    if spec.endswith("g"):
        return format_price(x)
    try:
        val = float(x)
        return format(val, spec) if isfinite(val) else "N/A"
    except (ValueError, TypeError):
        return "N/A"


def _counts(counts):
    return ", ".join(f"{key}={value}" for key,value in sorted(counts.items())) or "none"


def scan(version, symbol, price, closed_at, kind, signal_type, reason, q, module):
    if str(version) in v51cfg.DUAL_TRI_VERSIONS:
        d=q.get("donchian") or {};f=q.get("fib") or {}
        parts=[f"[{label(version)} | {kind}] {symbol_short(symbol)} {closed_at}",f"{signal_type}: {reason}",f"Px={_value(price,'.6g')}",
            f"DONCHIAN={d.get('reason','WAIT_DATA')} 4H={d.get('context','N/A')} ToHigh={_value(d.get('long_gap_atr'))}ATR ToLow={_value(d.get('short_gap_atr'))}ATR ADX={_value(d.get('adx'))} RVOL={_value(d.get('rvol'))}",
            f"EMA/FIB={f.get('reason','WAIT_DATA')} 1H={f.get('regime','N/A')} EMA10/50/200={_value(f.get('ema10'),'.6g')}/{_value(f.get('ema50'),'.6g')}/{_value(f.get('ema200'),'.6g')} FIB={_value(f.get('fib_low'),'.6g')}-{_value(f.get('fib_high'),'.6g')} Retest={f.get('retest','N/A')} Reclaim={f.get('reclaim','N/A')} CostR={_value(f.get('cost_r',q.get('cost_r')))}/0.20 History={f.get('bars15','N/A')}/{f.get('bars1h','N/A')}",
            f"VETO={q.get('veto','WAIT')} Selected={q.get('selected_module') or 'NONE'} | RR={_value(q.get('net_rr'))} | TP1=1.5R runner=Chandelier22/3"]
        if str(version)==v51cfg.TRI_VERSION:
            h=q.get("hunter") or {}
            parts.insert(-1,f"SMC HUNTER={h.get('reason','WAIT_DATA')} H1/M15={h.get('h1','N/A')}/{h.get('m15','N/A')} Zone={h.get('zone','N/A')} Fib={_value(h.get('fib_low'),'.6g')}-{_value(h.get('fib_high'),'.6g')} CostR={_value(h.get('cost_r'))}/0.25 History={h.get('bars5','N/A')}/{h.get('bars4h','N/A')}")
            r=q.get("hybrid") or {}
            parts.insert(-1,f"HYBRID V1.1={r.get('reason','WAIT_DATA')} Mode={r.get('regime','N/A')} H1 ADX={_value(r.get('adx'))} CostR={_value(r.get('cost_r'))}/{_value(r.get('cost_cap'))} Zone={_value(r.get('zone_low'),'.6g')}-{_value(r.get('zone_high'),'.6g')}")
            parts[-1]=f"VETO={q.get('veto','WAIT')} Selected={q.get('selected_module') or 'NONE'} | RR={_value(q.get('net_rr'))} | Hunter TP=1.35R; Hybrid TP=1.50R; Native TP1=1.5R runner=Chandelier22/3"
        if reason=="POST_EXIT_COOLDOWN":parts.append(f"CooldownRemaining={q.get('cooldown_remaining_min','N/A')}m")
        return " | ".join(parts)
    if str(version)==v51cfg.VERSION:
        from .strategies.sentinel_momentum_runner_v51 import ADX_MIN, RVOL_MIN
        def metric_gate(key, passed, threshold):
            value=q.get(key)
            state="N/A" if _value(value)=="N/A" or passed not in q else "PASS" if q[passed] else "WAIT"
            return f"{_value(value)}/{threshold:g}({state})"
        trigger=q.get("trigger_state", "NOT_EVALUATED")
        if q.get("side"):
            trigger+=f":{str(q['side']).upper()}"
        parts=[f"[{label(version)} | {kind}] {symbol_short(symbol)} {closed_at}",
               f"{signal_type}: {reason}",
               f"Module=DONCHIAN {trigger}", f"Px={_value(price,'.6g')}",
               f"4H={q.get('regime','N/A')} EMA20={_value(q.get('context_ema20'),'.6g')}"
               f" Close={_value(q.get('context_close'),'.6g')} SlopeATR={_value(q.get('context_slope'))}(±0.15)",
               f"Donchian24H={_value(q.get('channel_low'),'.6g')}-{_value(q.get('channel_high'),'.6g')}"
               f" H1Close={_value(q.get('h1_close'),'.6g')} ATR={_value(q.get('atr'),'.6g')}",
               f"ToHighATR={_value(q.get('long_gap_atr'))} ToLowATR={_value(q.get('short_gap_atr'))}",
               f"ShockTR/ATR H1={_value(q.get('shock_h1'))} H4={_value(q.get('shock_h4'))}(max3.5)",
               f"Quality={q.get('quality_state','OBSERVE')} ADX1H={metric_gate('adx','adx_pass',ADX_MIN)}"
               f" OR RVOL1H={metric_gate('rvol','rvol_pass',RVOL_MIN)}"]
        if q.get("extension_atr") is not None:
            parts.append(f"ChaseATR={_value(q['extension_atr'])}/0.75")
        if q.get("quote_gap_atr") is not None:
            parts.append(f"EntryGapATR={_value(q['quote_gap_atr'])}/0.50 LevelATR={_value(q.get('quote_level_atr'))}(min -0.10)")
        if q.get("sl_pct") is not None:
            parts.append(f"SL={_value(q['sl_pct'])}%/2.50%")
        parts.append(f"NetRR={_value(q.get('net_rr',q.get('net_rr_reference')))} (min {v51cfg.MIN_NET_RR})")
        if reason=="POST_EXIT_COOLDOWN":
            parts.append(f"CooldownRemaining={q.get('cooldown_remaining_min','N/A')}m (rule {v51cfg.POST_CLOSE_COOLDOWN_MINUTES}m)")
        parts.append(f"TP1={v51cfg.TP1_R}R RUNNER=Chandelier22/3")
        return " | ".join(parts)
    statuses=q.get("modules") or {}
    parts=[f"[{label(version)} | {kind}] {symbol_short(symbol)} {closed_at}",
           f"{signal_type}: {reason}", f"Px={_value(price,'.6g')}",
           f"Context={q.get('regime','N/A')}",
           module_summary(q) if str(version)=="STRUCTURE3.2" else " ".join(f"{short}={statuses.get(raw,'-')}" for raw,short in MODULE_SHORT.items() if raw not in v51cfg.RUNNER_MODULES),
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
    modules=" ".join(f"{short}={setups.get(raw,0)}" for raw,short in MODULE_SHORT.items() if raw not in v51cfg.RUNNER_MODULES)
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
    p=snapshot["momentum_v53_view" if version==v51cfg.TRI_VERSION else "momentum_v52_view" if version==v51cfg.ACTIVE_VERSION else "momentum_v51_view" if version==v51cfg.VERSION else "structure_v3_view"]
    series="V5.3" if version==v51cfg.TRI_VERSION else "V5.2" if version==v51cfg.ACTIVE_VERSION else "V5.1" if version==v51cfg.VERSION else "V3 series"
    report = (f"[{label(version)} | STATS] PAPER {series} | "
              f"Closed={p['trades']} | W/L/BE={p['wins']}/{p['losses']}/{p['breakeven']} | "
              f"Net={p['net_pnl']:+.2f} USDT | Open(account)={snapshot['open_positions']}")
    if version in v51cfg.MOMENTUM_VERSIONS and snapshot.get("prior_strategy_view") is not None:
        prior=snapshot["prior_strategy_view"]
        report+=(f" | Legacy/prior (incl. unattributed) Closed={prior['trades']} Net={prior['net_pnl']:+.2f} USDT"
                 f" | AllRoundTrips={snapshot['trades']} Net={snapshot['net_pnl']:+.2f} USDT")
    if snapshot.get("starting_balance") is not None and snapshot.get("balance") is not None:
        report+=f" | Start=${snapshot['starting_balance']:.2f} Cash=${snapshot['balance']:.2f}"
    return report


def module_details(version, symbol, closed_at, q):
    """One compact, searchable line per module; counts aren't probabilities."""
    details=q.get("details") or {}
    statuses=q.get("modules") or {}
    global_block=q.get("reason") if q.get("regime") in ("SHOCK","WARMUP","WAIT_DATA") else None
    result=[]
    for raw,short in MODULE_SHORT.items():
        if raw in v51cfg.RUNNER_MODULES:continue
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
        if raw in v51cfg.RUNNER_MODULES:continue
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
