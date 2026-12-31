"""Entry ownership only. Rebuild from the persisted LIVE ledger after every reconciliation."""
from dataclasses import replace
from math import isfinite, ceil
from .trade_journal import groups
from .adaptive_council import LIVE_VERSIONS

PAUSE = 4 * 3600

def status(events, now):
    streak = dict.fromkeys(LIVE_VERSIONS, 0)
    until = dict.fromkeys(LIVE_VERSIONS, 0.)
    seen = set()
    for row in reversed(groups(events)):
        engine = row['engine']
        if engine not in streak or 'CLOSE' not in row:
            continue
        receipt = row['v']
        key = receipt.get('exchange_position_id') or row['pid']
        net = receipt.get('net_pnl')
        if key in seen or net is None:
            continue
        pnl, t = float(net), float(row['time'])
        if not isfinite(pnl) or not isfinite(t) or t <= 0:
            raise ValueError('Invalid verified close')
        seen.add(key)
        streak[engine] = streak[engine]+1 if pnl < 0 else 0
        if streak[engine] == 2:
            until[engine] = t + PAUSE
            streak[engine] = 0
    return {k:(streak[k], max(0,ceil(until[k]-now))) for k in streak}

def apply(ops, plans, state):
    result = []
    for op in ops:
        if state[op.version][1]:
            plans.pop(op.version, None)
            op = replace(op, candidate=False)
        result.append(op)
    return result

def describe(state):
    return ' · '.join(f'E{i} '+(f'⏳ {ceil(sec/60)}m vote only' if sec else f'{loss}/2')
                      for i,(loss,sec) in enumerate(state.values(),1))
