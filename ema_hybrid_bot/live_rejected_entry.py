"""One-time reconciliation for the logged 2026-12-28 SOL 40808 rejection.

Only signed GETs. Never replays an order. Any ambiguous result keeps the ledger
locked. A freshly evaluated future setup can enter only after a proven rejection.
"""
from __future__ import annotations
import asyncio
import logging
import re
import time
from decimal import Decimal

from bitget_live import PRODUCT, exchange_error_code, pilot_used
from bitget_real_history import _section

LOG = logging.getLogger('ema_bitget_live')
INCIDENT = 'SOL_40808_20261228T104517Z'
START_MS = 1798454640000  # 10:44 UTC, before logged POST
ATTEMPT_BAR = 1798454700  # 10:45 UTC closed-bar evaluation
SNAPSHOT_KEYS = ('positions', 'orders', 'trigger', 'trailing', 'protection')


def flat(snapshot):
    return all(k in snapshot and isinstance(snapshot[k], list) and not snapshot[k] for k in SNAPSHOT_KEYS)


def matches(state, end):
    p = state.get('pending') or {}
    a = p.get('args') or {}
    try:
        return (START_MS + 180000 <= end <= START_MS + 86400000
                and not state.get('incident_recovery')
                and not state.get('positions') and not state.get('closed')
                and not state.get('pilot_halted')
                and pilot_used(state) == {'SOLUSDT'}
                and p.get('kind') == 'open'
                and p.get('method') == 'privateMixPostV2MixOrderPlaceOrder'
                and not p.get('confirmed_fill') and 'submitted_ms' not in p
                and a.get('symbol') == 'SOLUSDT' and a.get('productType') == PRODUCT
                and a.get('tradeSide') == 'open' and a.get('marginMode') == 'crossed'
                and a.get('marginCoin') == 'USDT' and a.get('orderType') == 'market'
                and a.get('side') in ('buy','sell')
                and a.get('presetStopLossExecutePrice') == '0'
                and Decimal(str(a.get('size'))) == Decimal('5.6')
                and p.get('oid') == a.get('clientOid')
                and re.fullmatch(r'ema-[0-9a-f]{32}', p.get('oid','')) is not None
                and state.get('states',{}).get('SOL/USDT:USDT',{}).get('scan') == ATTEMPT_BAR)
    except (ValueError, TypeError, ArithmeticError):
        return False


async def absent(ex, oid):
    try:
        r = await ex.privateMixGetV2MixOrderDetail(
            dict(symbol='SOLUSDT', productType=PRODUCT,clientOid=oid))
    except Exception as exc:
        code = exchange_error_code(exc)
        LOG.info('[EMA INCIDENT AUDIT] order detail code=%s',code)
        return code in ('43001','40109')
    code = str(r.get('code','')) if isinstance(r,dict) else ''
    LOG.info('[EMA INCIDENT AUDIT] order detail code=%s',code if re.fullmatch(r'\d{5}',code) else 'unknown')
    return code in ('43001','40109')


async def reconcile_rejected(transport, snapshot, now_ms=None):
    state = transport.ledger.data
    end = int(time.time()*1000) if now_ms is None else now_ms
    if not matches(state,end):
        return False
    pending = state['pending']
    if not flat(snapshot):
        LOG.warning('[EMA INCIDENT AUDIT] BLOCK: exchange not flat')
        return False
    # Two separate negative order detail results; verify complete signed history
    # across the account rather than infer rejection from zero positions.
    for _ in range(2):
        end = int(time.time()*1000) if now_ms is None else now_ms
        if not await absent(transport.ex,pending['oid']):
            LOG.warning('[EMA INCIDENT AUDIT] BLOCK: order absence not verified')
            return False
        for name in ('history_orders','fills'):
            result=await _section(transport.ex,name,START_MS,end)
            LOG.info('[EMA INCIDENT AUDIT] %s status=%s rows=%d',name,result['status'],len(result['rows']))
            if result['status']!='ok' or result['rows']:
                LOG.warning('[EMA INCIDENT AUDIT] BLOCK: history not empty or incomplete')
                return False
        if not flat(await transport.snapshot()):
            LOG.warning('[EMA INCIDENT AUDIT] BLOCK: fresh snapshot not flat')
            return False
        await asyncio.sleep(2)
    if state.get('pending') != pending or not matches(state,end):
        return False
    # Retain the rejected intent permanently as evidence. Only release the
    # SOL attempt consumed by this logged rejected POST, not any later attempt.
    prior = dict(state)
    state['incident_recovery'] = dict(id=INCIDENT, rejected_intent=pending,
        verified_at_ms=end, detail='absent_twice',history_orders=0,fills=0)
    state['pilot_attempted_markets']=[]
    state['pilot_attempted']=False
    state['pending']=None
    try:
        transport.ledger.save()
    except Exception:
        state.clear()
        state.update(prior)
        raise
    LOG.info('[EMA INCIDENT AUDIT] RECOVERED %s | order absent twice | orders=0 fills=0 | no replay; fresh setup only',INCIDENT)
    return True
