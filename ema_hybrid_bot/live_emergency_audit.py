"""Read-only investigation of the most recent owned emergency closure.
No position, order, ledger or safety-lock mutations. Historical plan status is
not evidence of what was pending during the original stop verification.
"""
from __future__ import annotations
from decimal import Decimal
import asyncio
import logging
import re
LOG=logging.getLogger('ema_emergency_audit')

def dec(value):
    try:
        v=Decimal(str(value))
        return v if v.is_finite() else None
    except (ValueError,TypeError,ArithmeticError):return None

def fmt(value):
    v=dec(value)
    return format(v,'f') if v is not None else 'N/A'

def enum(v,allowed):
    return v if v in allowed else 'UNKNOWN'

def latest_closed(state):
    rows=[p for p in state.get('closed',[]) if p.get('market') in ('XAUUSDT','SOLUSDT','BTCUSDT','CLUSDT') and p.get('emergency_exit') and p.get('entry_order') and dec(p.get('closed_at')) is not None]
    return max(rows,key=lambda p:dec(p['closed_at'])) if rows else None

def classify(p,cap=Decimal('5')):
    risk=dec(p.get('fill_risk_usdt'));entry=dec(p.get('entry'));sl=dec(p.get('sl'));q=dec(p.get('initial_qty'))
    side=p.get('side')
    if risk is not None and risk>cap:return 'POST_FILL_RISK_EXCEEDED'
    if None not in (entry,sl) and side in ('long','short') and ((entry<=sl) if side=='long' else (entry>=sl)):
        return 'FILL_STOP_GEOMETRY_INVALID'
    if risk is None:return 'POST_FILL_RISK_UNKNOWN'
    if None not in (q,entry) and q*entry>Decimal('404'):return 'POST_FILL_NOTIONAL_EXCEEDED'
    if p.get('emergency_reason')=='SL_OR_FILL_INVALID':return 'SL_OR_EXECUTION_QUALITY_NOT_DISTINGUISHED'
    return 'NOT_DETERMINED'

def body(response):
    if not isinstance(response,dict) or response.get('code')!='00000':raise ValueError('GET rejected')
    d=response.get('data')
    if not isinstance(d,dict):raise ValueError('invalid GET payload')
    return d

def matching_plans(rows,p):
    """Time/side/trigger match, not attribution to the original order id."""
    if not isinstance(rows,list) or len(rows)>=100:return []
    start=dec(p.get('opened_at'));end=dec(p.get('closed_at'));sl=dec(p.get('sl'));qty=dec(p.get('initial_qty'))
    if None in (start,end,sl,qty):return []
    result=[]
    for row in rows:
        if not isinstance(row,dict) or row.get('symbol','').upper()!=p['market'] or row.get('planType') not in ('loss_plan','pos_loss'):continue
        ps=row.get('posSide');hs=row.get('holdSide')
        if ps and hs and ps!=hs:continue
        if (ps or hs)!=p.get('side') or dec(row.get('triggerPrice'))!=sl:continue
        t=dec(row.get('cTime'))
        if t is None or not start*1000-5000<=t<=end*1000+5000:continue
        if row.get('planType')=='loss_plan' and dec(row.get('size'))!=qty:continue
        result.append(row)
    return result

async def audit_closed_emergency(state,exchange):
    if not state.get('pilot_halted') or state.get('positions') or state.get('pending') is not None:return
    p=latest_closed(state)
    if p is None:return
    ex=(p.get('exit_orders') or [{}])[-1]
    if ex.get('id'):
        try:
            async with asyncio.timeout(6):
                close=body(await exchange.privateMixGetV2MixOrderDetail(dict(symbol=p['market'],productType='USDT-FUTURES',orderId=str(ex['id']))))
            if str(close.get('orderId'))==str(ex['id']) and close.get('symbol','').upper()==p['market']:
                LOG.info('[SL AUDIT] %s exit avg=%s qty=%s fee=%s',p['market'],fmt(close.get('priceAvg')),fmt(close.get('baseVolume')),fmt(close.get('fee')))
        except Exception as exc:LOG.warning('[SL AUDIT] exit GET unavailable %s',type(exc).__name__)
    matched=(state.get('reporting_v1') or {}).get('matches',{}).get(str(p['entry_order']),{})
    LOG.info('[EMA EMERGENCY AUDIT] historical owned %s %s | entry=%s qty=%s SL=%s exit=%s risk_planned=%s risk_fill=%s net=%s | reason=%s | classification=%s | GET-only lock retained',
             p['market'],enum(p.get('side'),('long','short')),fmt(p.get('entry')),fmt(p.get('initial_qty')),fmt(p.get('sl')),fmt(ex.get('price')),fmt(p.get('planned_risk_usdt')),fmt(p.get('fill_risk_usdt')),fmt(matched.get('net')),
             enum(p.get('emergency_reason'),('RISK_CAP_AFTER_FILL','SL_OR_FILL_INVALID','SL_NOT_VERIFIED','INVALID_FILL_GEOMETRY')),classify(p))
    try:
        async with asyncio.timeout(6):
            order=body(await exchange.privateMixGetV2MixOrderDetail(dict(symbol=p['market'],productType='USDT-FUTURES',orderId=str(p['entry_order']))))
        if str(order.get('orderId'))==str(p['entry_order']) and str(order.get('symbol','')).upper()==p['market']:
            LOG.info('[EMA EMERGENCY AUDIT] historical entry detail | exchange preset SL=%s | order price avg=%s | filled qty=%s fee=%s | preset SL not proof of pending protection',
                     fmt(order.get('presetStopLossPrice')),fmt(order.get('priceAvg')),fmt(order.get('baseVolume')),fmt(order.get('fee')))
        else:LOG.warning('[EMA EMERGENCY AUDIT] entry order identity not verified')
    except Exception as exc:LOG.warning('[EMA EMERGENCY AUDIT] entry detail unavailable %s',type(exc).__name__)
    try:
        async with asyncio.timeout(6):
            start=int(dec(p['opened_at'])*1000)-5000;end=int(dec(p['closed_at'])*1000)+5000
            d=body(await exchange.privateMixGetV2MixOrderOrdersPlanHistory(dict(productType='USDT-FUTURES',planType='profit_loss',symbol=p['market'],startTime=str(start),endTime=str(end),limit='100')))
        rows=d.get('entrustedList');matches=matching_plans(rows,p)
        LOG.info('[EMA EMERGENCY AUDIT] historical stop plan GET | rows=%s exact-window matches=%d | historic only, not original pending snapshot',
                 len(rows) if isinstance(rows,list) else 'N/A',len(matches))
        for row in (rows or [])[:5]:
            if row.get('symbol','').upper()!=p['market']:continue
            LOG.info('[SL AUDIT] historical %s fields=%s',p['market'],
                     {k:str(row.get(k))[:24] for k in ('symbol','planType','planStatus','triggerType','triggerPrice','executePrice','orderType','marginCoin','posSide','holdSide','tradeSide','size','stopLossTriggerPrice')})
        if len(matches)==1:
            x=matches[0]
            LOG.info('[EMA EMERGENCY AUDIT] matching historical plan | type=%s status=%s trigger=%s size=%s execute=%s orderType=%s',
                     enum(x.get('planType'),('pos_loss','loss_plan')),enum(x.get('planStatus'),('cancelled','executed','fail_execute','not_trigger')),
                     fmt(x.get('triggerPrice')),fmt(x.get('size')),fmt(x.get('executePrice')),enum(x.get('orderType'),('market','limit')))
    except Exception as exc:LOG.warning('[EMA EMERGENCY AUDIT] plan history unavailable %s',type(exc).__name__)
