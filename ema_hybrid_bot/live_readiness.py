"""Production read-only readiness audit; cannot place an order."""
from __future__ import annotations
from decimal import Decimal
import os
import asyncio
from bitget_live import positive

SYMBOLS=('BTC/USDT:USDT','SOL/USDT:USDT','CL/USDT:USDT')

def configured_symbols(env=os.environ):
    return tuple(s.strip() for s in env.get('SYMBOLS',','.join(SYMBOLS)).split(',')
                 if s.strip() in SYMBOLS)

def mode_summary(row):
    mode=row.get('marginMode')
    pos=row.get('posMode')
    try:
        lev=positive(row['crossedMarginLeverage'])
        leverage=str(lev) if lev<=200 else 'UNKNOWN'
    except (ValueError,KeyError,TypeError):
        leverage='UNKNOWN'
    return dict(margin=mode if mode in ('crossed','isolated') else 'UNKNOWN',
                position=pos if pos in ('hedge_mode','one_way_mode') else 'UNKNOWN',
                leverage=leverage)

async def audit(transport, snap, persistent, env=os.environ):
    """No POSTs, no ledger edits, no account mode changes. Independent probes."""
    available=snap['balance'].get('cross_available')
    result=dict(persistent=bool(persistent),funded=snap['balance']['funded'],
                margin_ready=available is not None and available>=Decimal('21'),
                flat=not any(snap[k] for k in ('positions','orders','trigger','trailing','protection')),
                permission=None, symbols={})
    try:
        result['permission']=await transport.permissions()
    except Exception as exc:
        result['permission_error']=type(exc).__name__
    for symbol in configured_symbols(env):
        market_id=symbol.split('/')[0]+'USDT'
        try:
            row=await transport.account(market_id)
            summary=mode_summary(row)
            summary['ready']=False
            try:
                transport.check_account(row)
                summary['ready']=True
            except (ValueError,TypeError):
                pass
            result['symbols'][symbol]=summary
        except Exception as exc:
            result['symbols'][symbol]=dict(ready=False,error=type(exc).__name__)
    result['readiness_ok']=(result['persistent'] and result['funded'] and result['flat']
        and result['margin_ready'] and bool(result['symbols']) and bool(result['permission'])
        and result['permission']['order_write'] and result['permission']['position_write']
        and not result['permission']['withdrawal_write']
        and all(x['ready'] for x in result['symbols'].values()))
    return result

def log_report(logger,result):
    p=result['permission'] or {}
    logger.info('[EMA LIVE READINESS] account_funded=%s margin_ready=%s flat=%s persistent=%s order_write=%s position_write=%s withdrawal_write=%s metadata=%s',
        result['funded'],result['margin_ready'],result['flat'],result['persistent'],p.get('order_write','UNKNOWN'),
        p.get('position_write','UNKNOWN'),p.get('withdrawal_write','UNKNOWN'),
        result.get('permission_error','OK'))
    for s, x in result['symbols'].items():
        logger.info('[EMA LIVE READINESS] %s | margin=%s position=%s leverage=%s configured=%s | %s',
            s,x.get('margin','UNKNOWN'),x.get('position','UNKNOWN'),x.get('leverage','UNKNOWN'),
            x['ready'],x.get('error','GET_OK'))
    logger.info('[EMA LIVE READINESS] read_only_preflight=%s | execution_validation=NOT_PROVEN_BY_GET',
                'PASS' if result['readiness_ok'] else 'BLOCK')


async def audit_xau(t,logger):
    # Independent read-only contract probe, not part of executable pilot gating.
    result=dict(ready=False)
    try:
        async with asyncio.timeout(15):
            row=await t.account('XAUUSDT')
            result.update(mode_summary(row))
            markets=await t.ex.load_markets()
            market=markets.get('XAU/USDT:USDT') or {}
            result['contract_active']=bool(market.get('active') is True and market.get('swap')
                                  and market.get('linear') and market.get('settle')=='USDT')
            try:t.check_account(row);result['ready']=result['contract_active']
            except (ValueError,TypeError):pass
    except Exception as exc:result['error']=type(exc).__name__
    logger.info('[EMA XAU READ ONLY] account=%s/%s x%s | active_contract=%s | x20_ready=%s | execution=PAPER_ONLY | %s',
                result.get('margin','UNKNOWN'),result.get('position','UNKNOWN'),result.get('leverage','UNKNOWN'),
                result.get('contract_active','UNKNOWN'),result['ready'],result.get('error','GET_OK'))
    return result
