"""Production read-only readiness audit; cannot place an order."""
from __future__ import annotations
from decimal import Decimal
import os
import asyncio
from bitget_live import positive, PRODUCT, xau_pilot_enabled, pilot_requested, pilot_slots, PILOT_MARKETS
from live_protection import stop_for, plan_side, STOP_TYPES

SYMBOLS=('BTC/USDT:USDT','SOL/USDT:USDT','CL/USDT:USDT')

def configured_symbols(env=os.environ):
    return tuple(s.strip() for s in env.get('SYMBOLS',','.join(SYMBOLS)).split(',')
                 if s.strip() in SYMBOLS or (s.strip()=='XAU/USDT:USDT' and xau_pilot_enabled(env)))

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

def owned_protected(transport,snap,env):
    # Verify an already-open bot leg without treating foreign exposure as safe.
    # Repeat-entry pilot uses current owned positions, not historical attempt/
    # halted flags. Match pilot_can_open while retaining the exact SL checks.
    if not pilot_requested(env) or pilot_slots(env)<2 or not transport.ledger:return False
    try:
        state=transport.ledger.data;owned=state['positions']
        if not owned or state.get('pending') is not None or len(owned)>pilot_slots(env):return False
        if any(snap[k] for k in ('orders','trigger','trailing')):return False
        legs={(r['symbol'],r['holdSide']):r for r in snap['positions']}
        if len(legs)!=len(snap['positions']) or len(legs)!=len(owned):return False
        for key,p in owned.items():
            if (PILOT_MARKETS.get(p['market'])!=key or not p.get('entry_order')
                    or p.get('emergency_exit') or p.get('needs_lock')):return False
            r=legs.pop((p['market'],p['side']))
            if (str(r['marginCoin']).upper()!='USDT' or r['marginMode']!='crossed' or r['posMode']!='hedge_mode'
                    or positive(r['leverage'])!=20 or positive(r['total'])!=positive(p['qty'])):return False
            stop_for(snap['protection'],p)
        expected={(p['market'],p['side']) for p in owned.values()}
        return not legs and all(r.get('planType') in STOP_TYPES and (r.get('symbol'),plan_side(r)) in expected for r in snap['protection'])
    except (ValueError,KeyError,TypeError,ArithmeticError):return False

async def audit(transport, snap, persistent, env=os.environ):
    """No POSTs, no ledger edits, no account mode changes. Independent probes."""
    available=snap['balance'].get('cross_available')
    result=dict(persistent=bool(persistent),funded=snap['balance']['funded'],
                margin_ready=available is not None and available>=Decimal('21'),
                flat=not any(snap[k] for k in ('positions','orders','trigger','trailing','protection')),
                permission=None, symbols={}, owned_protected=owned_protected(transport,snap,env))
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
    result['readiness_ok']=(result['persistent'] and result['funded'] and (result['flat'] or result['owned_protected'])
        and result['margin_ready'] and bool(result['symbols']) and bool(result['permission'])
        and result['permission']['order_write'] and result['permission']['position_write']
        and not result['permission']['withdrawal_write']
        and all(x['ready'] for s,x in result['symbols'].items() if s!='XAU/USDT:USDT' or len(result['symbols'])==1))
    return result

def log_report(logger,result):
    p=result['permission'] or {}
    logger.info('[EMA LIVE READINESS] account_funded=%s margin_ready=%s flat=%s owned_protected=%s persistent=%s order_write=%s position_write=%s withdrawal_write=%s metadata=%s',
        result['funded'],result['margin_ready'],result['flat'],result.get('owned_protected',False),result['persistent'],p.get('order_write','UNKNOWN'),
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
            contract=await t.ex.publicMixGetV2MixMarketContracts(dict(productType=PRODUCT,symbol='XAUUSDT'))
            if contract.get('code')!='00000':raise ValueError('contract lookup')
            rows=[r for r in contract.get('data',[]) if r.get('symbol')=='XAUUSDT']
            if len(rows)!=1:raise ValueError('ambiguous contract')
            lo,hi=positive(rows[0]['minLever']),positive(rows[0]['maxLever'])
            try:
                c=rows[0]
                places=int(c['pricePlace'])
                if not 0<=places<=18:raise ValueError('invalid places')
                logger.info('[EMA XAU CONTRACT GET] min_base=%s step=%s min_notional=%s sl_tick=%s max_market_base=%s',
                    positive(c['minTradeNum']),positive(c['sizeMultiplier']),positive(c['minTradeUSDT']),
                    positive(c['priceEndStep'])*Decimal(10)**(-places),positive(c['maxMarketOrderQty']))
            except (ValueError,KeyError,TypeError,ArithmeticError):
                logger.warning('[EMA XAU CONTRACT GET] lot/tick metadata incomplete; entry preflight will block')
            result.update(min_leverage=str(lo),max_leverage=str(hi),api_allowed=rows[0].get('symbolStatus')=='normal')
            try:t.check_account(row);result['ready']=result['contract_active'] and result['api_allowed'] and lo<=20<=hi
            except (ValueError,TypeError):pass
    except Exception as exc:result['error']=type(exc).__name__
    logger.info('[EMA XAU READ ONLY] account=%s/%s x%s | active_contract=%s | x20_ready=%s | max_leverage=%s | API_allowed=%s | %s',
                result.get('margin','UNKNOWN'),result.get('position','UNKNOWN'),result.get('leverage','UNKNOWN'),
                result.get('contract_active','UNKNOWN'),result['ready'],result.get('max_leverage','UNKNOWN'),result.get('api_allowed','UNKNOWN'),result.get('error','GET_OK'))
    return result

