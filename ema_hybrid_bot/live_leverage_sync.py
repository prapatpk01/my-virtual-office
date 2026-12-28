"""Explicit one-time, non-order account settings sync for SOL/CL.
Never runs with trading armed; verifies flat account and market cap.
"""
from __future__ import annotations
import os
from bitget_live import PRODUCT, positive, live_requested, payload, demo_requested

TARGET='20'
FLAG='EMA_SYNC_LEVERAGE_X20'
TOKEN='SOL_CL_ONCE_20261228'
XAU_TOKEN='XAU_ONCE_20261228'
SYMBOLS=('SOLUSDT','CLUSDT')
EXPOSURE=('positions','orders','trigger','trailing','protection')

def requested(env=os.environ):
    return (env.get(FLAG) in (TOKEN,XAU_TOKEN) and live_requested(env)
            and env.get('EXCHANGE_ID','').lower().strip()=='bitget'
            and env.get('BITGET_DEMO','false').lower().strip()=='false'
            and env.get('BITGET_LIVE_ARMED','').lower().strip()!='true'
            and not demo_requested(env))

def ensure_flat(snap):
    if any(snap[k] for k in EXPOSURE):
        raise RuntimeError('account not flat')

def verify_mode(row):
    if row.get('marginMode')!='crossed' or row.get('posMode')!='hedge_mode':
        raise ValueError('wrong account modes')
    return positive(row['crossedMarginLeverage'])

async def run_sync(t, logger):
    if not requested(t.env):
        return
    if t.ledger.data.get('pending') is not None or t.ledger.data['positions']:
        logger.warning('[EMA LEVERAGE SYNC] BLOCK local positions or pending intent');return
    try:
        ensure_flat(await t.snapshot())
        perms=await t.permissions()
        if not perms['position_write'] or perms['withdrawal_write']:
            raise RuntimeError('unsafe permissions')
    except Exception as exc:
        logger.warning('[EMA LEVERAGE SYNC] BLOCK %s',type(exc).__name__);return
    state=t.ledger.data.setdefault('leverage_sync_v1',{})
    for symbol in (('XAUUSDT',) if t.env.get(FLAG)==XAU_TOKEN else SYMBOLS):
        try:
            row=await t.account(symbol)
            before=verify_mode(row)
            if before==20:
                logger.info('[EMA LEVERAGE SYNC] %s VERIFIED x20 (already set or reconciled)',symbol)
                continue
            if state.get(symbol):
                logger.warning('[EMA LEVERAGE SYNC] %s previous attempt recorded; current x%s; no retry',symbol,before)
                continue
            response=await t.ex.publicMixGetV2MixMarketContracts(dict(productType=PRODUCT,symbol=symbol))
            if response.get('code')!='00000' or not isinstance(response.get('data'),list):
                raise ValueError('unknown contract configuration')
            matches=[r for r in response['data'] if r.get('symbol')==symbol]
            if len(matches)!=1:raise ValueError('contract lookup ambiguous')
            config=matches[0];lo,hi=positive(config['minLever']),positive(config['maxLever'])
            if not lo<=20<=hi:
                logger.warning('[EMA LEVERAGE SYNC] %s BLOCK x20 unsupported (min=%s max=%s)',symbol,lo,hi)
                continue
            ensure_flat(await t.snapshot())
            before=verify_mode(await t.account(symbol))
            if before==20:continue
            if not requested(t.env):raise RuntimeError('maintenance guard changed')
            # Persist before mutation: no retry on timeout or restart.
            state[symbol]=dict(before=str(before),target=TARGET,status='attempted')
            t.ledger.save()
            try:
                payload(await t.ex.privateMixPostV2MixAccountSetLeverage(dict(
                    symbol=symbol,productType=PRODUCT,marginCoin='USDT',leverage=TARGET)))
            except Exception as exc:
                logger.warning('[EMA LEVERAGE SYNC] %s mutation result uncertain (%s); read back only',symbol,type(exc).__name__)
            after=verify_mode(await t.account(symbol))
            state[symbol]['status']='verified' if after==20 else 'unverified'
            state[symbol]['after']=str(after);t.ledger.save()
            if after==20:
                logger.info('[EMA LEVERAGE SYNC] %s VERIFIED x%s -> x20',symbol,before)
            else:
                logger.warning('[EMA LEVERAGE SYNC] %s target x20 not verified; current x%s; no retry',symbol,after)
        except Exception as exc:
            logger.warning('[EMA LEVERAGE SYNC] %s BLOCK %s',symbol,type(exc).__name__)
