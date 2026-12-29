"""XAU V1.1 strategy-specific LIVE pilot adapter.
Signal and session logic unchanged; use confirmed fills, native stop, single TP,
shared $3 target / $5 hard estimated risk cap, and $20 maximum margin.
"""
from __future__ import annotations
import asyncio
import logging
import time
from decimal import Decimal
import pandas as pd
import primary_runtime as pr
import live_risk as lr
from live_entry_fills import entry_display, small_drift
import xau_paper_engine as xp
from bitget_live import new_client_oid, pilot_can_open, positive, PRODUCT, xau_pilot_enabled

LOG=logging.getLogger('ema_xau_live')
SYMBOL='XAU/USDT:USDT'
ENGINE='XAU_V11_LIVE_PILOT'
FEE=.0006

def calendar(r):
    if not hasattr(r,'xau_calendar'):r.xau_calendar=xp.Calendar()
    return r.xau_calendar

def contract_entry_reason(row,qty,entry,sl):
    # Bitget contract metadata: base quantity, quote notional and price tick.
    try:
        minimum=positive(row['minTradeNum']);step=positive(row['sizeMultiplier'])
        min_notional=positive(row['minTradeUSDT']);maximum=positive(row['maxMarketOrderQty'])
        places=int(row['pricePlace'])
        if not 0<=places<=18:return 'CONTRACT_METADATA_INVALID'
        tick=positive(row['priceEndStep'])*Decimal(10)**(-places)
        qty,entry,sl=map(positive,(qty,entry,sl))
        if qty<minimum:return 'BELOW_MIN_LOT'
        if qty>maximum:return 'ABOVE_MAX_MARKET_QTY'
        if qty%step:return 'QTY_STEP_MISMATCH'
        if qty*entry<min_notional:return 'BELOW_MIN_NOTIONAL'
        if sl%tick:return 'SL_TICK_MISMATCH'
        return 'PASS'
    except (ValueError,KeyError,TypeError,ArithmeticError):
        return 'CONTRACT_METADATA_INVALID'

async def market_allowed(r,qty=None,entry=None,sl=None):
    response=await r.t.ex.publicMixGetV2MixMarketContracts(dict(productType=PRODUCT,symbol='XAUUSDT'))
    if response.get('code')!='00000':return False
    rows=[x for x in response.get('data',[]) if x.get('symbol')=='XAUUSDT']
    if not (len(rows)==1 and rows[0].get('symbolStatus')=='normal'
            and positive(rows[0]['minLever'])<=20<=positive(rows[0]['maxLever'])):return False
    if qty is not None:
        reason=contract_entry_reason(rows[0],qty,entry,sl)
        LOG.info('[LIVE XAU CONTRACT] %s | before order',reason)
        return reason=='PASS'
    return True

async def scan(r,s,snap):
    if s!=SYMBOL or not getattr(r,'pilot',False) or not xau_pilot_enabled(r.t.env):return
    if not pilot_can_open(r.data,r.t.env,s):return
    now=pd.Timestamp.now(tz='UTC');m15=xp.m15_profile();asof=now.floor('15min' if m15 else '1h')
    def wait(reason):LOG.info('[LIVE XAU SCAN] %s | %s',xp.profile_name(m15),reason)
    if not xp.entry_session(asof) or (now-asof).total_seconds()>300:return
    st=r.data['states'].setdefault(s,{})
    if st.get('scan',0)>=int(asof.timestamp()):return
    r.scan_stage='XAU_CALENDAR'
    cal=calendar(r);cal.refresh(now)
    if not cal.known(now):return wait('NEWS_CALENDAR_UNAVAILABLE')
    if cal.blackout(now):return wait('USD_NEWS_BLACKOUT')
    r.scan_stage='XAU_CANDLES'
    if m15:
        a,b=await asyncio.gather(r._frame(s,'15m',15,1000),r._frame(s,'1h',60,1000))
        reason,p,details=xp.evaluate_m15(a,b,asof,cal.events)
    else:
        a=await r._frame(s,'1h',60,1000)
        reason,p,details=xp.evaluate(a,asof,cal.events)
    try:
        row={} if details is None or not len(details) else details.iloc[-1].to_dict()
        f=pr._number
        LOG.info('[EMA LIVE | XAU SCAN] %s | %s | %s | Price=%s EMA9/21=%s/%s VWAP=%s ATR=%s ADX=%s CHOP=%s | closed bars',
                 xp.profile_name(m15),asof,reason,f(row.get('close'),4),f(row.get('e9'),4),f(row.get('e21'),4),f(row.get('vwap'),4),f(row.get('atr'),4),f(row.get('adx')),f(row.get('chop')))
    except Exception as exc:LOG.warning('[EMA LIVE | XAU SCAN DETAILS] unavailable %s',type(exc).__name__)
    st['scan']=int(asof.timestamp());r.t.ledger.save()
    if p is None:return wait(reason)
    r.scan_stage='XAU_QUOTE'
    q=pr.quote(await r.t.ex.fetch_ticker(s))
    if not q:return wait('INVALID_QUOTE')
    side='long' if p['side']==1 else 'short'
    entry=q[2] if side=='long' else q[1]
    r.scan_stage='XAU_PRICE_PRECISION'
    try:p=dict(p,sl=float(r.price(s,p['sl'])))
    except ValueError:return wait('SL_PRICE_PRECISION_BLOCK')
    reason,plan=xp.executable(p,entry,q[1],q[2],FEE)
    if plan is None:return wait(reason)
    r.scan_stage='XAU_ACCOUNT_PREFLIGHT'
    fresh=await r.t.snapshot();r.reconcile(fresh)
    if not pilot_can_open(r.data,r.t.env,s):return
    available=fresh['balance'].get('cross_available')
    if available is None:return wait('MARGIN_UNAVAILABLE')
    desired,cap=lr.desired_qty(entry,p['sl'],side,q[1],q[2]),lr.HARD_CAP
    r.scan_stage='XAU_QTY_PRECISION'
    try:qty=r.amount(s,desired)
    except ValueError as exc:
        # EntryConstraint is a fixed code from the pure precision conversion.
        reason=str(exc) if type(exc).__name__=='EntryConstraint' else 'RISK_OR_MIN_LOT_BLOCK'
        LOG.info('[LIVE XAU SIZE BLOCK] %s | desired_base=%s | risk_cap=%s | before order',reason,desired,cap)
        return wait(reason)
    if lr.estimate(qty,entry,p['sl'],side,q[1],q[2])>lr.TARGET:return wait('RISK_TARGET')
    if available<qty*positive(entry)*(Decimal('0.05')+Decimal(str(FEE))):return wait('MARGIN_BLOCK')
    perms=await r.t.permissions()
    if not perms['order_write'] or not perms['position_write'] or perms['withdrawal_write']:return wait('API_PERMISSION_BLOCK')
    r.scan_stage='XAU_CONTRACT_PREFLIGHT'
    if not await market_allowed(r,qty,entry,p['sl']):return wait('CONTRACT_BLOCK')
    market=r.market(s)['id'];r.t.check_account(await r.t.account(market))
    q2=pr.quote(await r.t.ex.fetch_ticker(s))
    if not q2:return wait('INVALID_REQUOTE')
    live_entry=q2[2] if side=='long' else q2[1]
    _,fresh_plan=xp.executable(p,live_entry,q2[1],q2[2],FEE)
    if fresh_plan is None or not lr.entry_ok(qty,live_entry,p['sl'],side,q2[1],q2[2],available):
        return wait('RISK_OR_GEOMETRY_AFTER_REQUOTE')
    planned_risk=lr.estimate(qty,live_entry,p['sl'],side,q2[1],q2[2])
    LOG.info('[LIVE XAU RISK] planned=%s target=%s cap=%s qty=%s',planned_risk,lr.TARGET,cap,qty)
    r.scan_stage='XAU_ENTRY_ORDER'
    filled,fill,oid=await r.t.order(market,side,'open',qty,new_client_oid(),str(p['sl']))
    r.scan_stage='XAU_FILL_PROTECTION'
    risk=Decimal(p['side'])*(fill-Decimal(str(p['sl'])))
    reason,actual=xp.executable(p,float(fill),q2[1],q2[2],FEE)
    fill_risk=lr.estimate(filled,fill,p['sl'],side,q2[1],q2[2]) if risk>0 else None
    tolerated=(actual is None and reason in ('STOP_RANGE','ANTI_CHASE','STRUCTURE_ROOM')
               and r.t.confirmed_fill_metadata().get('entry_source')=='BITGET_FILL_HISTORY'
               and small_drift(live_entry,fill,p['sl'])
               and (2*FEE*float(fill)+max(q2[2]-q2[1],.0002*float(fill)))<=xp.COST_CAP*float(risk))
    if tolerated:LOG.info('[EMA XAU FILL] small verified price drift accepted | %s',reason)
    invalid=((actual is None and not tolerated) or risk<=0 or fill_risk is None or fill_risk>cap
             or filled*fill>Decimal('400')*Decimal('1.01'))
    # Keep exact owned leg in the durable ledger, even for an invalid slippage outcome.
    pos=dict(entry_quote=str(live_entry),entry_bid=str(q2[1]),entry_ask=str(q2[2]),planned_risk_usdt=str(planned_risk),fill_risk_usdt=str(fill_risk) if fill_risk is not None else None,market=market,side=side,qty=str(filled),initial_qty=str(filled),entry=str(fill),sl=str(p['sl']),
             risk=str(risk),tp1=0,tp2=float(fill+Decimal(p['side'])*Decimal(str(xp.RR))*risk),
             trimmed=True,single_tp=True,engine=ENGINE,strategy_version="XAU_V11_M15_LIVE" if m15 else "XAU_V11_LIVE",entry_order=oid,entry_fill_metadata=r.t.confirmed_fill_metadata(),
             opened_at=int(now.timestamp()),exit_orders=[])
    r.fill_chart(s,pos,a,'15m' if m15 else '1h')
    stop_ok=False
    stop_failure="NOT_VERIFIED"
    for attempt in range(3):
        after=await r.t.snapshot()
        row=r.positions(after).get((market,side))
        if row is None:raise ValueError('XAU fill position missing')
        r.check_leg(row,pos)
        if str(row.get('cTime','')).isdigit():pos['exchange_open_ms']=int(row['cTime'])
        try:r.stop(after,pos);stop_ok=True;break
        except (ValueError,KeyError,TypeError) as exc:
            # Fixed validator reasons, no raw exchange objects or credentials.
            known={'unique exchange stop not verified','stop is not verified pending','unexpected stop settlement','unknown stop trigger type','stop execution type not verified','stop is not a market stop','exchange stop price mismatch','exchange stop quantity mismatch','conflicting protection direction','unknown protection direction'}
            stop_failure=str(exc) if str(exc) in known else type(exc).__name__
            if attempt<2:await asyncio.sleep(1)
    if invalid or not stop_ok:
        LOG.warning('[EMA XAU FILL AUDIT] executable=%s geometry_ok=%s fill_risk=%s cap=%s stop_verified=%s stop_failure=%s',reason,risk>0,fill_risk,cap,stop_ok,'NONE' if stop_ok else stop_failure)
        pos['emergency_exit']=True;pos['emergency_reason']='RISK_CAP_AFTER_FILL' if fill_risk is None or fill_risk>cap else 'SL_OR_FILL_INVALID';r.data['pilot_halted']=True;r.data['positions'][s]=pos;r.t.commit()
        r.alert('⚠️ XAU LIVE: invalid fill or unverified SL; attempting owned-leg emergency close')
        await r.emergency_close(s,pos);return
    r.data['positions'][s]=pos;r.t.commit()
    LOG.info('[LIVE XAU FILLED] %s qty=%s entry=%s SL=%s TP=%s',side,filled,fill,pos['sl'],pos['tp2'])
    entry_report,entry_source=entry_display(pos)
    r.alert(f'🟢 XAU V1.1 LIVE PILOT {side.upper()}\nEntry {entry_report} ({entry_source}) | Qty {filled}\nSL {pos["sl"]} (verified) | Single TP {pos["tp2"]:.4f} (1.35R)')

async def manage(r,s,p,snap):
    now=pd.Timestamp.now(tz='UTC');cal=calendar(r);cal.refresh(now)
    q=pr.quote(await r.t.ex.fetch_ticker(s))
    if not q:return
    d=1 if p['side']=='long' else -1;px=q[1] if d==1 else q[2]
    if d*(px-p['tp2'])>=0:reason='TP_SINGLE'
    elif not cal.known(now) or cal.blackout(now):reason='XAU_NEWS_GUARD'
    elif time.time()-p['opened_at']>=xp.HOLD_HOURS*3600 or (now.weekday()==4 and now.hour>=20) or now.weekday()==5:reason='XAU_TIME_EXIT'
    else:return
    fresh=await r.t.snapshot();r.reconcile(fresh)
    if s not in r.data['positions']:return
    qty=positive(p['qty'])
    actual,fill,oid=await r.t.order(p['market'],p['side'],'close',qty,new_client_oid())
    if actual!=qty:raise ValueError('XAU close fill mismatch')
    after=await r.t.snapshot()
    if r.positions(after).get((p['market'],p['side'])) is not None:raise ValueError('XAU close not flat')
    p['exit_orders'].append(dict(id=oid,qty=str(actual),price=str(fill),**r.t.confirmed_fill_metadata()))
    r.data['closed'].append(dict(p,closed_at=int(time.time()),reason=reason,net_pnl=None))
    del r.data['positions'][s];r.data['states'].setdefault(s,{})['last_exit']=int(time.time());r.t.commit()
    r.alert(f'XAU LIVE — {reason}\nQty {actual} | Fill {fill}\nNet PnL pending reconciliation')
