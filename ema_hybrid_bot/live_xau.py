"""XAU V1.1 strategy-specific LIVE pilot adapter.
Signal and session logic unchanged; use confirmed fills, native stop, single TP,
existing XAU 0.25% planned risk cap, and $20 maximum margin.
"""
from __future__ import annotations
import asyncio
import logging
import time
import uuid
from decimal import Decimal
import pandas as pd
import primary_runtime as pr
import xau_paper_engine as xp
from bitget_live import pilot_can_open, positive, PRODUCT, xau_pilot_enabled

LOG=logging.getLogger('ema_xau_live')
SYMBOL='XAU/USDT:USDT'
ENGINE='XAU_V11_LIVE_PILOT'
FEE=.0006

def planned_qty(equity, entry, risk, cost_r):
    cap=positive(equity)*Decimal(str(xp.RISK_PCT))
    unit=positive(risk)*(1+Decimal(str(cost_r)))
    return min(Decimal('400')/positive(entry),cap/unit),cap

def calendar(r):
    if not hasattr(r,'xau_calendar'):r.xau_calendar=xp.Calendar()
    return r.xau_calendar

async def market_allowed(r):
    response=await r.t.ex.publicMixGetV2MixMarketContracts(dict(productType=PRODUCT,symbol='XAUUSDT'))
    if response.get('code')!='00000':return False
    rows=[x for x in response.get('data',[]) if x.get('symbol')=='XAUUSDT']
    return bool(len(rows)==1 and rows[0].get('symbolStatus')=='normal'
                and positive(rows[0]['minLever'])<=20<=positive(rows[0]['maxLever']))

async def scan(r,s,snap):
    if s!=SYMBOL or not getattr(r,'pilot',False) or not xau_pilot_enabled(r.t.env):return
    if not pilot_can_open(r.data,r.t.env,s):return
    now=pd.Timestamp.now(tz='UTC');m15=xp.m15_profile();asof=now.floor('15min' if m15 else '1h')
    def wait(reason):LOG.info('[LIVE XAU SCAN] %s | %s',xp.profile_name(m15),reason)
    if not xp.entry_session(asof) or (now-asof).total_seconds()>300:return
    st=r.data['states'].setdefault(s,{})
    if st.get('scan',0)>=int(asof.timestamp()):return
    cal=calendar(r);cal.refresh(now)
    if not cal.known(now):return wait('NEWS_CALENDAR_UNAVAILABLE')
    if cal.blackout(now):return wait('USD_NEWS_BLACKOUT')
    if m15:
        a,b=await asyncio.gather(r._frame(s,'15m',15,1000),r._frame(s,'1h',60,1000))
        reason,p,_=xp.evaluate_m15(a,b,asof,cal.events)
    else:
        a=await r._frame(s,'1h',60,1000)
        reason,p,_=xp.evaluate(a,asof,cal.events)
    st['scan']=int(asof.timestamp());r.t.ledger.save()
    if p is None:return wait(reason)
    q=pr.quote(await r.t.ex.fetch_ticker(s))
    if not q:return wait('INVALID_QUOTE')
    side='long' if p['side']==1 else 'short'
    entry=q[2] if side=='long' else q[1]
    p=dict(p,sl=float(r.price(s,p['sl'])))
    reason,plan=xp.executable(p,entry,q[1],q[2],FEE)
    if plan is None:return wait(reason)
    fresh=await r.t.snapshot();r.reconcile(fresh)
    if not pilot_can_open(r.data,r.t.env,s):return
    available=fresh['balance'].get('cross_available')
    if available is None:return wait('MARGIN_UNAVAILABLE')
    desired,cap=planned_qty(fresh['balance']['equity'],entry,plan['risk'],plan['cost_r'])
    try:qty=r.amount(s,desired)
    except ValueError:return wait('RISK_OR_MIN_LOT_BLOCK')
    if qty*positive(plan['risk'])*(1+Decimal(str(plan['cost_r'])))>cap:return wait('RISK_CAP')
    if available<qty*positive(entry)*(Decimal('0.05')+Decimal(str(FEE))):return wait('MARGIN_BLOCK')
    perms=await r.t.permissions()
    if not perms['order_write'] or not perms['position_write'] or perms['withdrawal_write']:return wait('API_PERMISSION_BLOCK')
    if not await market_allowed(r):return wait('CONTRACT_BLOCK')
    market=r.market(s)['id'];r.t.check_account(await r.t.account(market))
    filled,fill,oid=await r.t.order(market,side,'open',qty,'ema-'+uuid.uuid4().hex,str(p['sl']))
    risk=Decimal(p['side'])*(fill-Decimal(str(p['sl'])))
    reason,actual=xp.executable(p,float(fill),q[1],q[2],FEE)
    invalid=(actual is None or risk<=0 or filled*positive(actual['risk'])*(1+Decimal(str(actual['cost_r'])))>cap
             or filled*fill>Decimal('400')*Decimal('1.01'))
    # Keep exact owned leg in the durable ledger, even for an invalid slippage outcome.
    pos=dict(market=market,side=side,qty=str(filled),initial_qty=str(filled),entry=str(fill),sl=str(p['sl']),
             risk=str(risk),tp1=0,tp2=float(fill+Decimal(p['side'])*Decimal(str(xp.RR))*risk),
             trimmed=True,single_tp=True,engine=ENGINE,strategy_version="XAU_V11_M15_LIVE" if m15 else "XAU_V11_LIVE",entry_order=oid,entry_fill_metadata=r.t.confirmed_fill_metadata(),
             opened_at=int(now.timestamp()),exit_orders=[])
    stop_ok=False
    for attempt in range(3):
        after=await r.t.snapshot()
        row=r.positions(after).get((market,side))
        if row is None:raise ValueError('XAU fill position missing')
        r.check_leg(row,pos)
        if str(row.get('cTime','')).isdigit():pos['exchange_open_ms']=int(row['cTime'])
        try:r.stop(after,pos);stop_ok=True;break
        except (ValueError,KeyError,TypeError):
            if attempt<2:await asyncio.sleep(1)
    if invalid or not stop_ok:
        pos['emergency_exit']=True;r.data['pilot_halted']=True;r.data['positions'][s]=pos;r.t.commit()
        r.alert('⚠️ XAU LIVE: invalid fill or unverified SL; attempting owned-leg emergency close')
        await r.emergency_close(s,pos);return
    r.data['positions'][s]=pos;r.t.commit()
    LOG.info('[LIVE XAU FILLED] %s qty=%s entry=%s SL=%s TP=%s',side,filled,fill,pos['sl'],pos['tp2'])
    r.alert(f'🟢 XAU V1.1 LIVE PILOT {side.upper()}\nEntry {fill} | Qty {filled}\nSL {pos["sl"]} (verified) | Single TP {pos["tp2"]:.4f} (1.35R)')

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
    actual,fill,oid=await r.t.order(p['market'],p['side'],'close',qty,'ema-'+uuid.uuid4().hex)
    if actual!=qty:raise ValueError('XAU close fill mismatch')
    after=await r.t.snapshot()
    if r.positions(after).get((p['market'],p['side'])) is not None:raise ValueError('XAU close not flat')
    p['exit_orders'].append(dict(id=oid,qty=str(actual),price=str(fill),**r.t.confirmed_fill_metadata()))
    r.data['closed'].append(dict(p,closed_at=int(time.time()),reason=reason,net_pnl=None))
    del r.data['positions'][s];r.data['states'].setdefault(s,{})['last_exit']=int(time.time());r.t.commit()
    r.alert(f'XAU LIVE — {reason}\nQty {actual} | Fill {fill}\nNet PnL pending reconciliation')
