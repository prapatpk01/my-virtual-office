"""EMA-only Classic Bitget live transport. No shared connector or PAPER state.

All private mutations require explicit arming AND a durable pending intent.
Never retry a mutation automatically; uncertain outcomes require operator review.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
import fcntl
from decimal import Decimal
from pathlib import Path
from bitget_preflight import PRODUCT, KEYS, READS, _rows, _numeric, _account_fields
from live_entry_fills import try_entry_fills

LOG=logging.getLogger("ema_bitget_live")


def live_requested(env=os.environ):
    return env.get('PAPER_TRADING', '').strip().lower() in {'false', '0', 'no'}


def pilot_requested(env=os.environ):
    # Separate, explicitly approved limited real-money rollout. This does not
    # certify exchange execution. Never combine with validated full mode.
    return (env.get('EMA_LIVE_PILOT','').strip().lower()=='true'
            and env.get('EMA_LIVE_EXECUTION_VALIDATED','').strip().lower()!='true'
            and env.get('EMA_BITGET_DEMO_VALIDATION','').strip().lower()!='true')


PILOT_MARKETS = {'BTCUSDT':'BTC/USDT:USDT','SOLUSDT':'SOL/USDT:USDT','CLUSDT':'CL/USDT:USDT','XAUUSDT':'XAU/USDT:USDT'}

def xau_pilot_enabled(env=os.environ):
    return env.get('EMA_XAU_LIVE_PILOT','').strip().lower()=='true' and pilot_requested(env)

def pilot_symbols(env=os.environ):
    scope=env.get('EMA_LIVE_PILOT_SCOPE','BTC_ONLY').strip().upper()
    if scope=='BTC_ONLY':return (PILOT_MARKETS['BTCUSDT'],)
    if scope=='ALL_ELIGIBLE':
        configured=env.get('SYMBOLS',','.join(PILOT_MARKETS.values())).split(',')
        return tuple(s for s in PILOT_MARKETS.values() if s in [x.strip() for x in configured]
                     and (s!=PILOT_MARKETS['XAUUSDT'] or xau_pilot_enabled(env)))
    return ()

def pilot_used(state):
    markets=state.get('pilot_attempted_markets',[])
    if not isinstance(markets,list) or any(m not in PILOT_MARKETS for m in markets):
        raise ValueError('invalid pilot attempt ledger')
    return set(markets) | ({'BTCUSDT'} if state.get('pilot_attempted') and not markets else set())

def pilot_slots(env=os.environ):
    # Previous pilots default to one; the user explicitly configures two.
    try:
        n=Decimal(env.get('MAX_POSITIONS','1'))
        return min(2,int(n)) if n in (1,2,3,4) else 0
    except (ArithmeticError,TypeError,ValueError):return 0

def pilot_can_open(state,env,symbol):
    allowed=pilot_symbols(env)
    market=next((m for m,s in PILOT_MARKETS.items() if s==symbol),None)
    used=pilot_used(state)
    reviewed=state.get('reviewed_xau_exit') or {}
    # One new setup after the verified historical exit. Keep original attempt history.
    xau_grant = (market=='XAUUSDT' and market in used and reviewed
        and reviewed.get('entry') and reviewed.get('exit') and 'xau_reentry_used' not in state
        and [r.get('entry_order') for r in state['closed'] if r.get('market')==market]==[reviewed['entry']]
        and any(r.get('market')==market and r.get('reason')=='UNVERIFIED_SL_EMERGENCY_EXIT'
                and r.get('emergency_reason')=='SL_OR_FILL_INVALID'
                and len(r.get('exit_orders',[]))==1 and r['exit_orders'][0].get('id')==reviewed['exit']
                for r in state['closed']))
    sol=state.get('reviewed_sol_exit') or {}
    sol_grant=(market=='SOLUSDT' and sol.get('entry') and sol.get('exit')
               and 'sol_reentry_used' not in state
               and [r.get('entry_order') for r in state['closed'] if r.get('market')==market]==[sol['entry']])
    if (symbol not in allowed or (market in used and not (xau_grant or sol_grant)) or state['pending'] is not None
        or symbol in state['positions'] or len(state['positions'])>=pilot_slots(env) or state.get('pilot_halted')):
        return False
    # Another leg is eligible only if it is bot-owned, already consumed,
    # and its durable lifecycle has no unresolved protection transition.
    for key,p in state['positions'].items():
        if (PILOT_MARKETS.get(p.get('market'))!=key or p.get('market') not in used
                or p.get('emergency_exit') or p.get('needs_lock')):
            return False
    # Any prior close not attributed to an already consumed pilot blocks rollout.
    for row in state['closed']:
        if row.get('market') not in used:
            return False
        if (row.get('market')=='SOLUSDT' and sol.get('entry') and sol.get('exit')
                and row.get('entry_order')==sol['entry'] and row.get('emergency_reason')=='SL_NOT_VERIFIED'
                and len(row['exit_orders'])==1 and row['exit_orders'][0]['id']==sol['exit']):
            continue
        if row.get('reason')=='UNVERIFIED_SL_EMERGENCY_EXIT' and not (
                reviewed and row.get('market')=='XAUUSDT' and row.get('entry_order')==reviewed['entry']
                and len(row['exit_orders'])==1 and row['exit_orders'][0]['id']==reviewed['exit']):
            return False
    return True

def armed(env=os.environ):
    return (live_requested(env) and env.get('BITGET_LIVE_ARMED', '').strip().lower() == 'true'
            and env.get('BITGET_DEMO', '').strip().lower() == 'false'
            and env.get('EXCHANGE_ID', '').strip().lower() == 'bitget'
            and env.get('BITGET_PRODUCT_TYPE', PRODUCT).strip().upper() == PRODUCT
            and env.get('BITGET_MARGIN_MODE', 'crossed').strip().lower() == 'crossed'
            and env.get('EMA_BITGET_DEMO_VALIDATION','').strip().lower()!='true'
            and ((env.get('EMA_LIVE_EXECUTION_VALIDATED', '').strip().lower() == 'true'
                  and env.get('EMA_LIVE_PILOT','').strip().lower()!='true')
                 or (pilot_requested(env) and bool(pilot_symbols(env)))))


def positive(x):
    v = _numeric(x)
    if v <= 0:
        raise ValueError('nonpositive value')
    return v


def decimal_wire(value):
    """Bitget expects plain base-coin/price decimal strings, not exponent notation."""
    fixed = format(positive(value), 'f')
    return fixed.rstrip('0').rstrip('.') if '.' in fixed else fixed


def new_client_oid():
    return 'ema-' + uuid.uuid4().hex[:28]


def exchange_error_code(exc):
    match = re.search(r'["\']code["\']\s*:\s*["\']?(\d{5})(?!\d)', str(exc))
    return match.group(1) if match else 'N/A'


def payload(response):
    if not isinstance(response, dict) or response.get('code') != '00000' or not isinstance(response.get('data'), dict):
        raise ValueError('unexpected Bitget response')
    return response['data']


class Ledger:
    def __init__(self, state_dir, *, demo=False):
        root = Path(state_dir) / ('ema_bitget_demo_validation_v1' if demo else 'ema_bitget_live_v1')
        root.mkdir(parents=True, exist_ok=True)
        self.lock = (root / 'lock').open('a')
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.path = root / 'ledger.json'
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data.get('version') != 1 or not all(k in self.data for k in ('pending', 'positions', 'states', 'closed')):
                raise ValueError('invalid LIVE ledger')
        else:
            self.data = dict(version=1, pending=None, positions={}, states={}, closed=[])
            self.save()

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        with tmp.open('w') as f:
            json.dump(self.data, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        fd = os.open(self.path.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def close(self):
        self.lock.close()


class Transport:
    def __init__(self, exchange, ledger, env=os.environ):
        self.ex, self.ledger, self.env = exchange, ledger, env

    @classmethod
    def connect(cls, ledger, env=os.environ, factory=None):
        if env.get('EXCHANGE_ID', '').strip().lower() != 'bitget' or env.get('BITGET_PRODUCT_TYPE', PRODUCT).strip().upper() != PRODUCT:
            raise ValueError('only Bitget Classic USDT-FUTURES supported')
        if env.get('BITGET_DEMO', 'false').strip().lower() != 'false':
            raise ValueError('requires real account configuration')
        values = [env.get(k, '') for k in KEYS]
        if any(not v.strip() for v in values):
            raise ValueError('missing Bitget credentials')
        if factory is None:
            from ccxt.async_support import bitget as factory
        return cls(factory(dict(apiKey=values[0], secret=values[1], password=values[2],
            enableRateLimit=True, timeout=8000, verbose=False,
            options=dict(defaultType='swap', defaultSubType='linear', maxRetriesOnFailure=0))), ledger, env)

    async def snapshot(self):
        result = {}
        for name, method, extra in READS:
            response = await getattr(self.ex, method)(dict(productType=PRODUCT, **extra))
            page = name not in ('positions', 'accounts')
            rows = _rows(response, 'entrustedList' if page else None)
            if page and len(rows) >= 100:
                raise ValueError('incomplete account snapshot')
            result[name] = rows
        result['balance'] = _account_fields(result['accounts'])
        result['positions'] = [p for p in result['positions'] if _numeric(p['total']) != 0]
        # Only live pending orders can prove protection. Never import historical plans.
        rows=result['protection']
        for row in rows:
            row['symbol']=str(row.get('symbol') or '').upper()
        for market in {p.get('symbol') for p in result['positions']}:
            if market not in PILOT_MARKETS or any(x['symbol']==market and x.get('planType') in ('loss_plan','pos_loss') for x in rows):continue
            try:
                async with asyncio.timeout(1.5):
                    reply=await self.ex.privateMixGetV2MixOrderOrdersPlanPending(
                        dict(productType=PRODUCT,planType='profit_loss',symbol=market,limit='100'))
                    scoped=_rows(reply,'entrustedList')
                    if len(scoped)>=100 or any(str(x.get('symbol')).upper()!=market for x in scoped):
                        raise ValueError('invalid scoped response')
                    rows.extend(dict(x,symbol=market) for x in scoped if x.get('planType') in ('loss_plan','pos_loss'))
                    LOG.info('[SL CHECK] %s aggregate empty | scoped pending=%d',market,len(scoped))
            except Exception as exc:
                LOG.warning('[SL CHECK] %s scoped GET unavailable %s',market,type(exc).__name__)
        return result

    async def account(self, market_id):
        return payload(await self.ex.privateMixGetV2MixAccountAccount(dict(symbol=market_id, productType=PRODUCT, marginCoin='USDT')))

    async def permissions(self):
        """Classic account API metadata; never return UID or whitelist."""
        a = payload(await self.ex.privateSpotGetV2SpotAccountInfo({}))
        permissions = a.get('authorities')
        if not isinstance(permissions, list) or any(not isinstance(x, str) for x in permissions):
            raise ValueError('unknown API permission schema')
        return dict(order_write='coow' in permissions, position_write='cpow' in permissions,
                    withdrawal_write='wwow' in permissions)

    @staticmethod
    def check_account(account):
        if (account.get('marginMode') != 'crossed' or account.get('posMode') != 'hedge_mode'
                or _numeric(account.get('crossedMarginLeverage')) != 20):
            raise ValueError('requires crossed hedge leverage x20; no automatic changes')

    @staticmethod
    def args(market_id, side, trade_side, size, oid, stop=None):
        if side not in ('long', 'short') or trade_side not in ('open', 'close'):
            raise ValueError('invalid hedge side')
        positive(size)
        a = dict(symbol=market_id, productType=PRODUCT, marginCoin='USDT', marginMode='crossed',
                 size=decimal_wire(size), side='buy' if side=='long' else 'sell', tradeSide=trade_side,
                 orderType='market', clientOid=oid)
        if trade_side == 'open':
            positive(stop)
            # Match the proven Adaptive Classic V2 request: preset trigger only.
            # The optional execute-price parameter must not be sent as literal zero.
            a.update(presetStopLossPrice=decimal_wire(stop))
        return a

    def can_mutate(self):
        return armed(self.env)

    async def mutate(self, method, args, intent):
        if not self.can_mutate():
            raise RuntimeError('LIVE not armed')
        if self.ledger.data['pending'] is not None:
            raise RuntimeError('unresolved LIVE intent; no retry')
        if pilot_requested(self.env):
            self.enforce_pilot(method,args,intent)
        self.ledger.data['pending'] = dict(intent, args=args, method=method, submitted_ms=int(time.time()*1000))
        self.ledger.save()
        try:
            result = await getattr(self.ex, method)(args)
            if isinstance(result, dict) and re.fullmatch(r'\d{5}', str(result.get('code',''))) and result['code']!='00000':
                self.ledger.data['pending']['api_error_code']=str(result['code'])
                self.ledger.save()
            return payload(result)
        except Exception as exc:
            code=exchange_error_code(exc)
            if code!='N/A':
                self.ledger.data['pending']['api_error_code']=code
                self.ledger.save()
            # Only fixed type/code and allowed field names; never raw API text.
            fields=','.join(k for k in ('size','clientOid','presetStopLossPrice',
                'presetStopLossExecutePrice','marginMode','tradeSide','orderType')
                if re.search(r'\b'+k+r'\b',str(exc),re.I)) or 'unspecified'
            LOG.warning('[EMA LIVE SUBMIT FAILURE] method=%s type=%s code=%s fields=%s; intent retained',
                method,type(exc).__name__,code,fields)
            raise

    def enforce_pilot(self,method,args,intent):
        # Persist one attempt per allowed market, at most the configured number (hard maximum two) globally.
        state=self.ledger.data
        market=args.get('symbol')
        symbol=PILOT_MARKETS.get(market)
        if symbol not in pilot_symbols(self.env):
            raise RuntimeError('pilot market not allowed')
        kind=intent.get('kind')
        if kind=='open':
            if (method!='privateMixPostV2MixOrderPlaceOrder' or args.get('tradeSide')!='open'
                or not pilot_can_open(state,self.env,symbol)):
                raise RuntimeError('pilot entry limit')
            if market=='XAUUSDT' and market in pilot_used(state):
                state['xau_reentry_used']=True
            if market=='SOLUSDT' and market in pilot_used(state):
                state['sol_reentry_used']=True
            state['pilot_attempted_markets']=sorted(pilot_used(state)|{market})
            state['pilot_attempted']=True
        elif kind in ('close','lock'):
            p=state['positions'].get(symbol)
            if market not in pilot_used(state) or not p or p.get('market')!=market:
                raise RuntimeError('pilot requires owned position')
            if kind=='close':
                if intent.get('reason') not in ('SL','TP1','TP2','HEALTH_EXIT'):
                    raise RuntimeError('unauthorized close reason')
                if (method!='privateMixPostV2MixOrderPlaceOrder' or args.get('tradeSide')!='close'
                    or args.get('side')!=('buy' if p['side']=='long' else 'sell')
                    or positive(args['size'])>positive(p['qty'])):
                    raise RuntimeError('pilot close exceeds owned leg')
            elif method!='privateMixPostV2MixOrderModifyTpslOrder' or intent.get('symbol')!=symbol:
                raise RuntimeError('pilot lock method not allowed')
        else:raise RuntimeError('pilot mutation not allowed')

    async def order(self, market_id, side, trade_side, size, oid, stop=None, *, reason=None):
        a = self.args(market_id, side, trade_side, size, oid, stop)
        await self.mutate('privateMixPostV2MixOrderPlaceOrder', a, dict(kind=trade_side, oid=oid, reason=reason))
        # Do not substitute the requested size/quote for actual fills.
        for _ in range(6):
            await asyncio.sleep(1)
            d = payload(await self.ex.privateMixGetV2MixOrderDetail(dict(
                symbol=market_id, productType=PRODUCT, clientOid=oid)))
            if d.get('state') == 'filled':
                if (d.get('clientOid')!=oid or d.get('symbol')!=market_id
                    or d.get('posSide')!=side or d.get('tradeSide')!=trade_side
                    or not d.get('orderId') or str(d.get('marginCoin','')).upper()!='USDT'):
                    raise ValueError('fill identity mismatch')
                actual=positive(d['baseVolume'])
                if actual>positive(size):
                    raise ValueError('fill exceeds requested size')
                metadata={}
                for key in ('fee','totalProfits'):
                    if d.get(key) not in ('',None):
                        metadata[key]=str(_numeric(d[key]))
                price=positive(d['priceAvg']);order_id=str(d['orderId'])
                if trade_side=='open':
                    # Order detail already proves actual filled qty and average;
                    # persist before waiting for the (sometimes delayed) history.
                    metadata.update(entry_source='ORDER_DETAIL_PENDING_HISTORY',order_detail_avg=str(price),order_detail_qty=str(actual))
                    self.ledger.data['pending']['confirmed_fill']=dict(metadata)
                    self.ledger.save()
                    verified,reason=await try_entry_fills(self.ex,market_id,order_id,side,actual)
                    if verified:
                        metadata.update(verified);price=positive(verified['fill_vwap'])
                        LOG.info('[EMA ENTRY FILL HISTORY] %s VERIFIED | count=%s qty=%s',market_id,verified['fill_count'],actual)
                    else:
                        metadata['history_pending_reason']=reason
                        LOG.warning('[EMA ENTRY FILL HISTORY] %s PENDING | %s | use confirmed order detail for protection only',market_id,reason)
                self.ledger.data['pending']['confirmed_fill']=metadata
                self.ledger.save()
                return actual, price, order_id
            if d.get('state') in ('cancelled', 'canceled', 'rejected'):
                break
        raise RuntimeError('fill unresolved; intent retained')

    def confirmed_fill_metadata(self):
        pending=self.ledger.data.get('pending') or {}
        return dict(pending.get('confirmed_fill') or {})

    def commit(self):
        self.ledger.data['pending'] = None
        self.ledger.save()


DEMO_KEYS=('BITGET_DEMO_API_KEY','BITGET_DEMO_API_SECRET','BITGET_DEMO_API_PASSPHRASE')

def demo_requested(env=os.environ):
    return env.get('EMA_BITGET_DEMO_VALIDATION','').strip().lower()=='true'

class DemoTransport(Transport):
    """Explicit demo-only execution validation with isolated credentials/ledger."""
    @classmethod
    def connect(cls, ledger, env=os.environ, factory=None):
        if (not demo_requested(env) or not live_requested(env)
                or env.get('BITGET_LIVE_ARMED','').strip().lower()=='true'
                or env.get('EXCHANGE_ID','').strip().lower()!='bitget'
                or env.get('BITGET_PRODUCT_TYPE',PRODUCT).strip().upper()!=PRODUCT):
            raise ValueError('demo validation guard')
        values=[env.get(k,'') for k in DEMO_KEYS]
        if any(not x.strip() for x in values) or values[0]==env.get(KEYS[0],''):
            raise ValueError('dedicated demo credentials required')
        if factory is None:
            from ccxt.async_support import bitget as factory
        exchange=factory(dict(apiKey=values[0],secret=values[1],password=values[2],
             enableRateLimit=True,timeout=8000,verbose=False,headers={'paptrading':'1'},
             options=dict(defaultType='swap',defaultSubType='linear',maxRetriesOnFailure=0)))
        return cls(exchange,ledger,env)

    def can_mutate(self):
        return (demo_requested(self.env) and live_requested(self.env)
                and self.env.get('BITGET_LIVE_ARMED','').strip().lower()!='true'
                and self.ex.headers.get('paptrading')=='1'
                and self.ex.apiKey==self.env.get(DEMO_KEYS[0])
                and self.ex.apiKey!=self.env.get(KEYS[0],''))


async def review_xau_exit(t, snap, readiness):
    """One reviewed legacy exit only. Never release a subsequent safety halt."""
    state = t.ledger.data
    if (state.get('pilot_halted') is not True or 'reviewed_xau_exit' in state
            or not pilot_requested(t.env) or not armed(t.env)
            or not readiness.get('readiness_ok') or not readiness.get('flat')
            or state['positions'] or state['pending'] is not None
            or pilot_used(state) != {'XAUUSDT'} or len(state['closed']) != 1):
        return False
    row = state['closed'][0]
    if (row.get('market') != 'XAUUSDT' or row.get('side') != 'short'
            or row.get('reason') != 'UNVERIFIED_SL_EMERGENCY_EXIT'
            or row.get('emergency_reason') != 'SL_OR_FILL_INVALID'
            or not row.get('emergency_exit') or not row.get('entry_order')
            or abs(row['closed_at'] - 1798456526) > 3
            or positive(row['sl']) != Decimal('3630.11')
            or positive(row['initial_qty']) != Decimal('0.09')
            or len(row['exit_orders']) != 1):
        return False
    exit_order = row['exit_orders'][0]
    def flat(s):
        return all(s.get(k) == [] for k in ('positions','orders','trigger','trailing','protection'))
    if not flat(snap) or not exit_order.get('id'):
        return False
    for action, oid, price in [('open',row['entry_order'],'3604.1'),('close',exit_order['id'],'3603.75')]:
        detail = payload(await t.ex.privateMixGetV2MixOrderDetail(
            dict(productType=PRODUCT, symbol='XAUUSDT', orderId=str(oid))))
        if (str(detail.get('orderId')) != str(oid) or detail.get('symbol') != 'XAUUSDT'
                or detail.get('state') != 'filled' or detail.get('tradeSide') != action
                or detail.get('posSide') != 'short' or detail.get('marginCoin') != 'USDT'
                or positive(detail['baseVolume']) != Decimal('0.09')
                or positive(detail['priceAvg']) != Decimal(price)):
            LOG.warning('[EMA XAU REVIEW] %s identity/quantity mismatch; lock retained', action)
            return False
    if not flat(await t.snapshot()):
        return False
    before = dict(state)
    state['reviewed_xau_exit'] = dict(entry=row['entry_order'], exit=exit_order['id'], at=int(time.time()))
    state['pilot_halted'] = False
    try:
        t.ledger.save()
    except Exception:
        state.clear()
        state.update(before)
        raise
    LOG.info('[EMA XAU REVIEW] entry and exit verified; flat twice; XAU review complete; fresh setups only')
    return True

async def review_sol_exit(t, snap, readiness):
    """One reviewed legacy exit only. Never release a subsequent safety halt."""
    state = t.ledger.data
    if (state.get('pilot_halted') is not True or 'reviewed_sol_exit' in state
            or not pilot_requested(t.env) or not armed(t.env)
            or not readiness.get('readiness_ok') or not readiness.get('flat')
            or state['positions'] or state['pending'] is not None
            or pilot_used(state) != {'XAUUSDT','SOLUSDT'} or len(state['closed']) != 2):
        return False
    row = state['closed'][-1]
    if (row.get('market') != 'SOLUSDT' or row.get('engine') != 'FIB' or row.get('side') != 'short'
            or row.get('reason') != 'UNVERIFIED_SL_EMERGENCY_EXIT'
            or row.get('emergency_reason') != 'SL_NOT_VERIFIED'
            or not row.get('emergency_exit') or not row.get('entry_order')
            or abs(row['closed_at'] - 1798560936) > 3
            or positive(row['sl']) != Decimal('59.785')
            or positive(row['initial_qty']) != Decimal('5.5')
            or len(row['exit_orders']) != 1):
        return False
    exit_order = row['exit_orders'][0]
    def flat(s):
        return all(s.get(k) == [] for k in ('positions','orders','trigger','trailing','protection'))
    if not flat(snap) or not exit_order.get('id'):
        return False
    for action, oid, price in [('open',row['entry_order'],'59.351'),('close',exit_order['id'],'59.331')]:
        detail = payload(await t.ex.privateMixGetV2MixOrderDetail(
            dict(productType=PRODUCT, symbol='SOLUSDT', orderId=str(oid))))
        if (str(detail.get('orderId')) != str(oid) or detail.get('symbol') != 'SOLUSDT'
                or detail.get('state') != 'filled' or detail.get('tradeSide') != action
                or detail.get('posSide') != 'short' or detail.get('marginCoin') != 'USDT'
                or positive(detail['baseVolume']) != Decimal('5.5')
                or (action=='open' and positive(detail['presetStopLossPrice'])!=Decimal('59.785'))
                or positive(detail['priceAvg']) != Decimal(price)):
            LOG.warning('[EMA SOL REVIEW] %s identity/quantity mismatch; lock retained', action)
            return False
    from live_emergency_audit import matching_plans
    history=payload(await t.ex.privateMixGetV2MixOrderOrdersPlanHistory(dict(
        productType=PRODUCT,planType='profit_loss',symbol='SOLUSDT',
        startTime=str(int(row['opened_at'])*1000-5000),endTime=str(int(row['closed_at'])*1000+5000),limit='100')))
    plans=matching_plans(history.get('entrustedList'),row)
    if len(plans)!=1 or plans[0].get('planStatus')!='cancelled' or plans[0].get('planType')!='loss_plan':
        return False
    if not flat(await t.snapshot()):
        return False
    before = dict(state)
    state['reviewed_sol_exit'] = dict(entry=row['entry_order'], exit=exit_order['id'], at=int(time.time()))
    state['pilot_halted'] = False
    try:
        if not pilot_can_open(state,t.env,PILOT_MARKETS['SOLUSDT']):
            state.clear()
            state.update(before)
            return False
        state['states']={k:dict(v,scan=max(v.get('scan',0),int(time.time())//900*900)) for k,v in state['states'].items()}
        t.ledger.save()
    except Exception:
        state.clear()
        state.update(before)
        raise

    LOG.info('[EMA SOL REVIEW] signed fills and cancelled SL verified, flat twice, pilot restored for fresh signals')
    return True
