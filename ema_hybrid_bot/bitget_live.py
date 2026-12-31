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
    """Only current account state matters. Historical attempts never consume a slot."""
    positions=state['positions']
    return (symbol in pilot_symbols(env) and state['pending'] is None
            and symbol not in positions and len(positions)<pilot_slots(env)
            and all(PILOT_MARKETS.get(p.get('market'))==key and p.get('entry_order')
                    for key,p in positions.items()))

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
        # Enforce current exposure and ownership, without historical quotas.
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
        elif kind in ('close','lock'):
            p=state['positions'].get(symbol)
            if not p or not p.get('entry_order') or p.get('market')!=market:
                raise RuntimeError('pilot requires owned position')
            if kind=='close':
                if intent.get('reason') not in ('SL','TP1','TP2','TP_SINGLE','HEALTH_EXIT'):
                    raise RuntimeError('unauthorized close reason')
                if intent.get('reason')=='TP_SINGLE' and (not p.get('single_tp') or positive(args['size'])!=positive(p['qty'])):
                    raise RuntimeError('single target requires full owned leg')
                if p.get('single_tp') and intent.get('reason') in ('TP1','TP2'):
                    raise RuntimeError('single target cannot use partial target protocol')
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

    async def clear_unfilled_entry(self,snap):
        """Recheck a terminal, zero-fill order. Never clear ambiguous submissions."""
        p=self.ledger.data.get('pending') or {}
        a=p.get('args') or {}
        market=a.get('symbol')
        oid=p.get('oid')
        if (p.get('kind')!='open' or p.get('confirmed_fill') or market not in PILOT_MARKETS
                or not oid or oid!=a.get('clientOid') or a.get('tradeSide')!='open'
                or PILOT_MARKETS[market] in self.ledger.data['positions']
                or any(snap.get(k)!=[] for k in ('orders','trigger','trailing'))
                or any(x.get('symbol')==market for k in ('positions','protection') for x in snap[k])):
            return False
        d=payload(await self.ex.privateMixGetV2MixOrderDetail(dict(
            symbol=market,productType=PRODUCT,clientOid=oid)))
        if (d.get('clientOid')!=oid or d.get('symbol')!=market or d.get('tradeSide')!='open'
                or d.get('state') not in ('cancelled','canceled','rejected')
                or _numeric(d.get('baseVolume'))!=0):
            return False
        self.commit()
        LOG.info('[EMA ENTRY] %s confirmed terminal zero fill; waiting for a fresh setup',market)
        return True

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
