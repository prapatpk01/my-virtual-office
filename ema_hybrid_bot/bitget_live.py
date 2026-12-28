"""EMA-only Classic Bitget live transport. No shared connector or PAPER state.

All private mutations require explicit arming AND a durable pending intent.
Never retry a mutation automatically; uncertain outcomes require operator review.
"""
from __future__ import annotations

import asyncio
import json
import os
import fcntl
from decimal import Decimal
from pathlib import Path
from bitget_preflight import PRODUCT, KEYS, READS, _rows, _numeric, _account_fields


def live_requested(env=os.environ):
    return env.get('PAPER_TRADING', '').strip().lower() in {'false', '0', 'no'}


def armed(env=os.environ):
    return (live_requested(env) and env.get('BITGET_LIVE_ARMED', '').strip().lower() == 'true'
            and env.get('BITGET_DEMO', '').strip().lower() == 'false'
            and env.get('EXCHANGE_ID', '').strip().lower() == 'bitget'
            and env.get('BITGET_PRODUCT_TYPE', PRODUCT).strip().upper() == PRODUCT
            and env.get('BITGET_MARGIN_MODE', 'crossed').strip().lower() == 'crossed'
            and env.get('EMA_LIVE_EXECUTION_VALIDATED', '').strip().lower() == 'true')


def positive(x):
    v = _numeric(x)
    if v <= 0:
        raise ValueError('nonpositive value')
    return v


def payload(response):
    if not isinstance(response, dict) or response.get('code') != '00000' or not isinstance(response.get('data'), dict):
        raise ValueError('unexpected Bitget response')
    return response['data']


class Ledger:
    def __init__(self, state_dir):
        root = Path(state_dir) / 'ema_bitget_live_v1'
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
                 size=str(size), side='buy' if side=='long' else 'sell', tradeSide=trade_side,
                 orderType='market', clientOid=oid)
        if trade_side == 'open':
            positive(stop)
            a.update(presetStopLossPrice=str(stop), presetStopLossExecutePrice='0')
        return a

    async def mutate(self, method, args, intent):
        if not armed(self.env):
            raise RuntimeError('LIVE not armed')
        if self.ledger.data['pending'] is not None:
            raise RuntimeError('unresolved LIVE intent; no retry')
        self.ledger.data['pending'] = dict(intent, args=args, method=method)
        self.ledger.save()
        return payload(await getattr(self.ex, method)(args))

    async def order(self, market_id, side, trade_side, size, oid, stop=None):
        a = self.args(market_id, side, trade_side, size, oid, stop)
        await self.mutate('privateMixPostV2MixOrderPlaceOrder', a, dict(kind=trade_side, oid=oid))
        # Do not substitute the requested size/quote for actual fills.
        for _ in range(6):
            await asyncio.sleep(1)
            d = payload(await self.ex.privateMixGetV2MixOrderDetail(dict(
                symbol=market_id, productType=PRODUCT, clientOid=oid)))
            if d.get('state') == 'filled':
                return positive(d['baseVolume']), positive(d['priceAvg']), str(d['orderId'])
            if d.get('state') in ('cancelled', 'canceled', 'rejected'):
                break
        raise RuntimeError('fill unresolved; intent retained')

    def commit(self):
        self.ledger.data['pending'] = None
        self.ledger.save()
