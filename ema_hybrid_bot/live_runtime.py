"""Independent Bitget live runtime; PAPER bot remains unchanged.

Standby performs private GETs only. Armed mode is experimental and deliberately
fails closed on ambiguous writes, foreign exposure, or unverified protection.
"""
from __future__ import annotations
import asyncio
import logging
import os
import time
import uuid
from pathlib import Path
import pandas as pd
from decimal import Decimal

from bitget_live import Ledger, Transport, armed, positive, PRODUCT
from live_readiness import audit, log_report, configured_symbols
from adaptive_v2 import risk_ok
from adaptive_v22 import execution_quality
import primary_runtime as pr
from fx_session import fx_entry_session

LOG = logging.getLogger('ema_bitget_live')
FEE = .0006


class Runner:
    def __init__(self, transport, core):
        self.t = transport
        self.data = transport.ledger.data
        self.core = core
        self.strat = core.EMAHybridProStrategy()
        self.active_policy = pr.configured_version()
        if self.strat.strategy_version != 'V3.1B':
            raise ValueError('LIVE requires current EMA V3.1B')
        if (os.getenv('LEVERAGE','20')!='20' or float(os.getenv('FIXED_MARGIN_USDT','20'))!=20 or os.getenv('MAX_POSITIONS','4')!='4'):
            raise ValueError('LIVE risk configuration mismatch')
        self.symbols = configured_symbols()
        if len(self.symbols) != len(set(self.symbols)):
            raise ValueError('duplicate symbols')

    async def _frame(self, symbol, tf, minutes, limit=300):
        raw = await self.t.ex.fetch_ohlcv(symbol, tf, limit=limit)
        frame = self.core._ohlcv_to_df(raw)
        frame = frame[frame.index + pd.Timedelta(minutes=minutes) <= pd.Timestamp.now(tz='UTC')]
        frame.attrs['symbol'] = symbol
        return frame

    async def _entry_frames(self, symbol):
        m,h = await asyncio.gather(self._frame(symbol,'15m',15), self._frame(symbol,'1h',60))
        return m,m,h,h

    def market(self, symbol):
        m = self.t.ex.market(symbol)
        if not (m.get('swap') and m.get('linear') and m.get('settle')=='USDT' and m.get('active') is True):
            raise ValueError('market not active USDT perpetual')
        return m

    def amount(self, symbol, base):
        m = self.market(symbol)
        cs = positive(m['contractSize'])
        contracts = positive(self.t.ex.amount_to_precision(symbol, float(Decimal(str(base))/cs)))
        minimum = m.get('limits',{}).get('amount',{}).get('min')
        if minimum is None or contracts < positive(minimum):
            raise ValueError('minimum lot unknown or violated')
        q = contracts*cs
        if q > Decimal(str(base)):
            raise ValueError('size rounded up')
        return q

    def price(self, symbol, x):
        return positive(self.t.ex.price_to_precision(symbol, x))

    def positions(self, snap):
        result = {}
        for row in snap['positions']:
            key = (row['symbol'], row['holdSide'])
            if key in result or row.get('marginCoin') != 'USDT':
                raise ValueError('unexpected position')
            result[key] = row
        return result

    def stop(self, snap, p):
        matches = [r for r in snap['protection'] if r.get('symbol')==p['market']
                   and r.get('holdSide')==p['side'] and r.get('planType') in ('loss_plan','pos_loss')]
        if len(matches)!=1:
            raise ValueError('unique exchange stop not verified')
        r=matches[0]
        if positive(r['triggerPrice']) != positive(p['sl']) or _numeric_optional(r.get('executePrice')) != 0:
            raise ValueError('exchange stop mismatch')
        if r['planType']=='loss_plan' and positive(r['size']) != positive(p['qty']):
            raise ValueError('exchange stop quantity mismatch')
        if not r.get('orderId'):
            raise ValueError('stop id missing')
        return r

    def reconcile(self, snap):
        actual=self.positions(snap)
        for s,p in list(self.data['positions'].items()):
            k=(p['market'],p['side'])
            row=actual.pop(k,None)
            if row is None:
                # Flat is authoritative; exact realized fees/PnL require history.
                self.data['closed'].append(dict(p,closed_at=int(time.time()),reason='EXCHANGE_FLAT',net_pnl=None))
                del self.data['positions'][s]
                self.data['states'].setdefault(s,{})['last_exit']=int(time.time())
                self.t.ledger.save()
                continue
            if positive(row['total']) != positive(p['qty']) or row.get('marginMode')!='crossed' or row.get('posMode')!='hedge_mode' or positive(row['leverage'])!=20:
                raise ValueError('position mismatch')
            self.stop(snap,p)
            if p.get('needs_lock'):
                raise ValueError('TP1 lock unfinished; manual review')
        if actual or snap['orders'] or snap['trigger'] or snap['trailing']:
            raise ValueError('foreign exposure/orders; manual review required')
        expected={(p['market'],p['side']) for p in self.data['positions'].values()}
        if any((r.get('symbol'),r.get('holdSide')) not in expected or r.get('planType') not in ('loss_plan','pos_loss') for r in snap['protection']):
            raise ValueError('foreign protection plan')

    async def scan(self, s, snap):
        if s in self.data['positions'] or len(self.data['positions'])>=4: return
        if pr.root(s)=='CL' and not fx_entry_session(preopen_hours=0).entries_allowed: return
        st=self.data['states'].setdefault(s,{})
        now=int(time.time()); asof=now//900*900
        if now-asof>120 or st.get('scan',0)>=asof or now-st.get('last_exit',0)<1800: return
        data=await pr.frames(self,s); ticker=await self.t.ex.fetch_ticker(s); q=pr.quote(ticker)
        if not q:return
        result=pr.evaluate(self,s,data,ticker,asof,st,True)
        st['scan']=asof; self.t.ledger.save()
        d=result.decision
        LOG.info('[LIVE SCAN] %s %s:%s %s',s,d.action,d.reason,d.selected)
        if d.action!='ENTER' or d.side not in (-1,1):return
        side='long' if d.side==1 else 'short'; entry=q[2] if side=='long' else q[1]
        if d.selected=='TH_V22':
            h=result.hunter_signal
            if not h or not h.levels or h.action!='ENTER' or h.side.lower()!=side or not result.votes[1].ready or h.diagnostics.get('quality_score',0)<85:return
            risk=abs(h.levels.entry_reference-h.levels.stop);sl,_,_=pr.plan(entry,risk,side);atr=None
        elif d.selected=='EMA_V31B':
            n=result.native_signal;ns=result.native_status or {}
            if not n or not result.votes[0].ready or ns.get('score',0)<80 or not ns.get('event') or n.side.value.lower()!=side:return
            if pr.is_selective(self) and (result.votes[1].bias!=d.side or not result.votes[1].strong):return
            sl=float(n.stop_loss);atr=float(n.atr15)
            if not risk_ok(entry,sl,atr,side):return
            risk=abs(entry-sl)
        else:return
        sl=self.price(s,sl)
        qty=self.amount(s,400/entry); trim=self.amount(s,qty*Decimal('.7'))
        self.amount(s,qty-trim)
        if trim>=qty:return
        rr,quality=execution_quality(ticker,entry,float(sl),side,FEE,float(trim/qty))
        if quality!='PASS' or (2*FEE*entry+max(q[2]-q[1],.0002*entry))/risk>.2:return
        fresh=await self.t.snapshot();self.reconcile(fresh)
        if s in self.data['positions'] or len(self.data['positions'])>=4:return
        if fresh['balance']['cross_available'] is None or fresh['balance']['cross_available']<Decimal('21'):return
        market=self.market(s)['id'];self.t.check_account(await self.t.account(market))
        filled,fill,oid=await self.t.order(market,side,'open',qty,'ema-'+uuid.uuid4().hex,str(sl))
        # Preserve actual exchange preset stop, never widen a live stop after fill.
        actual_risk=(fill-sl) if side=='long' else (sl-fill)
        if actual_risk<=0 or (atr is not None and not risk_ok(float(fill),float(sl),atr,side)):
            raise ValueError('unacceptable fill; exchange stop retained; manual review')
        _,tp1,tp2=pr.plan(float(fill),float(actual_risk),side)
        p=dict(market=market,side=side,qty=str(filled),initial_qty=str(filled),entry=str(fill),sl=str(sl),risk=str(actual_risk),tp1=tp1,tp2=tp2,trimmed=False,engine=d.selected,entry_order=oid,opened_at=now,exit_orders=[])
        after=await self.t.snapshot()
        row=self.positions(after).get((market,side))
        if row is None or positive(row['total'])!=filled:raise ValueError('fill/position mismatch')
        self.stop(after,p)
        self.data['positions'][s]=p
        if d.selected=='TH_V22':st.setdefault('hunter',{})['last_entry_ts']=h.ts
        else:st.setdefault('v31b',{})['consumed_event']=ns['event']
        self.t.commit();LOG.info('[LIVE FILLED] %s %s actual qty=%s entry=%s SL=%s',s,side,filled,fill,sl)

    async def manage(self,s,p,snap):
        ticker=await self.t.ex.fetch_ticker(s);q=pr.quote(ticker)
        if not q:return
        d=1 if p['side']=='long' else -1;px=q[1] if d==1 else q[2]
        qty=positive(p['qty']); hit2=d*(px-p['tp2'])>=0
        hit1=not p['trimmed'] and d*(px-p['tp1'])>=0
        if not hit1 and not hit2:return
        trim=self.amount(s,qty*Decimal('.7')) if hit1 else qty
        if hit1:self.amount(s,qty-trim)
        actual,fill,oid=await self.t.order(p['market'],p['side'],'close',trim,'ema-'+uuid.uuid4().hex)
        if actual!=trim:raise ValueError('close fill mismatch')
        p['exit_orders'].append(dict(id=oid,qty=str(actual),price=str(fill)))
        remaining=qty-actual
        after=await self.t.snapshot();row=self.positions(after).get((p['market'],p['side']))
        if remaining==0:
            if row is not None:raise ValueError('close reconciliation failed')
            self.data['closed'].append(dict(p,closed_at=int(time.time()),reason='TP2',net_pnl=None))
            del self.data['positions'][s];self.data['states'].setdefault(s,{})['last_exit']=int(time.time())
            self.t.commit();return
        if row is None or positive(row['total'])!=remaining:raise ValueError('partial reconciliation failed')
        p['qty']=str(remaining);p['trimmed']=True;p['needs_lock']=True
        # Verify stop on remaining leg before starting second mutation. Never cancel
        # an existing protective stop to replace it. If Bitget removed it, halt.
        stop=self.stop(after,p)
        lock=self.price(s,positive(p['entry'])+d*Decimal('.15')*positive(p['risk']))
        self.t.commit()
        args=dict(symbol=p['market'],productType=PRODUCT,marginCoin='USDT',orderId=stop['orderId'],
                  triggerPrice=str(lock),triggerType=stop['triggerType'],executePrice='0',
                  size='' if stop['planType']=='pos_loss' else str(remaining))
        await self.t.mutate('privateMixPostV2MixOrderModifyTpslOrder',args,dict(kind='lock'))
        p['sl']=str(lock);self.stop(await self.t.snapshot(),p);p['needs_lock']=False;self.t.commit()
        LOG.info('[LIVE TP1] %s actual trim=%s BE lock=%s',s,actual,lock)


def _numeric_optional(x):
    # Unknown execute price is not proof of a market stop.
    return Decimal(str(x)) if x not in (None,'') else None


async def run(core):
    ledger=None;t=None
    try:
        ledger=Ledger(os.environ.get('STATE_DIR','state'))
        t=Transport.connect(ledger)
        # A restart must not lose a pending mutation. Require an actual mounted
        # Railway volume, not merely an ephemeral /data directory.
        mount=os.getenv('RAILWAY_VOLUME_MOUNT_PATH','')
        state=Path(os.environ.get('STATE_DIR','state')).resolve()
        persistent=bool(mount and Path(mount).is_mount() and state.is_relative_to(Path(mount).resolve()))
        is_armed=armed() and persistent
        if armed() and not persistent:
            LOG.warning('[EMA BITGET] arming blocked: persistent Railway volume not verified')
        LOG.info('[EMA BITGET] %s | XAU PAPER-only excluded | x20 / $20 / max 4', 'LIVE ARMED EXPERIMENTAL' if is_armed else 'LIVE STANDBY GET ONLY')
        runner=Runner(t,core) if is_armed else None
        if runner:await t.ex.load_markets()
        last_audit = 0.0
        while True:
            try:
                async with asyncio.timeout(90):
                    snap=await t.snapshot()
                    LOG.info('[EMA BITGET] %s GET OK | funded=%s | positions=%d | orders=%d | plans=%d | pending_intent=%s',
                        'ARMED' if is_armed else 'STANDBY',snap['balance']['funded'],len(snap['positions']),len(snap['orders']),
                        sum(len(snap[k]) for k in ('trigger','trailing','protection')),bool(ledger.data['pending']))
                    if time.monotonic()-last_audit >= 300 or last_audit == 0:
                        log_report(LOG,await audit(t,snap,persistent))
                        last_audit=time.monotonic()
                    if runner:
                        if ledger.data['pending'] is not None:raise RuntimeError('unresolved intent')
                        runner.reconcile(snap)
                        for s,p in list(ledger.data['positions'].items()):
                            await runner.manage(s,p,snap)
                        for s in runner.symbols:
                            if ledger.data['pending'] is not None:break
                            await runner.scan(s,snap)
            except asyncio.CancelledError:raise
            except Exception as exc:
                LOG.warning('[EMA BITGET] HALT cycle | %s | pending_intent=%s; no blind retry',type(exc).__name__,bool(ledger.data['pending']))
            await asyncio.sleep(20 if is_armed else 60)
    except asyncio.CancelledError:raise
    except Exception as exc:
        LOG.error('[EMA BITGET] startup blocked: %s; no orders sent',type(exc).__name__)
        while True:await asyncio.sleep(60)
    finally:
        if t:await t.ex.close()
        if ledger:ledger.close()
