"""Independent Bitget live runtime; PAPER bot remains unchanged.

Standby performs private GETs only. Armed mode is experimental and deliberately
fails closed on ambiguous writes, foreign exposure, or unverified protection.
"""
from __future__ import annotations
import asyncio
import logging
import os
import re
import time
from pathlib import Path
import pandas as pd
from decimal import Decimal

from bitget_live import Ledger, Transport, DemoTransport, demo_requested, pilot_requested, pilot_symbols, pilot_used, pilot_can_open, pilot_slots, armed, positive, PRODUCT, new_client_oid, exchange_error_code
from live_readiness import audit, log_report, configured_symbols, audit_xau
from live_protection import stop_for, plan_side, STOP_TYPES
from live_leverage_sync import requested as sync_requested, run_sync
from live_telegram import LiveTelegram
import live_xau
import five_vote
import live_log
import live_risk as lr
from live_entry_fills import entry_display, small_drift, apply_late_history
from live_rejected_entry import reconcile_rejected
from bitget_real_history import parse_response
from adaptive_v2 import risk_ok
from adaptive_v22 import execution_quality, LIVE_COST_CAP, LIVE_MIN_NET_RR
import primary_runtime as pr
from fx_session import fx_entry_session

LOG = logging.getLogger('ema_bitget_live')


class RoutineLogCadence(logging.Filter):
    """Display-only deduplication; preserve state transitions, warnings and scans."""
    PREFIXES = ('[EMA BITGET]', '[LIVE PILOT]', '[EMA LIVE READINESS]',
                '[EMA XAU READ ONLY]', '[EMA XAU CONTRACT GET]')

    def __init__(self):
        super().__init__()
        self.last = {}

    def filter(self, record):
        if record.levelno != logging.INFO:
            return True
        try:
            msg = record.getMessage()
            if msg.startswith('[EMA SYSTEM 30M]'):
                key = 'snapshot'
            elif msg.startswith('[LIVE PILOT] no remaining eligible attempts;'):
                key = 'pilot_locked'
            elif msg.startswith('[EMA LIVE READINESS]'):
                key = 'readiness:' + msg.split(' | ', 1)[0].split('] ', 1)[-1].split('=', 1)[0]
            elif msg.startswith('[EMA XAU READ ONLY]'):
                key = 'xau_readiness'
            elif msg.startswith('[EMA XAU CONTRACT GET]'):
                key = 'xau_contract'
            else:
                return True
            bucket=int(record.created)//1800
            previous=self.last.get(key)
            if previous == (bucket,msg):
                return False
            self.last[key]=(bucket,msg)
            return True
        except Exception:
            return True


LOG.addFilter(RoutineLogCadence())
FEE = .0006
TP1_SHARE = Decimal('0.60')
TP2_R = 2.0
LIVE_TP = (float(TP1_SHARE), TP2_R)


def invalid_precision(exc):
    return any(c.__name__=='InvalidOrder' for c in type(exc).__mro__)

class EntryConstraint(ValueError):
    pass

class StartupBlock(ValueError):
    # Fixed diagnostic code, never includes environment values or secrets.
    pass

def validate_risk_config(env, pilot):
    try:
        if Decimal(env.get('LEVERAGE','20'))!=20:raise StartupBlock('LEVERAGE_NOT_X20')
        if Decimal(env.get('MARGIN_PER_POSITION_USD','20'))!=20:raise StartupBlock('MARGIN_PER_POSITION_NOT_20')
        if Decimal(env.get('FIXED_MARGIN_USDT','20'))!=20:raise StartupBlock('FIXED_MARGIN_NOT_20')
        slots=Decimal(env.get('MAX_POSITIONS','4'))
        if (slots not in (1,2,3,4) if pilot else slots!=4):raise StartupBlock('MAX_POSITIONS_INVALID')
    except ArithmeticError as exc:raise StartupBlock('RISK_CONFIG_NOT_NUMERIC') from exc

def resize_entry(bot,s,qty,sl,side,quote):
    # Never exceed the original size or change the stop to accommodate a fresh quote.
    _,bid,ask=quote
    px=ask if side=='long' else bid
    ceiling=lr.desired_qty(px,sl,side,bid,ask)
    if qty>ceiling:
        qty=bot.amount(s,ceiling)
    trim=bot.amount(s,qty*TP1_SHARE)
    if not 0<trim<qty or bot.amount(s,qty-trim)!=qty-trim:
        raise EntryConstraint('TP_SPLIT_AFTER_REQUOTE')
    if lr.estimate(qty,px,sl,side,bid,ask)>lr.TARGET:
        raise EntryConstraint('RISK_AFTER_RESIZE')
    return qty,trim

class Runner:
    def __init__(self, transport, core):
        self.t = transport
        self.data = transport.ledger.data
        self.core = core
        self.pilot=pilot_requested(transport.env) and not demo_requested(transport.env)
        validate_risk_config(transport.env,self.pilot)
        try:self.strat=core.EMAHybridProStrategy()
        except ValueError as exc:raise StartupBlock('STRATEGY_INIT_INVALID') from exc
        try:self.active_policy=pr.configured_version()
        except ValueError as exc:raise StartupBlock('DUAL_POLICY_INVALID') from exc
        if self.strat.strategy_version != 'V3.1B':
            raise StartupBlock('STRATEGY_VERSION_NOT_V31B')
        self.strat.live_tp_profile=LIVE_TP
        self.symbols = pilot_symbols(transport.env) if self.pilot else configured_symbols()
        if len(self.symbols) != len(set(self.symbols)):
            raise StartupBlock('DUPLICATE_SYMBOLS')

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
        requested=positive(base)/cs
        minimum = m.get('limits',{}).get('amount',{}).get('min')
        if minimum is None:
            raise EntryConstraint('MIN_LOT_UNKNOWN')
        if requested<positive(minimum):
            raise EntryConstraint('BELOW_MIN_LOT')
        try:
            contracts=positive(self.t.ex.amount_to_precision(symbol, float(requested)))
        except Exception as exc:
            if invalid_precision(exc) or isinstance(exc,ValueError):
                raise EntryConstraint('QTY_PRECISION_OR_ZERO') from exc
            raise
        if contracts<positive(minimum):
            raise EntryConstraint('BELOW_MIN_LOT')
        q = contracts*cs
        if q > Decimal(str(base)):
            raise EntryConstraint('SIZE_ROUNDED_UP')
        return q

    def price(self, symbol, x):
        try:return positive(self.t.ex.price_to_precision(symbol, x))
        except Exception as exc:
            if invalid_precision(exc):raise EntryConstraint('PRICE_PRECISION') from exc
            raise

    def positions(self, snap):
        result = {}
        for row in snap['positions']:
            key = (row['symbol'], row['holdSide'])
            if key in result or str(row.get('marginCoin','')).upper() != 'USDT':
                raise ValueError('unexpected position')
            result[key] = row
        return result

    def stop(self, snap, p, **kwargs):
        return stop_for(snap['protection'],p,**kwargs)

    def alert(self,text):
        tg=getattr(self,'telegram',None)
        if tg:tg.notify(f'{tg.mode}\n{text}')

    def fill_chart(self,s,p,frame,tf):
        # Notification-only; never turn presentation errors into trading errors.
        try:
            from live_trade_chart import caption
            self.alert(caption(s,p,'ENTRY FILL',tf))
            self._chart_frames=getattr(self,'_chart_frames',{})
            self._chart_frames[s]=(frame.tail(250).copy(),tf)
            tg=getattr(self,'telegram',None)
            if tg:tg.notify_chart(frame.tail(250),s,p,'ENTRY FILL',tf)
        except Exception as exc:LOG.warning('[EMA LIVE TG] Entry chart skipped %s',type(exc).__name__)

    def vote_chart(self,s,data,ballots,plans,result,d,asof,position=None):
        try:
            from vote_alert import report
            tg=getattr(self,'telegram',None)
            if not tg:return
            info=report(ballots,plans,result,d,asof)
            if position is None:
                if not plans:return
                sides={ballots[k] for k in plans}
                side={1:'LONG',-1:'SHORT'}.get(next(iter(sides)),'MIXED') if len(sides)==1 else 'MIXED'
                info.update(side=side,reference=float(data[0].close.iloc[-1]))
                tg.notify_chart(data[0].tail(250),s,info,'CANDIDATE VOTE','15m')
            else:
                frame,tf=(data[2],str(data[4])+'m') if d.selected=='TH_V22' else (data[0],'15m')
                tg.notify_chart(frame.tail(250),s,dict(position,**info),'ENTRY FILL',tf)
        except Exception as exc:
            LOG.warning('[EMA LIVE TG] vote chart skipped %s',type(exc).__name__)

    def exit_chart(self,s,p,fill):
        try:
            cached=getattr(self,'_chart_frames',{}).pop(s,None)
            from live_trade_chart import caption
            tf=cached[1] if cached else 'N/A'
            self.alert(caption(s,p,'EMERGENCY EXIT',tf,fill))
            tg=getattr(self,'telegram',None)
            if cached and tg:tg.notify_chart(cached[0],s,p,'EMERGENCY EXIT',tf,fill)
        except Exception as exc:LOG.warning('[EMA LIVE TG] Exit chart skipped %s',type(exc).__name__)

    def check_leg(self, row, p):
        if (positive(row['total'])!=positive(p['qty']) or row.get('marginMode')!='crossed'
                or row.get('posMode')!='hedge_mode' or positive(row['leverage'])!=20):
            raise ValueError('position mismatch')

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
                self.alert(f'🔴 EMA HYBRID — exchange position flat\n{s} {p["side"].upper()}\nExit reason and net PnL pending exchange history')
                continue
            self.check_leg(row,p)
            if p.get('emergency_exit') and getattr(self,'pilot',False):
                # Exact owned leg already checked above. A failed initial stop
                # verification can never be treated as protected.
                continue
            if p.get('needs_lock'):
                self.stop(snap,p,allow_old_size=p.get('pretrim_qty'))
            else:
                self.stop(snap,p)
        if actual or snap['orders'] or snap['trigger'] or snap['trailing']:
            raise ValueError('foreign exposure/orders; manual review required')
        expected={(p['market'],p['side']) for p in self.data['positions'].values()}
        if any(r.get('planType') not in STOP_TYPES or (r.get('symbol'),plan_side(r)) not in expected for r in snap['protection']):
            raise ValueError('foreign protection plan')

    @staticmethod
    def _display_number(value):
        return pr._number(value,4)

    def position_health_log(self,snap):
        """Display-only health on fresh private GET snapshots, every 5m."""
        bucket=int(time.time())//300
        if getattr(self,'_health_bucket',None)==bucket:return
        self._health_bucket=bucket
        for s,p in self.data['positions'].items():
            try:
                row=self.positions(snap).get((p['market'],p['side']))
                if row is None:continue
                mark=row.get('markPrice')
                pnl=row.get('unrealizedPL',row.get('unrealizedPnl'))
                try:self.stop(snap,p);sl_state='VERIFIED'
                except Exception:sl_state='UNVERIFIED'
                from monitoring_v221 import position_risk
                try:
                    score,label,buffer=position_risk(p['side'],float(p['entry']),float(mark),float(p['risk']),float(p['sl']),'UNKNOWN')
                except (ValueError,TypeError,ArithmeticError):score,label,buffer=None,'UNKNOWN',None
                fmt=self._display_number
                entry_report,entry_source=entry_display(p,row.get('openPriceAvg'))
                LOG.info('[EMA HEALTH 5M] %s %s · %s  │  Mark %s · Entry %s (%s) · Qty %s · uPnL %s USDT  │  SL %s %s · TP1 %s · TP2 %s  │  Risk proximity %s/100 %s · SL buffer %sR · snapshot only',
                         s,p['side'].upper(),p.get('engine','N/A'),fmt(mark),entry_report,entry_source,fmt(row.get('total')),fmt(pnl),fmt(p.get('sl')),sl_state,
                         'N/A' if p.get('single_tp') else fmt(p.get('tp1')),fmt(p.get('tp2')),fmt(score),label,fmt(buffer))
            except Exception as exc:LOG.warning('[EMA LIVE | HEALTH 5M] %s unavailable %s',s,type(exc).__name__)

    def log_vote(self,kind,s,ts,q,decision,votes,plans):
        try:LOG.info('%s',live_log.scan(kind,s,ts,q,decision,votes,plans))
        except Exception as exc:LOG.warning('[EMA LOG] %s %s %s %s',s,kind,decision.action,type(exc).__name__)

    async def locked_scan_preview(self,asof):
        """Market-data-only scan; a fresh strategy and copied diagnostic state.
        Called only while entry is locked and there are no owned positions.
        Never calls scan(), order(), reconcile(), ledger.save() or mutate().
        """
        from types import SimpleNamespace
        from copy import deepcopy
        view=SimpleNamespace(strat=self.core.EMAHybridProStrategy(),active_policy=self.active_policy)
        view.strat.live_tp_profile=LIVE_TP
        for s in self.symbols:
            try:
                async with asyncio.timeout(15):
                    data=await pr.frames(self,s)
                    ticker=await self.t.ex.fetch_ticker(s)
                    q=pr.quote(ticker)
                    if q is None:
                        LOG.info('[EMA LIVE | PREVIEW] %s | QUOTE_UNAVAILABLE | ENTRY LOCKED | NO ORDER',s);continue
                    result=pr.evaluate(view,s,data,ticker,asof,deepcopy(self.data['states'].get(s,{})),True)
                    decision,votes,plans=await five_vote.poll(self,s,data,result,asof,q)
                    self.log_vote('LOCKED PREVIEW',s,asof,q,decision,votes,plans)
            except asyncio.CancelledError:raise
            except Exception as exc:LOG.warning('[EMA LIVE | PREVIEW] %s unavailable %s | NO ORDER',s,type(exc).__name__)

    async def five_preview(self,ts):
        """Once at startup outside entry window, no orders or state changes."""
        from types import SimpleNamespace
        from copy import deepcopy
        view=SimpleNamespace(strat=self.core.EMAHybridProStrategy(),active_policy=self.active_policy)
        view.strat.live_tp_profile=LIVE_TP
        for s in self.symbols:
            try:
                data=await pr.frames(self,s)
                ticker=await self.t.ex.fetch_ticker(s)
                pair=pr.evaluate(view,s,data,ticker,ts,deepcopy(self.data['states'].get(s,{})),True)
                decision,votes,plans=await five_vote.poll(self,s,data,pair,ts,pr.quote(ticker))
                self.log_vote('PREVIEW ONLY',s,ts,pr.quote(ticker),decision,votes,plans)
            except Exception as exc:
                LOG.warning('[FIVE PREVIEW] %s unavailable %s',s,type(exc).__name__)

    async def scan(self, s, snap):
        gold=s==live_xau.SYMBOL
        if gold and not (getattr(self,'pilot',False) and live_xau.xau_pilot_enabled(self.t.env)):return
        if getattr(self,'pilot',False):
            if not pilot_can_open(self.data,self.t.env,s):
                return
        if s in self.data['positions'] or len(self.data['positions'])>=4: return
        if pr.root(s) in ('CL','XAU') and not fx_entry_session(preopen_hours=0).entries_allowed: return
        st=self.data['states'].setdefault(s,{})
        now=int(time.time()); asof=now//900*900
        if now-asof>120 or st.get('scan',0)>=asof or now-st.get('last_exit',0)<1800: return
        data=await pr.frames(self,s); ticker=await self.t.ex.fetch_ticker(s); q=pr.quote(ticker)
        if not q:return
        result=pr.evaluate(self,s,data,ticker,asof,st,True)
        st['scan']=asof; self.t.ledger.save()
        try:
            d,ballots,plans=await five_vote.poll(self,s,data,result,asof,q)
        except Exception:
            LOG.exception('[FIVE] %s entry unavailable',s)
            return
        if gold:
            # Preserve gold news controls independently of strategy selection.
            now_utc=pd.Timestamp.now(tz='UTC')
            cal=live_xau.calendar(self)
            cal.refresh(now_utc)
            if not cal.known(now_utc) or cal.blackout(now_utc):
                reason='USD_NEWS_BLACKOUT' if cal.known(now_utc) else 'NEWS_CALENDAR_UNAVAILABLE'
                LOG.info('[FIVE XAU] entry veto %s',reason)
                d=five_vote.Decision('WAIT',reason)
        if plans:self.vote_chart(s,data,ballots,plans,result,d,asof)
        self.log_vote('SCAN',s,asof,q,d,ballots,plans)
        if d.action!='ENTER':return
        self.scan_stage='ENTRY_SIGNAL'
        def block(reason):
            LOG.info('[LIVE ENTRY BLOCK] %s | %s | %s | %s',s,d.selected,self.scan_stage,reason)
            self.alert(f'🟠 ENTRY BLOCK · {s} · {d.selected}\n{reason} · no order sent')
        if d.side not in (-1,1):return block('INVALID_SIDE')
        side='long' if d.side==1 else 'short'; entry=q[2] if side=='long' else q[1]
        if d.selected=='TH_V22':
            h=result.hunter_signal
            if not h or not h.levels or h.action!='ENTER' or h.side.lower()!=side or not result.votes[1].ready or h.diagnostics.get('quality_score',0)<80:return block("TH_SIGNAL_INVALID")
            risk=abs(h.levels.entry_reference-h.levels.stop);sl,_,_=pr.plan(entry,risk,side);atr=None
        elif d.selected=='EMA_V31B':
            n=result.native_signal;ns=result.native_status or {}
            if not n or not result.votes[0].ready or ns.get('score',0)<75 or not ns.get('event') or n.side.value.lower()!=side:return block("EMA_SIGNAL_INVALID")
            if pr.is_selective(self) and (result.votes[1].bias!=d.side or not result.votes[1].strong):return block("SELECTIVE_CONTEXT")
            sl=float(n.stop_loss);atr=float(n.atr15)
            if not risk_ok(entry,sl,atr,side):return block("EMA_STOP_RANGE")
            risk=abs(entry-sl)
        elif d.selected in ('FIB','REGIME','SMC'):
            sl=d.stop
            risk=abs(entry-sl)
            atr=None
        else:return block("UNKNOWN_ENGINE")
        self.scan_stage='ENTRY_PRECISION'
        try:
            sl=self.price(s,sl)
            qty=self.amount(s,lr.desired_qty(entry,sl,side,q[1],q[2])); trim=self.amount(s,qty*TP1_SHARE)
            if lr.estimate(qty,entry,sl,side,q[1],q[2])>lr.TARGET:
                return block('RISK_TARGET')
            if self.amount(s,qty-trim)!=qty-trim or trim>=qty:
                return block('TP_SPLIT_PRECISION')
        except EntryConstraint as exc:
            return block(str(exc))
        rr,quality=execution_quality(ticker,entry,float(sl),side,FEE,float(trim/qty),TP2_R)
        if quality!='PASS':
            return block(f'{quality} netRR={live_log.num(rr,3)}')
        self.scan_stage='ENTRY_ACCOUNT_PREFLIGHT'
        fresh=await self.t.snapshot();self.reconcile(fresh)
        if s in self.data['positions'] or len(self.data['positions'])>=4:return block("POSITION_LIMIT")
        if getattr(self,'pilot',False) and not pilot_can_open(self.data,self.t.env,s):return block("PILOT_LOCK")
        available=fresh['balance'].get('cross_available')
        if available is None:return block('CROSS_MARGIN_UNKNOWN')
        if available<Decimal('21'):return block('CROSS_MARGIN_BELOW_21_USDT')
        permissions=await self.t.permissions()
        if not permissions['order_write'] or not permissions['position_write'] or permissions['withdrawal_write']:
            return block('API permissions not safe for trading')
        market=self.market(s)['id'];self.t.check_account(await self.t.account(market))
        if gold and not await live_xau.market_allowed(self,qty,entry,sl):return block("CONTRACT_BLOCK")
        quote=pr.quote(await self.t.ex.fetch_ticker(s))
        if not quote:return block("QUOTE_UNAVAILABLE")
        live_entry=quote[2] if side=='long' else quote[1]
        self.scan_stage='ENTRY_REQUOTE'
        if time.time()-asof>120:return block('SIGNAL_EXPIRED')
        drift=abs(live_entry-entry)/risk
        if drift>.05:return block(f'PRICE_DRIFT {drift:.4f}R > 0.05R')
        if atr is not None and not risk_ok(live_entry,float(sl),atr,side):
            return block('EMA_STOP_AFTER_REQUOTE')
        try:
            new_qty,new_trim=resize_entry(self,s,qty,sl,side,quote)
        except (ValueError,ArithmeticError) as exc:
            return block(str(exc) if isinstance(exc,EntryConstraint) else 'INVALID_REQUOTE_GEOMETRY')
        if new_qty<qty:
            LOG.info('[LIVE RESIZE] %s qty %s -> %s | target $%s | unchanged SL %s',s,qty,new_qty,lr.TARGET,sl)
            qty,trim=new_qty,new_trim
            if gold and not await live_xau.market_allowed(self,qty,live_entry,sl):
                return block('RESIZED_CONTRACT_BLOCK')
        if not lr.entry_ok(qty,live_entry,sl,side,quote[1],quote[2],available,limit=lr.TARGET):
            return block('RISK_OR_MARGIN_AFTER_REQUOTE')
        # Recheck the existing execution-quality gate against the fresh quote.
        rr,quality=execution_quality(dict(bid=quote[1],ask=quote[2],last=quote[0]),live_entry,float(sl),side,FEE,float(trim/qty),TP2_R)
        if quality!='PASS':
            return block(f'{quality} netRR={live_log.num(rr,3)}')
        planned_risk=lr.estimate(qty,live_entry,sl,side,quote[1],quote[2])
        LOG.info('[LIVE RISK] %s | planned=%s target=%s cap=%s qty=%s',s,planned_risk,lr.TARGET,lr.HARD_CAP,qty)
        if gold:
            check=pd.Timestamp.now(tz='UTC')
            if not cal.known(check) or cal.blackout(check):return block("NEWS_OR_CALENDAR")
        if time.time()-asof>120:return block('SIGNAL_EXPIRED')
        self.scan_stage='ENTRY_ORDER'
        filled,fill,oid=await self.t.order(market,side,'open',qty,new_client_oid(),str(sl))
        # Preserve actual exchange preset stop, never widen a live stop after fill.
        actual_risk=(fill-sl) if side=='long' else (sl-fill)
        geometry_ok=actual_risk>0 and (atr is None or risk_ok(float(fill),float(sl),atr,side))
        if (not geometry_ok and actual_risk>0 and atr is not None
                and self.t.confirmed_fill_metadata().get('entry_source')=='BITGET_FILL_HISTORY'
                and risk_ok(float(live_entry),float(sl),atr,side) and small_drift(live_entry,fill,sl)):
            geometry_ok=True
            LOG.info('[EMA FILL] %s small verified price drift accepted',s)
        fill_risk=lr.estimate(filled,fill,sl,side,quote[1],quote[2]) if actual_risk>0 else None
        cap_breach=fill_risk is None or fill_risk>lr.HARD_CAP
        try:_,tp1,tp2=pr.plan(float(fill),float(actual_risk),side,TP2_R)
        except ValueError:geometry_ok=False;tp1=tp2=0
        if not geometry_ok and not getattr(self,'pilot',False):
            raise ValueError('unacceptable fill; exchange stop retained; manual review')
        p=dict(tp1_share=str(TP1_SHARE),tp2_r=TP2_R,entry_quote=str(live_entry),entry_bid=str(quote[1]),entry_ask=str(quote[2]),planned_risk_usdt=str(planned_risk),fill_risk_usdt=str(fill_risk) if fill_risk is not None else None,entry_fill_metadata=self.t.confirmed_fill_metadata(),market=market,side=side,qty=str(filled),initial_qty=str(filled),entry=str(fill),sl=str(sl),risk=str(actual_risk),tp1=tp1,tp2=tp2,trimmed=False,engine=d.selected,strategy_version='FIVE_V1',entry_votes=ballots,entry_order=oid,opened_at=now,exit_orders=[])
        try:
            self._chart_frames=getattr(self,'_chart_frames',{})
            self._chart_frames[s]=(data[0].tail(250).copy(),'15m')
        except Exception:pass
        after=await self.t.snapshot()
        row=self.positions(after).get((market,side))
        if row is None:raise ValueError('fill/position mismatch')
        self.check_leg(row,p)
        if str(row.get('cTime','')).isdigit():p['exchange_open_ms']=int(row['cTime'])
        if getattr(self,'pilot',False):
            # Exchange plan propagation may lag the position fill. Do not release
            # the pending entry until the exact owned position is seen.
            stop_ok=False
            for attempt in range(3):
                try:
                    self.stop(after,p)
                    LOG.info('[SL CHECK] %s verified pending | trigger=%s qty=%s attempt=%d',market,sl,filled,attempt+1)
                    stop_ok=True
                    break
                except (ValueError,KeyError,TypeError,ArithmeticError) as exc:
                    rows=[x for x in after.get('protection',[]) if x.get('symbol')==market]
                    keys=('planType','planStatus','posSide','holdSide','tradeSide','size','marginCoin',
                          'orderType','executePrice','triggerType','triggerPrice','stopLossTriggerPrice')
                    LOG.warning('[SL CHECK] %s attempt=%d/3 expected=%s %s qty=%s reason=%s pending=%d fields=%s',
                                market,attempt+1,side,sl,filled,str(exc)[:100],len(rows),
                                [{k:str(x.get(k))[:24] for k in keys} for x in rows[:3]])
                    if attempt<2:
                        await asyncio.sleep(1)
                        after=await self.t.snapshot()
                        row=self.positions(after).get((market,side))
                        if row is None:raise ValueError('position vanished before stop verification')
                        self.check_leg(row,p)
            if not stop_ok or cap_breach or not geometry_ok:
                reason='RISK_CAP_AFTER_FILL' if cap_breach else ('INVALID_FILL_GEOMETRY' if not geometry_ok else 'SL_NOT_VERIFIED')
                p['emergency_exit']=True;p['emergency_reason']=reason
                self.data['pilot_halted']=True
                self.data['positions'][s]=p
                self.t.commit()
                LOG.error('[LIVE PILOT] %s | fill_risk=%s | attempting owned-leg emergency exit',reason,fill_risk)
                self.alert(f'⚠️ EMA HYBRID — {s} {reason}; attempting emergency exit')
                self.vote_chart(s,data,ballots,plans,result,d,asof,p)
                await self.emergency_close(s,p)
                return
        else:
            self.stop(after,p)
            if cap_breach:raise ValueError('fill risk above cap; native stop retained; manual review')
        self.data['positions'][s]=p
        if d.selected=='TH_V22':st.setdefault('hunter',{})['last_entry_ts']=h.ts
        elif d.selected=='EMA_V31B':st.setdefault('v31b',{})['consumed_event']=ns['event']
        self.t.commit();LOG.info('[LIVE FILLED] %s %s actual qty=%s entry=%s SL=%s',s,side,filled,fill,sl)
        self.vote_chart(s,data,ballots,plans,result,d,asof,p)

    async def finish_lock(self,s,p,snap):
        """Resume only a known TP1 fill. Never cancel an existing stop."""
        old=self.stop(snap,p,allow_old_size=p.get('pretrim_qty'))
        d=1 if p['side']=='long' else -1
        lock=self.price(s,positive(p['entry'])+d*Decimal('.15')*positive(p['risk']))
        if d*(lock-positive(p['sl']))<=0:
            raise ValueError('lock would not tighten stop')
        args=dict(symbol=p['market'],productType=PRODUCT,marginCoin='USDT',orderId=old['orderId'],
                  triggerPrice=str(lock),triggerType=old['triggerType'],executePrice='0',
                  size='' if old['planType']=='pos_loss' else p['qty'])
        await self.t.mutate('privateMixPostV2MixOrderModifyTpslOrder',args,
                          dict(kind='lock',symbol=s,target=str(lock),stop_id=old['orderId']))
        self.confirm_lock(await self.t.snapshot())

    def confirm_lock(self,snap):
        """Read-only reconciliation of ambiguous modify response after restart.
        No resubmission if the exchange does not prove the expected outcome.
        """
        pending=self.data['pending']
        if not pending or pending.get('kind')!='lock':
            raise RuntimeError('no recoverable lock intent')
        p=self.data['positions'].get(pending.get('symbol'))
        if not p or not p.get('needs_lock'):
            raise RuntimeError('no matching TP1 state')
        row=self.positions(snap).get((p['market'],p['side']))
        if row is None:
            raise RuntimeError('position flat during lock; manual review')
        self.check_leg(row,p)
        stop=self.stop(snap,p,target=pending['target'])
        if stop['orderId']!=pending['stop_id']:
            raise ValueError('lock order id mismatch')
        p['sl']=pending['target'];p['needs_lock']=False
        p.pop('pretrim_qty',None)
        self.t.commit()
        LOG.info('[LIVE TP1] %s BE lock exchange verified=%s',pending['symbol'],p['sl'])
        self.alert(f'🎯 EMA HYBRID — TP1 locked\n{pending["symbol"]} | Remaining {p["qty"]} | SL {p["sl"]} (verified)')

    async def emergency_close(self,s,p):
        # One close attempt only, and only after exact owned leg confirmation
        # from a fresh signed snapshot. A timeout retains the close intent.
        if not getattr(self,'pilot',False) or not p.get('emergency_exit'):
            raise RuntimeError('emergency path restricted to pilot')
        fresh=await self.t.snapshot()
        legs=self.positions(fresh);row=legs.get((p['market'],p['side']))
        if row is None:
            self.reconcile(fresh)
            return
        self.check_leg(row,p)
        # With two slots, another *verified owned* leg is permissible; foreign
        # exposure or unexpected orders still halt the emergency mutation.
        try:self.reconcile(fresh)
        except (ValueError,KeyError,TypeError) as exc:
            raise RuntimeError('foreign exposure or orders during emergency') from exc
        if s not in self.data['positions']:return
        actual,fill,oid=await self.t.order(p['market'],p['side'],'close',
                    positive(p['qty']),new_client_oid())
        if actual!=positive(p['qty']):raise ValueError('emergency close fill mismatch')
        after=await self.t.snapshot()
        if self.positions(after).get((p['market'],p['side'])) is not None:
            raise ValueError('emergency close not flat')
        p['exit_orders'].append(dict(id=oid,qty=str(actual),price=str(fill),
                                     **self.t.confirmed_fill_metadata()))
        self.data['closed'].append(dict(p,closed_at=int(time.time()),
                                     reason=('RISK_CAP_EMERGENCY_EXIT' if p.get('emergency_reason')=='RISK_CAP_AFTER_FILL' else 'UNVERIFIED_SL_EMERGENCY_EXIT'),net_pnl=None))
        del self.data['positions'][s]
        self.data['states'].setdefault(s,{})['last_exit']=int(time.time())
        self.t.commit()
        LOG.error('[LIVE PILOT] emergency exit confirmed; new entries locked')
        self.alert(f'⚠️ EMA HYBRID — emergency exit confirmed\n{s} | New entries blocked')
        self.exit_chart(s,p,fill)

    async def manage(self,s,p,snap):
        if p.get('emergency_exit'):
            return await self.emergency_close(s,p)
        if apply_late_history(p,live_xau.xp.RR):
            if p.get('history_review_required'):
                self.data['pilot_halted']=True
                self.alert(f'⚠️ {s} Fill History mismatch. New entries paused. Check position and SL.')
            else:
                self.alert(f"Bitget Fill History verified {s} | Entry {p['entry']} | SL unchanged {p['sl']} | TP2 {p['tp2']}")
            self.t.ledger.save()
        if p.get('engine')==live_xau.ENGINE:return await live_xau.manage(self,s,p,snap)
        if p.get('needs_lock'):
            return await self.finish_lock(s,p,snap)
        ticker=await self.t.ex.fetch_ticker(s);q=pr.quote(ticker)
        if not q:return
        d=1 if p['side']=='long' else -1;px=q[1] if d==1 else q[2]
        qty=positive(p['qty']); hit2=d*(px-p['tp2'])>=0
        hit1=not p['trimmed'] and d*(px-p['tp1'])>=0
        reason='TP2'
        if not hit1 and not hit2:
            if p.get('strategy_version')!='FIVE_V1':return
            now=int(time.time())
            ts=now//900*900
            if now-ts>120 or ts<=max(p['opened_at'],p.get('health_ts',0)):return
            p['health_ts']=ts
            try:
                data=await pr.frames(self,s)
                pair=pr.evaluate(self,s,data,ticker,ts,self.data['states'].get(s,{}),True)
                decision,votes,plans=await five_vote.poll(self,s,data,pair,ts,q,d)
            except Exception:
                LOG.exception('[FIVE HEALTH] %s unavailable; keep native protection',s)
                return
            p['health_votes']=votes
            p['health_action']=decision.action
            self.t.ledger.save()
            self.log_vote('HEALTH VOTE',s,ts,q,decision,votes,plans)
            if decision.action!='EXIT' or time.time()-ts>120:return
            reason='HEALTH_EXIT'
        trim=self.amount(s,qty*Decimal(p.get('tp1_share','0.70'))) if hit1 else qty
        if hit1 and (trim>=qty or self.amount(s,qty-trim)!=qty-trim):
            raise ValueError('invalid TP1 runner quantity')
        # GET immediately before close; do not send on stale snapshot.
        fresh=await self.t.snapshot();self.reconcile(fresh)
        if self.data['positions'].get(s) is not p or positive(p['qty'])!=qty:return
        actual,fill,oid=await self.t.order(p['market'],p['side'],'close',trim,new_client_oid())
        if actual!=trim:raise ValueError('close fill mismatch')
        p['exit_orders'].append(dict(id=oid,qty=str(actual),price=str(fill),
                                     **self.t.confirmed_fill_metadata()))
        remaining=qty-actual
        after=await self.t.snapshot();row=self.positions(after).get((p['market'],p['side']))
        if remaining==0:
            if row is not None:raise ValueError('close reconciliation failed')
            self.data['closed'].append(dict(p,closed_at=int(time.time()),reason=reason,net_pnl=None))
            del self.data['positions'][s];self.data['states'].setdefault(s,{})['last_exit']=int(time.time())
            self.t.commit();self.alert(f'EMA HYBRID — {reason} closed\n{s} | Qty {actual} | Fill {fill}\nNet PnL pending reconciliation');return
        if row is None or positive(row['total'])!=remaining:raise ValueError('partial reconciliation failed')
        p['qty']=str(remaining);p['trimmed']=True;p['needs_lock']=True;p['pretrim_qty']=str(qty)
        self.check_leg(row,p)
        # Some Bitget plans preserve the pre-trim size until modified. Require
        # the exact original protective trigger; only resize/tighten that plan.
        self.stop(after,p,allow_old_size=qty)
        self.t.commit()
        await self.finish_lock(s,p,after)


async def run(core):
    ledger=None;t=None;tg=None;preview_task=None;preview_bucket=None
    try:
        demo=demo_requested()
        ledger=Ledger(os.environ.get('STATE_DIR','state'),demo=demo)
        t=(DemoTransport if demo else Transport).connect(ledger)
        # A restart must not lose a pending mutation. Require an actual mounted
        # Railway volume, not merely an ephemeral /data directory.
        mount=os.getenv('RAILWAY_VOLUME_MOUNT_PATH','')
        state=Path(os.environ.get('STATE_DIR','state')).resolve()
        persistent=bool(mount and Path(mount).is_mount() and state.is_relative_to(Path(mount).resolve()))
        is_armed=(t.can_mutate() if demo else armed()) and persistent
        if armed() and not persistent:
            LOG.warning('[EMA BITGET] arming blocked: persistent Railway volume not verified')
        pilot=pilot_requested() and not demo
        mode=('DEMO VALIDATION ONLY' if is_armed else 'DEMO GET ONLY') if demo else (
            ('LIVE PILOT ARMED | '+','.join(s.split('/')[0] for s in pilot_symbols())+' | one attempt per asset | max '+str(pilot_slots(t.env))+' open | Cross | Risk $3/$5' if pilot else 'LIVE ARMED EXPERIMENTAL')
            if is_armed else 'LIVE STANDBY GET ONLY')
        LOG.info('[EMA SYSTEM] V5.1 · Bitget · %s',mode)
        if not demo and not is_armed and persistent and sync_requested():
            await run_sync(t,LOG)
        tg=LiveTelegram(ledger,mode,exchange=t.ex);tg.start()
        runner=None
        runtime_config='NOT_REQUESTED'
        if is_armed or pilot:
            try:
                candidate=Runner(t,core)
                await t.ex.load_markets()
                for symbol in candidate.symbols:candidate.market(symbol)
                runtime_config='PASS'
                try:
                    async with asyncio.timeout(5):
                        parse_response(await t.ex.privateMixGetV2MixOrderFills(dict(productType=PRODUCT,limit='1')),'fillList')
                    LOG.info('[EMA ENTRY FILL HISTORY] signed GET probe PASS (read only)')
                except Exception as exc:LOG.warning('[EMA ENTRY FILL HISTORY] signed GET probe unavailable | %s',type(exc).__name__)
                LOG.info('[EMA SYSTEM] V5.1 · CONFIG PASS · %s  │  '
                         'Risk $%s / cap $%s · Cross 20x · margin ≤ $20 · max %s  │  '
                         'Cost ≤ %sR · net RR ≥ %s · TP1 1.22R (60%%) · TP2 %sR (40%%) · BE +0.15R  │  '
                         'Scan & vote 15M · health snapshot 5M · system 30M or change  │  '
                         'TH 15M/1H (CL 30M/2H) · EMA/Regime/Fib 15M/1H · SMC 5M/15M/1H/4H',
                         ' '.join(pr.root(s) for s in candidate.symbols),lr.TARGET,lr.HARD_CAP,
                         pilot_slots(t.env) if pilot else 4,LIVE_COST_CAP,LIVE_MIN_NET_RR,TP2_R)
                if is_armed:
                    runner=candidate
                    runner.telegram=tg
            except Exception as exc:
                runtime_config=str(exc) if isinstance(exc,StartupBlock) else type(exc).__name__
                LOG.error('[EMA LIVE RUNTIME] config=BLOCK | %s | no new orders',runtime_config)
                if is_armed:
                    tg.mode='LIVE STARTUP BLOCKED'
                    tg.error(runtime_config)
        last_audit = 0.0
        readiness = {}
        emergency_audited = False
        while True:
            try:
                async with asyncio.timeout(90):
                    snap=await t.snapshot()
                    LOG.info('[EMA SYSTEM 30M] Bitget GET OK · %s | funded=%s · positions=%d · orders=%d · plans=%d · pending=%s',
                        ('DEMO' if demo else ('PILOT' if pilot else 'ARMED')) if is_armed else 'STANDBY',snap['balance']['funded'],len(snap['positions']),len(snap['orders']),
                        sum(len(snap[k]) for k in ('trigger','trailing','protection')),bool(ledger.data['pending']))
                    tg.update(snap)
                    if not emergency_audited and ledger.data.get('pilot_halted') and not snap['positions'] and not snap['orders'] and ledger.data['pending'] is None:
                        emergency_audited=True
                        from live_emergency_audit import audit_closed_emergency
                        try:await audit_closed_emergency(ledger.data,t.ex)
                        except Exception as exc:LOG.warning('[EMA EMERGENCY AUDIT] unavailable %s',type(exc).__name__)
                    if time.monotonic()-last_audit >= 300 or last_audit == 0:
                        readiness=await audit(t,snap,persistent,dict(os.environ,SYMBOLS=','.join(pilot_symbols())) if pilot else os.environ)
                        log_report(LOG,readiness)
                        readiness['runtime_config']=runtime_config
                        readiness['xau_probe']=await audit_xau(t,LOG)
                        tg.update(snap,readiness)
                        last_audit=time.monotonic()
                    if runner:
                        if pilot and ledger.data.get('pilot_halted') and not ledger.data['positions']:
                            from bitget_live import review_xau_exit, review_sol_exit
                            if await review_sol_exit(t,snap,readiness):
                                await asyncio.sleep(20)
                                continue
                            if await review_xau_exit(t,snap,readiness):
                                tg.notify('EMA Hybrid — XAU exit verified. Fresh setups only.')
                                await asyncio.sleep(20)
                                continue
                        if ledger.data['pending'] is not None:
                            if ledger.data['pending'].get('kind')=='lock':
                                runner.confirm_lock(snap)
                            elif pilot and await reconcile_rejected(t,snap):
                                tg.notify('EMA HYBRID — rejected SOL entry reconciled; no fills/orders found. Fresh setup only; old order not replayed.')
                                # Do not evaluate any entry in this recovery cycle.
                                await asyncio.sleep(20)
                                continue
                            else:raise RuntimeError('unresolved intent')
                        if pilot and not getattr(runner,'eligibility_logged',False):
                            LOG.info('[EMA PILOT] eligible before signal/session checks: %s',
                                     ','.join(s.split('/')[0] for s in runner.symbols if pilot_can_open(ledger.data,t.env,s)) or 'none')
                            available=snap['balance'].get('cross_available')
                            LOG.info('[EMA ENTRY CHECK] cross margin %s | target $%s | requote resize enabled',
                                     'UNKNOWN' if available is None else ('PASS' if available>=Decimal('21') else 'BELOW_21_USDT'),lr.TARGET)
                            runner.eligibility_logged=True
                            now=int(time.time())
                            if 120<now%900<800 and not snap['positions'] and not ledger.data['positions'] and ledger.data['pending'] is None:
                                preview_task=asyncio.create_task(runner.five_preview(now//900*900))
                        runner.reconcile(snap)
                        runner.position_health_log(snap)
                        if pilot and not ledger.data['positions'] and not any(pilot_can_open(ledger.data,t.env,s) for s in runner.symbols):
                            LOG.info('[LIVE PILOT] no remaining eligible attempts; new entries locked; manual review required')
                            # A separate read-only task, once per closed 15m boundary.
                            # No extra monitor task while a position or pending intent exists.
                            bucket=int(time.time())//900
                            if ledger.data.get('pilot_halted') and ledger.data['pending'] is None and (preview_task is None or preview_task.done()) and preview_bucket!=bucket:
                                preview_bucket=bucket
                                preview_task=asyncio.create_task(runner.locked_scan_preview(bucket*900))
                        for s in list(ledger.data['positions']):
                            fresh=await t.snapshot();runner.reconcile(fresh)
                            p=ledger.data['positions'].get(s)
                            if p:await runner.manage(s,p,fresh)
                        for s in runner.symbols:
                            if pilot and (not readiness.get('readiness_ok') or (s==live_xau.SYMBOL and not readiness.get('xau_probe',{}).get('ready'))):
                                break
                            if ledger.data['pending'] is not None:break
                            runner.scan_stage='SCAN'
                            try:await runner.scan(s,snap)
                            except Exception as exc:
                                LOG.warning('[LIVE SCAN ERROR] symbol=%s stage=%s type=%s api_code=%s pending=%s',s,runner.scan_stage,type(exc).__name__,exchange_error_code(exc),bool(ledger.data['pending']))
                                raise
            except asyncio.CancelledError:raise
            except Exception as exc:
                LOG.warning('[EMA BITGET] HALT cycle | %s | pending_intent=%s; no blind retry',type(exc).__name__,bool(ledger.data['pending']))
                tg.error(type(exc).__name__)
            await asyncio.sleep(20 if is_armed else 60)
    except asyncio.CancelledError:raise
    except Exception as exc:
        code=str(exc) if isinstance(exc,StartupBlock) else type(exc).__name__
        LOG.error('[EMA BITGET] startup blocked: %s; no orders sent',code)
        if tg:
            tg.mode='LIVE STARTUP BLOCKED'
            tg.error(code)
        while True:await asyncio.sleep(60)
    finally:
        if preview_task is not None:
            preview_task.cancel();await asyncio.gather(preview_task,return_exceptions=True)
        if tg:await tg.close()
        if t:await t.ex.close()
        if ledger:ledger.close()
