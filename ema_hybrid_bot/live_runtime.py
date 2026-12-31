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

from bitget_live import Ledger, Transport, DemoTransport, demo_requested, pilot_requested, pilot_symbols, pilot_can_open, pilot_slots, armed, positive, PRODUCT, new_client_oid, exchange_error_code
from live_readiness import audit, log_report, configured_symbols, audit_xau
from live_protection import stop_for, plan_side, STOP_TYPES
from live_leverage_sync import requested as sync_requested, run_sync
from live_telegram import LiveTelegram
import live_xau
import five_vote
import live_log
import live_risk as lr
import live_single_tp as single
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

def resize_entry(bot,s,qty,sl,side,quote,*,single_tp=False):
    # Never exceed the original size or change the stop to accommodate a fresh quote.
    _,bid,ask=quote
    px=ask if side=='long' else bid
    ceiling=lr.desired_qty(px,sl,side,bid,ask)
    if qty>ceiling:
        qty=bot.amount(s,ceiling)
    trim=qty if single_tp else bot.amount(s,qty*TP1_SHARE)
    if not single_tp and (not 0<trim<qty or bot.amount(s,qty-trim)!=qty-trim):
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

    def check_protection(self,s,p,snap):
        try:
            self.stop(snap,p,allow_old_size=p.get('pretrim_qty') if p.get('needs_lock') else None)
        except (ValueError,KeyError,TypeError,ArithmeticError):
            if p.get('strategy_version')!='FIVE_V1':raise
            if not p.get('sl_unverified'):
                p['sl_unverified']=True
                self.t.ledger.save()
                self.alert(f"⚠️ {s} ตรวจสอบ SL บน Bitget ทันที · ยืนยันไม่ได้ · เฝ้าราคา {p['sl']} สำรอง")
            return False
        if p.pop('sl_unverified',False):
            self.t.ledger.save()
            self.alert(f"{s} SL verified again")
        return True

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
                self.data['closed'].append(dict(p,closed_at=int(time.time()),reason='EXCHANGE_FLAT',net_pnl=None,
                                                exit_context={'reason':'EXCHANGE_FLAT','source':'EXCHANGE_POSITION_SNAPSHOT','active_sl':p.get('sl')}))
                del self.data['positions'][s]
                self.data['states'].setdefault(s,{})['last_exit']=int(time.time())
                self.t.ledger.save()
                self.alert(f'🔴 EMA HYBRID — exchange position flat\n{s} {p["side"].upper()}\nExit reason and net PnL pending exchange history')
                continue
            self.check_leg(row,p)
            self.check_protection(s,p,snap)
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
                LOG.info('[EMA HEALTH 5M] %s · %s %s · %s  │  Mark %s · Entry %s (%s) · Qty %s · uPnL %s USDT  │  SL %s %s · %s  │  Risk proximity %s/100 %s · SL buffer %sR · snapshot only',
                         live_log.position_health_badge(label,sl_state),s,p['side'].upper(),p.get('engine','N/A'),fmt(mark),entry_report,entry_source,fmt(row.get('total')),fmt(pnl),fmt(p.get('sl')),sl_state,
                         (f"TP {fmt(p.get('tp2'))} · 100%" if p.get('single_tp') else f"TP1 {fmt(p.get('tp1'))} · TP2 {fmt(p.get('tp2'))}"),fmt(score),label,fmt(buffer))
            except Exception as exc:LOG.warning('[EMA LIVE | HEALTH 5M] %s unavailable %s',s,type(exc).__name__)

    def log_vote(self,kind,s,ts,q,decision,votes,plans):
        try:LOG.info('%s',live_log.scan(kind,s,ts,q,decision,votes,plans))
        except Exception as exc:LOG.warning('[EMA LOG] %s %s %s %s',s,kind,decision.action,type(exc).__name__)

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
            atr=None
        elif d.selected=='EMA_V31B':
            n=result.native_signal;ns=result.native_status or {}
            if not n or not result.votes[0].ready or ns.get('score',0)<75 or not ns.get('event') or n.side.value.lower()!=side:return block("EMA_SIGNAL_INVALID")
            if pr.is_selective(self) and (result.votes[1].bias!=d.side or not result.votes[1].strong):return block("SELECTIVE_CONTEXT")
            atr=float(n.atr15)
        elif d.selected in ('FIB','REGIME','SMC'):
            atr=None
        else:return block("UNKNOWN_ENGINE")
        meta=getattr(plans,'single_plans',{}).get(d.selected)
        if not meta:return block('SINGLE_PLAN_MISSING')
        sl=d.stop
        risk=abs(entry-sl)
        self.scan_stage='ENTRY_PRECISION'
        try:
            sl=self.price(s,sl)
            qty=self.amount(s,lr.desired_qty(entry,sl,side,q[1],q[2]))
            if lr.estimate(qty,entry,sl,side,q[1],q[2])>lr.TARGET:
                return block('RISK_TARGET')
        except EntryConstraint as exc:
            return block(str(exc))
        tp_r,rr,quality=single.choose_target(q,entry,float(sl),side,meta)
        if quality!='PASS':
            return block(f'{quality} netRR={live_log.num(rr,3)}')
        self.scan_stage='ENTRY_ACCOUNT_PREFLIGHT'
        fresh=await self.t.snapshot();self.reconcile(fresh)
        if s in self.data['positions'] or len(self.data['positions'])>=4:return block("POSITION_LIMIT")
        if getattr(self,'pilot',False) and not pilot_can_open(self.data,self.t.env,s):return block("CURRENT_EXPOSURE")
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
            new_qty,_=resize_entry(self,s,qty,sl,side,quote,single_tp=True)
        except (ValueError,ArithmeticError) as exc:
            return block(str(exc) if isinstance(exc,EntryConstraint) else 'INVALID_REQUOTE_GEOMETRY')
        if new_qty<qty:
            LOG.info('[LIVE RESIZE] %s qty %s -> %s | target $%s | unchanged SL %s',s,qty,new_qty,lr.TARGET,sl)
            qty=new_qty
            if gold and not await live_xau.market_allowed(self,qty,live_entry,sl):
                return block('RESIZED_CONTRACT_BLOCK')
        if not lr.entry_ok(qty,live_entry,sl,side,quote[1],quote[2],available,limit=lr.TARGET):
            return block('RISK_OR_MARGIN_AFTER_REQUOTE')
        # Recheck the existing execution-quality gate against the fresh quote.
        rr,quality=single.check_target(quote,live_entry,float(sl),side,meta,tp_r)
        if quality!='PASS':
            return block(f'{quality} netRR={live_log.num(rr,3)}')
        meta=dict(meta,tp_r=tp_r,net_rr=rr)
        planned_risk=lr.estimate(qty,live_entry,sl,side,quote[1],quote[2])
        LOG.info('[LIVE RISK] %s | planned=%s target=%s cap=%s qty=%s | single TP %.2fR | net RR %.3f | SL anchor %s + 0.20 ATR (%s)',s,planned_risk,lr.TARGET,lr.HARD_CAP,qty,tp_r,rr,live_log.num(meta['anchor'],4),meta['tf'])
        if gold:
            check=pd.Timestamp.now(tz='UTC')
            if not cal.known(check) or cal.blackout(check):return block("NEWS_OR_CALENDAR")
        if time.time()-asof>120:return block('SIGNAL_EXPIRED')
        self.scan_stage='ENTRY_ORDER'
        from trade_journal import entry_snapshot
        entry_context=entry_snapshot(d,ballots,plans,asof,q,data,rr=rr,quality=quality,
                                     live_quote=quote,qty=qty,sl=sl,planned_risk=planned_risk,fee=FEE,tp_r=tp_r,sl_plan=meta)
        filled,fill,oid=await self.t.order(market,side,'open',qty,new_client_oid(),str(sl))
        # Preserve actual exchange preset stop, never widen a live stop after fill.
        actual_risk=(fill-sl) if side=='long' else (sl-fill)
        geometry_ok=actual_risk>0 and single.validate_stop(fill,sl,side,meta)
        if (not geometry_ok and actual_risk>0 and atr is not None
                and self.t.confirmed_fill_metadata().get('entry_source')=='BITGET_FILL_HISTORY'
                and risk_ok(float(live_entry),float(sl),atr,side) and small_drift(live_entry,fill,sl)):
            geometry_ok=True
            LOG.info('[EMA FILL] %s small verified price drift accepted',s)
        fill_risk=lr.estimate(filled,fill,sl,side,quote[1],quote[2]) if actual_risk>0 else None
        cap_breach=fill_risk is None or fill_risk>lr.HARD_CAP
        try:tp1,tp2=0.,single.fill_target(fill,sl,side,tp_r)
        except ValueError:geometry_ok=False;tp1=tp2=0
        if not geometry_ok and not getattr(self,'pilot',False):
            raise ValueError('unacceptable fill; exchange stop retained; manual review')
        p=dict(single_tp=True,tp_profile='ADAPTIVE_SINGLE_1.15_1.35',sl_plan=meta,tp1_share='0',tp2_r=tp_r,entry_quote=str(live_entry),entry_bid=str(quote[1]),entry_ask=str(quote[2]),planned_risk_usdt=str(planned_risk),fill_risk_usdt=str(fill_risk) if fill_risk is not None else None,entry_fill_metadata=self.t.confirmed_fill_metadata(),market=market,side=side,qty=str(filled),initial_qty=str(filled),entry=str(fill),sl=str(sl),risk=str(actual_risk),tp1=tp1,tp2=tp2,trimmed=False,engine=d.selected,strategy_version='FIVE_V1',entry_votes=ballots,entry_order=oid,opened_at=int(time.time()),fixed_targets=True,exit_orders=[])
        from council_policy import VERSION as council_version
        from engine_v52 import VERSIONS as engine_versions
        p.update(initial_sl=str(sl),initial_tp1=tp1,initial_tp2=tp2,entry_policy=council_version,
                 engine_version=engine_versions[d.selected])
        if entry_context:p['entry_context']=entry_context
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
                p['entry_warning']=reason
                p['sl_unverified']=not stop_ok
                LOG.warning('[ENTRY REVIEW] %s %s risk=%s SL_verified=%s | no forced close',s,reason,fill_risk,stop_ok)
                self.alert(f"⚠️ {s} {reason} · ตรวจสอบ Bitget ทันที · SL {sl} verified={stop_ok}")
        else:
            self.stop(after,p)
            if cap_breach:raise ValueError('fill risk above cap; native stop retained; manual review')
        self.data['positions'][s]=p
        if d.selected=='TH_V22':st.setdefault('hunter',{})['last_entry_ts']=h.ts
        elif d.selected=='EMA_V31B':st.setdefault('v31b',{})['consumed_event']=ns['event']
        self.t.commit();LOG.info('[LIVE FILLED] %s %s actual qty=%s entry=%s SL=%s',s,side,filled,fill,sl)
        self.vote_chart(s,data,ballots,plans,result,d,asof,p)
        if p.get('sl_unverified'):await self.manage(s,p,after)

    async def finish_lock(self,s,p,snap):
        """Resume only a known TP1 fill. Never cancel an existing stop."""
        try:old=self.stop(snap,p,allow_old_size=p.get('pretrim_qty'))
        except (ValueError,KeyError,TypeError,ArithmeticError):return False
        d=1 if p['side']=='long' else -1
        lock=self.price(s,positive(p['entry'])+d*Decimal('.15')*positive(p['risk']))
        if d*(lock-positive(p['sl']))<=0:
            raise ValueError('lock would not tighten stop')
        # A delayed BE move must not submit a stop already crossed by the market.
        ticker=await self.t.ex.fetch_ticker(s)
        raw=(ticker.get('mark') or (ticker.get('info') or {}).get('markPrice')) if old['triggerType']=='mark_price' else ticker.get('last')
        try:ref=positive(raw)
        except (ValueError,TypeError,ArithmeticError):return False
        if d*(ref-positive(p['sl']))<=0:return False
        resize_only=d*(ref-lock)<=0
        if resize_only:
            if old['planType']=='pos_loss' or positive(old['size'])==positive(p['qty']):return False
            lock=positive(p['sl'])
        args=dict(symbol=p['market'],productType=PRODUCT,marginCoin='USDT',orderId=old['orderId'],
                  triggerPrice=str(lock),triggerType=old['triggerType'],executePrice='0',
                  size='' if old['planType']=='pos_loss' else p['qty'])
        await self.t.mutate('privateMixPostV2MixOrderModifyTpslOrder',args,
                          dict(kind='lock',symbol=s,target=str(lock),stop_id=old['orderId'],resize_only=resize_only))
        self.confirm_lock(await self.t.snapshot())
        return True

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
        p['sl']=pending['target'];p['needs_lock']=bool(pending.get('resize_only'))
        p.pop('pretrim_qty',None)
        self.t.commit()
        if pending.get('resize_only'):
            LOG.info('[LIVE TP1] %s stop size reconciled; BE deferred until valid price',pending['symbol'])
            self.alert(f"{pending['symbol']} SL qty {p['qty']} verified · BE pending")
            return
        LOG.info('[LIVE TP1] %s BE lock exchange verified=%s',pending['symbol'],p['sl'])
        self.alert(f'🎯 EMA HYBRID — TP1 locked\n{pending["symbol"]} | Remaining {p["qty"]} | SL {p["sl"]} (verified)')

    def review_entry_plan(self,s,p,now):
        # Only the position manager changes targets, after checking existing exits.
        if (not p.get('fixed_targets') or p.get('trimmed') or p.get('exit_orders')
                or p.get('needs_lock') or p.get('plan_review_done')):
            return
        age=now-p['opened_at']
        if age<300 or (p.get('plan_review_5m') and age<600):
            return
        meta=p.get('entry_fill_metadata') or {}
        verified=meta.get('entry_source')=='BITGET_FILL_HISTORY'
        protected=not p.get('sl_unverified')
        changed=False
        if verified and protected:
            changed=apply_late_history(p,live_xau.xp.RR)
        if p.get('history_review_required'):
            status='MISMATCH · คงแผนเดิม ตรวจสอบ Bitget'
        elif not protected or not verified:
            status='PENDING · คงแผนเดิม'
        elif changed:
            status='UPDATED · ยืนยันราคา Fill แล้ว'
        else:
            status='VERIFIED · แผนเดิม'
        p['plan_review_5m']=True
        p['plan_review_done']=bool((verified and protected) or age>=600)
        p['plan_review_at']=now
        self.t.ledger.save()
        LOG.info('[EMA PLAN REVIEW] %s age=%ds SL_verified=%s history=%s status=%s',
                 s,age,protected,verified,status)
        if changed or not verified or not protected:
            fmt=self._display_number
            self.alert(f"EMA HYBRID · {s} · {age//60}m · {status}\n"
                       f"SL {p['sl']} ({'verified' if protected else 'unverified'}) · "
                       +(f"TP {fmt(p['tp2'])} ({p.get('tp2_r')}R) · 100%" if p.get('single_tp') else f"TP1 {fmt(p['tp1'])} · TP2 {fmt(p['tp2'])}"))

    async def manage(self,s,p,snap):
        if p.get('strategy_version')!='FIVE_V1':return
        if not p.get('fixed_targets') and apply_late_history(p,live_xau.xp.RR):
            if p.get('history_review_required'):
                self.alert(f'⚠️ {s} Fill History mismatch. Check position and SL.')
            else:
                self.alert(f"Bitget Fill History verified {s} | Entry {p['entry']} | SL unchanged {p['sl']} | TP2 {p['tp2']}")
            self.t.ledger.save()
        if p.get('needs_lock') and not p.get('sl_unverified'):
            if await self.finish_lock(s,p,snap):return
        ticker=await self.t.ex.fetch_ticker(s);q=pr.quote(ticker)
        d=1 if p['side']=='long' else -1
        qty=positive(p['qty'])
        stop_hit=p.get('sl_unverified') and d*(positive(str(q[0] if q else ticker['last']))-positive(p['sl']))<=0
        if not q and not stop_hit:return
        px=None if stop_hit else (q[1] if d==1 else q[2])
        hit2=not stop_hit and p['tp2']>0 and d*(px-p['tp2'])>=0
        hit1=not p.get('single_tp') and not stop_hit and not hit2 and not p['trimmed'] and p['tp1']>0 and d*(px-p['tp1'])>=0
        reason='SL' if stop_hit else ('TP1' if hit1 else ('TP_SINGLE' if p.get('single_tp') else 'TP2'))
        shock=None
        exit_context=None
        if not stop_hit and not hit1 and not hit2:
            now=int(time.time())
            self.review_entry_plan(s,p,now)
            ts=now//900*900
            regular=now-ts<=120 and ts>max(p['opened_at'],p.get('health_ts',0))
            m5=None
            if regular:
                p['health_ts']=ts
            else:
                ts=now//300*300
                if (ts%900==0 or now-ts>120 or ts-300<p['opened_at']
                    or ts<=p.get('shock_check_ts',0)):return
                p['shock_check_ts']=ts
                try:
                    m5=await self._frame(s,'5m',5)
                    shock=five_vote.reversal_watch(m5,ts,p['opened_at'],d)
                except Exception:
                    LOG.exception('[EMA SHOCK 5M] %s data unavailable; normal protection unchanged',s)
                    return
                if shock.state=='NONE':return
                LOG.info('[EMA SHOCK 5M] %s · %s · %s · range %.2f ATR · volume %.2fx',
                         '🔴 CONFIRMED' if shock.state=='CONFIRMED' else ('🟢 RECOVERED' if shock.state=='RECOVERED' else '🟠 WATCH'),
                         s,p['side'].upper(),shock.range_atr,shock.volume_ratio)
                if not shock.still_adverse(q):
                    if shock.state=='CONFIRMED':
                        LOG.info('[EMA SHOCK 5M] %s · quote reclaimed or spread wide · HOLD fast path',s)
                    return
            try:
                data=await pr.frames(self,s)
                pair=pr.evaluate(self,s,data,ticker,ts//900*900,self.data['states'].get(s,{}),True)
                if regular:
                    decision,votes,plans=await five_vote.poll(self,s,data,pair,ts,q,d)
                else:
                    decision,votes,plans=await five_vote.poll(self,s,data,pair,ts,q,d,m5=m5)
            except Exception:
                LOG.exception('[FIVE HEALTH] %s unavailable; keep native protection',s)
                return
            p['health_votes']=votes
            p['health_action']=decision.action
            from trade_journal import snapshot as journal_snapshot
            exit_context=journal_snapshot(decision,votes,plans,ts,q,data,
                                          tf='15M' if regular else '5M',shock=shock)
            if exit_context:p['latest_health_context']=exit_context
            self.t.ledger.save()
            self.log_vote('HEALTH VOTE' if regular else 'SHOCK VOTE',s,ts,q,decision,votes,plans)
            if decision.action!='EXIT' or five_vote.decide(votes,{},held=d).action!='EXIT' or time.time()-ts>120:return
            reason='HEALTH_EXIT'
        trim=self.amount(s,qty*Decimal(p.get('tp1_share','0.70'))) if hit1 else qty
        if hit1 and (trim>=qty or self.amount(s,qty-trim)!=qty-trim):
            raise ValueError('invalid TP1 runner quantity')
        # GET immediately before close; do not send on stale snapshot.
        fresh=await self.t.snapshot();self.reconcile(fresh)
        if self.data['positions'].get(s) is not p or positive(p['qty'])!=qty:return
        if reason=='SL' and not p.get('sl_unverified'):return
        if reason=='TP_SINGLE':
            try:current=pr.quote(await self.t.ex.fetch_ticker(s))
            except Exception:return
            if not current or d*((current[1] if d==1 else current[2])-p['tp2'])<0:return
            q=current
        if reason=='HEALTH_EXIT':
            if time.time()-ts>120:return
            if shock is not None:
                # A short shock may already have reversed during the council / GETs.
                try:
                    current=pr.quote(await self.t.ex.fetch_ticker(s))
                except Exception:
                    LOG.warning('[EMA SHOCK 5M] %s · fresh quote unavailable · no fast exit',s)
                    p['health_action']='WAIT';self.t.ledger.save()
                    return
                if time.time()-ts>120 or not shock.still_adverse(current):
                    LOG.info('[EMA SHOCK 5M] %s · recovery/stale quote · fast exit cancelled',s)
                    p['health_action']='HOLD';self.t.ledger.save()
                    return
        from trade_journal import close_evidence
        evidence=close_evidence(reason,p,current if reason=='HEALTH_EXIT' and shock is not None else q,time.time(),exit_context)
        actual,fill,oid=await self.t.order(p['market'],p['side'],'close',trim,new_client_oid(),reason=reason)
        if actual!=trim:raise ValueError('close fill mismatch')
        p['exit_orders'].append(dict(id=oid,qty=str(actual),price=str(fill),
                                     **self.t.confirmed_fill_metadata()))
        if evidence:p['exit_orders'][-1]['context']=evidence
        p['exit_orders'][-1]['reason']=reason
        remaining=qty-actual
        after=await self.t.snapshot();row=self.positions(after).get((p['market'],p['side']))
        if remaining==0:
            if row is not None:raise ValueError('close reconciliation failed')
            self.data['closed'].append(dict(p,closed_at=int(time.time()),reason=reason,net_pnl=None,exit_context=evidence))
            del self.data['positions'][s];self.data['states'].setdefault(s,{})['last_exit']=int(time.time())
            self.t.commit();self.alert(f'EMA HYBRID — {reason} closed\n{s} | Qty {actual} | Fill {fill}\nNet PnL pending reconciliation');return
        if row is None or positive(row['total'])!=remaining:raise ValueError('partial reconciliation failed')
        p['qty']=str(remaining);p['trimmed']=True;p['needs_lock']=True;p['pretrim_qty']=str(qty)
        self.check_leg(row,p)
        # Some Bitget plans preserve the pre-trim size until modified. Require
        # the exact original protective trigger; only resize/tighten that plan.
        self.t.commit()
        self.alert(f'✅ EMA HYBRID — TP1 HIT\n{s} | Qty {actual} | Fill {fill} | Remaining {remaining}\nSL adjustment pending; PnL verification in /stats')
        if not self.check_protection(s,p,after):return
        await self.finish_lock(s,p,after)


async def run(core):
    ledger=None;t=None;tg=None;preview_task=None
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
            ('LIVE PILOT ARMED | '+','.join(s.split('/')[0] for s in pilot_symbols())+' | repeat entries enabled | max '+str(pilot_slots(t.env))+' open | Cross | Risk $3/$5' if pilot else 'LIVE ARMED EXPERIMENTAL')
            if is_armed else 'LIVE STANDBY GET ONLY')
        LOG.info('[EMA SYSTEM] V5.2 · Bitget · %s',mode)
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
                LOG.info('[EMA SYSTEM] V5.2 · CONFIG PASS · %s  │  '
                         'Risk $%s / cap $%s · Cross 20x · margin ≤ $20 · max %s  │  '
                         'Cost ≤ %sR · net RR ≥ %s · NEW Single TP 1.15–1.35R (100%%) · Structural SL +0.20 ATR · legacy plans retained  │  '
                         'Scan & vote 15M · health snapshot 5M · confirmed shock M5 fast vote · system 30M or change  │  '
                         'TH 15M/1H (CL 30M/2H) · EMA/Regime/Fib 15M/1H · SMC 5M/15M/1H/4H',
                         ' '.join(pr.root(s) for s in candidate.symbols),lr.TARGET,lr.HARD_CAP,
                         pilot_slots(t.env) if pilot else 4,LIVE_COST_CAP,LIVE_MIN_NET_RR)
                if is_armed:
                    runner=candidate
                    runner.telegram=tg
            except Exception as exc:
                runtime_config=str(exc) if isinstance(exc,StartupBlock) else type(exc).__name__
                LOG.error('[EMA LIVE RUNTIME] config=BLOCK | %s | no new orders',runtime_config)
                if is_armed:
                    tg.mode='LIVE STARTUP BLOCKED'
                    tg.error(runtime_config)
        LOG.info('[EMA PLAN] use original levels immediately | review at 5m, retry pending at 10m | preserve SL')
        LOG.info('[EMA ENTRY POLICY] V5.2 · Chief EMA Momentum V3.2 >=3/5 · Trend Hunter V2.3 / Regime V2.0 / Fibonacci V5.3 / SMC Reversal V1.3 >=4/5 · Chief priority · Veto and execution gates unchanged')
        LOG.info('[EMA EXIT POLICY] SL / TP_SINGLE (legacy TP1 / TP2) / opposite vote >=3 of 5 only (M15 or confirmed M5 shock + fresh quote)')
        last_audit = 0.0
        readiness = {}
        while True:
            try:
                async with asyncio.timeout(90):
                    snap=await t.snapshot()
                    LOG.info('[EMA SYSTEM 30M] Bitget GET OK · %s | funded=%s · positions=%d · orders=%d · plans=%d · pending=%s',
                        ('DEMO' if demo else ('PILOT' if pilot else 'ARMED')) if is_armed else 'STANDBY',snap['balance']['funded'],len(snap['positions']),len(snap['orders']),
                        sum(len(snap[k]) for k in ('trigger','trailing','protection')),bool(ledger.data['pending']))
                    tg.update(snap)
                    if time.monotonic()-last_audit >= 300 or last_audit == 0:
                        readiness=await audit(t,snap,persistent,dict(os.environ,SYMBOLS=','.join(pilot_symbols())) if pilot else os.environ)
                        log_report(LOG,readiness)
                        readiness['runtime_config']=runtime_config
                        readiness['xau_probe']=await audit_xau(t,LOG)
                        tg.update(snap,readiness)
                        last_audit=time.monotonic()
                    if runner:
                        if ledger.data['pending'] is not None:
                            if ledger.data['pending'].get('kind')=='lock':
                                runner.confirm_lock(snap)
                            elif pilot and await t.clear_unfilled_entry(snap):
                                await asyncio.sleep(20)
                                continue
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
            await asyncio.sleep(2 if any(p.get('sl_unverified') for p in ledger.data['positions'].values()) else (20 if is_armed else 60))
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
