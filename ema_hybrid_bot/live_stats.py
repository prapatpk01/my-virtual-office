"""LIVE-only reporting. Signed GET history and verified owned ledger, no trading mutations."""
from __future__ import annotations
import asyncio
import logging
import time
import os
from datetime import datetime,timezone
from decimal import Decimal
from bitget_real_history import num, nfmt, _section
from live_entry_fills import try_entry_fills, entry_display
from trade_journal import exchange_close_evidence, ENGINES, LABELS, DIR

LOG=logging.getLogger('ema_live_stats')
SEP='――――――――――――――――'
ZERO=Decimal(0)
KEY='reporting_v1'

def utc(t,fmt='%Y-%m-%d %H:%M UTC'):
    try:return datetime.fromtimestamp(float(t),timezone.utc).strftime(fmt)
    except (ValueError,TypeError,OverflowError,OSError):return 'N/A'

def usd(x,places=2,signed=False):
    v=num(x)
    if v is None:return 'N/A'
    return '$'+format(v,('+' if signed else '')+f',.{places}f')

def wallet(snap):
    b=snap.get('balance',{});e=num(b.get('equity'));u=num(b.get('unrealized'))
    if u is None and not snap.get('positions') and e is not None:u=ZERO
    return e-u if e is not None and u is not None else None

def stamp(v):
    try:return int(v)
    except (TypeError,ValueError,OverflowError):return 0

def own_key(row):
    return str(row.get('entry_order') or '')

def identity(row,h):
    # Unique, conservative attribution: side, symbol, all opened/closed qty,
    # exact initial entry average, close time and entry creation time.
    if not own_key(row) or not h.get('positionId'):return False
    if str(h.get('marginCoin','')).upper()!='USDT' or row.get('market')!=h.get('symbol') or row.get('side')!=h.get('holdSide'):return False
    q=num(row.get('initial_qty'));e=num(row.get('entry'))
    if q is None or q<=0 or e is None or e<=0:return False
    # VWAP may have more decimals than Bitget's position/order average.
    # The exact independently captured order-detail average is also valid.
    recorded={e,num((row.get('entry_fill_metadata') or {}).get('order_detail_avg'))}
    recorded.discard(None)
    if any(num(h.get(k))!=q for k in ('openTotalPos','closeTotalPos')) or num(h.get('openAvgPrice')) not in recorded:return False
    o=stamp(row.get('opened_at'))*1000;c=stamp(row.get('closed_at'))*1000
    ho=stamp(h.get('ctime') or h.get('cTime'));hc=stamp((h.get('utime') or h.get('uTime')))
    if not o or not c or not ho or not hc:return False
    if row.get('exchange_open_ms') is not None:
        if stamp(row['exchange_open_ms'])!=ho:
            # Native SL can leave no locally submitted exit order. A tiny
            # exchange timestamp discrepancy must not hide a proven owned trade.
            meta=row.get('entry_fill_metadata') or {}
            exits=row.get('exit_orders') or []
            delta=abs(stamp(row['exchange_open_ms'])-ho)
            entry_verified=(meta.get('entry_source')=='BITGET_FILL_HISTORY'
                and num(meta.get('fill_qty'))==q
                and num(meta.get('fee')) is not None
                and num(meta.get('fee'))==num(h.get('openFee'))
                and stamp(meta.get('first_fill_ms'))>0
                and abs(ho-stamp(meta['first_fill_ms']))<=5000)
            # Very narrow tolerance for native exchange closures; only after
            # exact qty/side/symbol/entry-price checks above and signed fee match.
            native_match=(row.get('reason')=='EXCHANGE_FLAT' and delta<=2
                and entry_verified and abs(hc-c)<=120000)
            if not native_match:
                # Existing full bot-order fallback also validates exit economics.
                if len(exits)!=1 or not exits[0].get('id') or not entry_verified:return False
                x=exits[0]
                if (abs(hc-c)>15000 or delta>5000 or not o-5000<=ho<=o+120000
                        or num(x.get('qty'))!=q):return False
                for value,key in [(x.get('price'),'closeAvgPrice'),(x.get('fee'),'closeFee')]:
                    if num(value) is None or num(value)!=num(h.get(key)):return False
    elif not o-5000<=ho<=o+120000:return False
    return c-120000<=hc<=c+120000 and ho<=hc

def normalized(h):
    names=('pnl','netProfit','totalFunding','openFee','closeFee','closeAvgPrice')
    n={k:num(h.get(k)) for k in names}
    if any(v is None for v in n.values()):return None
    # Bitget documents these as signed components of its netProfit.
    if abs(n['pnl']+n['totalFunding']+n['openFee']+n['closeFee']-n['netProfit'])>Decimal('.0001'):return None
    return dict(position_id=str(h['positionId']),gross=str(n['pnl']),net=str(n['netProfit']),
                fees=str(-n['openFee']-n['closeFee']),funding=str(-n['totalFunding']),
                exit=str(n['closeAvgPrice']),closed_at=stamp((h.get('utime') or h.get('uTime')))/1000)

def partial_match(row, exit_row, entry_order, close_order):
    """Exact signed order details for an owned partial reduction."""
    def valid(order, oid, trade_side, qty, price):
        return (str(order.get('orderId'))==str(oid) and order.get('symbol')==row.get('market')
                and order.get('posSide')==row.get('side') and order.get('tradeSide')==trade_side
                and order.get('state')=='filled' and str(order.get('marginCoin','')).upper()=='USDT'
                and num(order.get('baseVolume'))==qty and num(order.get('priceAvg'))==price)
    q=num(row.get('initial_qty'));x=num(exit_row.get('qty'))
    if q is None or x is None or not 0<x<q:return None
    entry=num((row.get('entry_fill_metadata') or {}).get('order_detail_avg')) or num(row.get('entry'))
    price=num(exit_row.get('price'))
    if entry is None or price is None or not valid(entry_order,own_key(row),'open',q,entry) or not valid(close_order,exit_row.get('id'),'close',x,price):return None
    fee=num(entry_order.get('fee'));cf=num(close_order.get('fee'));gross=num(close_order.get('totalProfits'))
    if any(v is None for v in (fee,cf,gross)):return None
    if fee>0 or cf>0:return None
    allocated=fee*x/q
    return dict(id=str(exit_row['id']),gross=str(gross),close_fee=str(-cf),entry_fee=str(-allocated),
                net=str(gross+cf+allocated),qty=str(x),price=str(price))

def partial_for(row, report):
    parts=report.get('partial_orders',{}).get(own_key(row),{})
    ids=[str(x.get('id') or '') for x in row.get('exit_orders',[])]
    if not ids or len(set(ids))!=len(ids) or not all(i in parts for i in ids):return None
    return sum((Decimal(parts[i]['net']) for i in ids),ZERO)

def state_active(state):
    closed={own_key(r) for r in state.get('closed',[]) if own_key(r)}
    return [r for r in state.get('positions',{}).values() if own_key(r) and own_key(r) not in closed]

class LiveStats:
    def __init__(self, ledger, exchange=None):
        self.ledger=ledger;self.exchange=exchange;self.task=None;self.last_try=0;self.report={};self.entry_cursor=0
        self.report=ledger.data.get(KEY,{})
        self.exit_audit_try={}
    def update(self,snap):
        if not self.report:
            state=self.ledger.data;owned=list(state.get('closed',[]))+list(state.get('positions',{}).values())
            starts=[stamp(x.get('opened_at')) for x in owned if stamp(x.get('opened_at'))>0]
            flat=not snap.get('positions') and not snap.get('orders') and not snap.get('plans') and not state.get('pending')
            w=wallet(snap) if flat and not owned else None
            self.report=dict(since=min(starts) if starts else int(time.time()),starting_wallet=str(w) if w is not None else None,matches={})
            self.persist()
        closed=self.ledger.data.get('closed',[])
        owned=list(self.ledger.data.get('positions',{}).values())+list(closed)
        pending_entry=any((r.get('entry_fill_metadata') or {}).get('entry_source')=='ORDER_DETAIL_PENDING_HISTORY' for r in owned)
        if self.exchange is not None and (pending_entry or any(r.get('exit_orders') and partial_for(r,self.report) is None for r in state_active(self.ledger.data)) or any(own_key(r) and own_key(r) not in self.report.get('matches',{}) for r in closed) or self.native_pending()):
            if (self.task is None or self.task.done()) and (not self.last_try or time.monotonic()-self.last_try>=60):
                self.last_try=time.monotonic();self.task=asyncio.create_task(self.refresh())
    def persist(self):
        self.ledger.data[KEY]=self.report
        if hasattr(self.ledger,'save'):self.ledger.save()
    async def close(self):
        if self.task and not self.task.done():
            self.task.cancel();await asyncio.gather(self.task,return_exceptions=True)
    async def refresh_entry_fills(self):
        state=self.ledger.data
        owned=list(state.get('positions',{}).values())+list(state.get('closed',[]))
        pending=[r for r in owned if own_key(r) and (r.get('entry_fill_metadata') or {}).get('entry_source')=='ORDER_DETAIL_PENDING_HISTORY']
        if not pending:return
        row=pending[self.entry_cursor%len(pending)];self.entry_cursor+=1
        market,side,oid,qty=row.get('market'),row.get('side'),own_key(row),row.get('initial_qty')
        confirmed,reason=await try_entry_fills(self.exchange,market,oid,side,qty,attempts=1)
        if not confirmed:
            LOG.info('[EMA ENTRY FILL HISTORY] %s still pending | %s',market,reason);return
        # Re-find the same durable entry after the await, since it might have
        # closed meanwhile. Never change already established SL/TP/risk geometry.
        current=list(state.get('positions',{}).values())+list(state.get('closed',[]))
        matched=[r for r in current if own_key(r)==oid and r.get('market')==market and r.get('side')==side and r.get('initial_qty')==qty]
        if len(matched)!=1:return
        m=matched[0].get('entry_fill_metadata') or {}
        if m.get('entry_source')!='ORDER_DETAIL_PENDING_HISTORY':return
        m.update(confirmed);m.pop('history_pending_reason',None)
        matched[0]['entry_fill_metadata']=m
        self.ledger.save()
        LOG.info('[EMA ENTRY FILL HISTORY] %s VERIFIED asynchronously | count=%s | report only',market,confirmed['fill_count'])
    async def refresh_partial(self):
        from bitget_live import payload
        # At most one unresolved partial per refresh; signed GETs, no write calls.
        for row in state_active(self.ledger.data):
            parts=self.report.setdefault('partial_orders',{}).setdefault(own_key(row),{})
            for x in row.get('exit_orders',[]):
                oid=str(x.get('id') or '')
                if not oid or oid in parts:continue
                try:
                    async with asyncio.timeout(12):
                        async def detail(order_id):
                            return payload(await self.exchange.privateMixGetV2MixOrderDetail(
                                dict(symbol=row['market'],productType='USDT-FUTURES',orderId=order_id)))
                        a=await detail(own_key(row));b=await detail(oid)
                    m=partial_match(row,x,a,b)
                    if m:
                        parts[oid]=m;self.persist()
                        LOG.info('[EMA PARTIAL HISTORY] %s qty=%s fill=%s gross=%s close_fee=%s entry_fee_alloc=%s net_before_funding=%s',
                                 row['market'],m['qty'],m['price'],m['gross'],m['close_fee'],m['entry_fee'],m['net'])
                    else:LOG.warning('[EMA PARTIAL HISTORY] %s order match pending',row['market'])
                except (ValueError,KeyError,TypeError,ArithmeticError,TimeoutError) as exc:
                    LOG.warning('[EMA PARTIAL HISTORY] %s unavailable %s',row['market'],type(exc).__name__)
                return

    def native_pending(self):
        now=time.time()
        return [r for r in self.ledger.data.get('closed',[]) if r.get('reason')=='EXCHANGE_FLAT'
                and own_key(r) in self.report.get('matches',{}) and own_key(r) not in self.report.get('exit_evidence',{})
                and 0<=now-stamp(r.get('closed_at'))<=89*86400
                and now-self.exit_audit_try.get(own_key(r),0)>=600]

    async def refresh_native_reason(self):
        pending=self.native_pending()
        if not pending:return
        row=pending[0];key=own_key(row);self.exit_audit_try[key]=time.time()
        match=self.report['matches'][key]
        close_ms=int(float(match['closed_at'])*1000)
        try:
            async with asyncio.timeout(8):
                part=await _section(self.exchange,'history_orders',close_ms-60000,min(int(time.time()*1000),close_ms+60000))
            if part['status']!='ok':return
            evidence=exchange_close_evidence(row,match,part['rows'])
            if not evidence:return
            records=self.report.setdefault('exit_evidence',{})
            if any(x.get('order_id')==evidence['order_id'] for x in records.values()):return
            records[key]=evidence;self.persist()
            LOG.info('[EMA JOURNAL EXIT] %s %s verified via Bitget order history',row['market'],evidence['reason'])
        except Exception as exc:
            LOG.warning('[EMA JOURNAL EXIT] history unavailable %s',type(exc).__name__)

    async def refresh(self):
        try:
            await self.refresh_entry_fills()
            await self.refresh_partial()
            rows=[r for r in self.ledger.data.get('closed',[]) if own_key(r)]
            matches=self.report.setdefault('matches',{})
            missing=[r for r in rows if own_key(r) not in matches]
            if not missing:
                await self.refresh_native_reason()
                return
            now=int(time.time()*1000)
            start=max(now-89*86400000,min(stamp(r.get('opened_at'))*1000 for r in missing)-120000)
            async with asyncio.timeout(15):part=await _section(self.exchange,'closed',start,now)
            if part['status']!='ok':
                LOG.warning('[EMA LIVE STATS] history incomplete; no attribution');return
            found={}
            used={m.get('position_id') for m in matches.values()}
            for row in missing:
                candidates=[h for h in part['rows'] if identity(row,h)]
                if len(candidates)!=1:
                    for h in part['rows']:
                        if row.get('market')==h.get('symbol') and abs(stamp(h.get('utime') or h.get('uTime'))-stamp(row.get('closed_at'))*1000)<120000:
                            LOG.info('[STATS CHECK] %s %s unmatched | entry %s/%s · qty %s/%s · open delta %dms · close delta %dms',
                                row['market'],row.get('side'),row.get('entry'),h.get('openAvgPrice'),
                                row.get('initial_qty'),h.get('openTotalPos'),
                                stamp(h.get('ctime') or h.get('cTime'))-stamp(row.get('exchange_open_ms')),
                                stamp(h.get('utime') or h.get('uTime'))-stamp(row.get('closed_at'))*1000)
                    continue
                h=candidates[0];m=normalized(h)
                if not m:LOG.info('[STATS CHECK] %s incomplete economics %s',row['market'],{k:h.get(k) for k in ('pnl','netProfit','totalFunding','openFee','closeFee','closeAvgPrice')})
                if m and m['position_id'] not in used and sum(identity(r,h) for r in rows)==1:
                    found[own_key(row)]=m;used.add(m['position_id'])
                    LOG.info('[STATS CHECK] %s matched gross=%s fees=%s funding=%s net=%s',row['market'],m['gross'],m['fees'],m['funding'],m['net'])
            if found:
                matches.update(found);self.persist()
                m=metrics(sorted(rows,key=lambda r:stamp(r.get('closed_at'))),matches)
                LOG.info('[EMA STATS AUDIT] closed=%d W=%d L=%d BE=%d pending=%d | WR=%s | gross=%s fees=%s funding=%s net=%s',
                         m['n'],m['w'],m['l'],m['be'],m['pending'],m['wr'],usd(m['gross'],signed=True),
                         usd(m['fees'],4),usd(m['funding'],4,True),usd(m['net'],signed=True))
            LOG.info('[EMA LIVE STATS] history GET OK | reconciled=%d pending=%d',len(matches),len(missing)-len(found))
            await self.refresh_native_reason()
        except asyncio.CancelledError:raise
        except Exception as exc:LOG.warning('[EMA LIVE STATS] history unavailable: %s',type(exc).__name__)

def metrics(rows,matches):
    parts=[matches.get(own_key(r)) for r in rows]
    good=[(r,m) for r,m in zip(rows,parts) if m and num(m.get('net')) is not None]
    complete=len(good)==len(rows)
    nets=[num(m['net']) for _,m in good]
    wins=sum(n>0 for n in nets);losses=sum(n<0 for n in nets);be=sum(n==0 for n in nets)
    def total(key):
        vals=[num(m.get(key)) for _,m in good]
        return sum(vals,ZERO) if complete and all(v is not None for v in vals) else None
    def ratio(n):
        return f'{100*n/len(rows):.1f}%' if complete and rows else 'N/A'
    pos=sum((n for n in nets if n>0),ZERO);neg=-sum((n for n in nets if n<0),ZERO)
    rs=[]
    for row,m in good:
        risk=num(row.get('risk'));qty=num(row.get('initial_qty'))
        if risk is not None and qty is not None and risk>0 and qty>0:rs.append(num(m['net'])/(risk*qty))
    peak=curve=dd=ZERO
    for n in nets:
        curve+=n;peak=max(peak,curve);dd=max(dd,peak-curve)
    holds=[max(0,stamp(r.get('closed_at'))-stamp(r.get('opened_at'))) for r in rows if stamp(r.get('opened_at')) and stamp(r.get('closed_at'))]
    return dict(n=len(rows),w=wins,l=losses,be=be,pending=len(rows)-len(good),complete=complete,wr=ratio(wins),
                gross=total('gross'),net=total('net'),fees=total('fees'),funding=total('funding'),
                verified_net=sum(nets,ZERO),verified_wr=f'{100*wins/len(good):.1f}%' if good else 'N/A',
                pf=f'{pos/neg:.2f}' if complete and neg>0 else ('∞' if complete and pos>0 else 'N/A'),
                avg_r=f'{sum(rs,ZERO)/len(rs):+.2f}R' if complete and rs and len(rs)==len(rows) else 'N/A',
                dd=dd if complete else None,hold=int(sum(holds)/len(holds)/60) if holds else 0)

def group_rows(rows,key,matches):
    groups={}
    for row in rows:groups.setdefault(key(row),[]).append(row)
    if not groups:return ['None']
    out=[]
    for label,items in sorted(groups.items()):
        m=metrics(items,matches)
        out.append(f"{label}: {m['n']} closes | WR {m['wr']} | Net {usd(m['net'],signed=True)}")
    return out

def tp1_hit(row):
    # Set by the live manager after a confirmed partial fill, before SL adjustment.
    return bool(row.get('trimmed')) and not row.get('single_tp')

def exit_label(row, report):
    evidence=report.get('exit_evidence',{}).get(own_key(row),{})
    return evidence.get('reason') or row.get('reason') or 'UNKNOWN'

def vote_lines(context, legacy=None):
    context=context or {}
    votes=context.get('votes') or legacy or {}
    if not votes:return ['  Votes: N/A · not recorded']
    counts=list(votes.values()).count
    out=[f"  LONG {counts(1)}/5 · SHORT {counts(-1)}/5 · NEUTRAL {counts(0)}/5"]
    if context:
        out.append(f"  {utc(context.get('asof'))} · {context.get('tf','?')} · {context.get('action','?')} / {context.get('reason','?')}")
    else:out.append('  Legacy votes only · indicator snapshot unavailable')
    for key in ENGINES:
        if key not in votes:continue
        info=context.get('engine_lines',{}).get(key) or LABELS[key]
        selected=' ★ ENTRY' if context.get('selected')==key else ''
        out.append(f"  {DIR.get(votes[key],'N/A')}{selected} · {info}")
    return out

def journal_number(value, places=3):
    v=num(value)
    return 'N/A' if v is None else format(v,f'.{places}f')

def engine_label(row):
    return row.get('engine_version') or str(row.get('engine','UNKNOWN'))

def entry_details(row):
    ctx=row.get('entry_context') or {}
    e=ctx.get('execution') or {}
    initial_sl=row.get('initial_sl')
    levels_label='Initial plan' if initial_sl is not None else 'Stored plan (legacy)'
    if initial_sl is None and not row.get('trimmed'):initial_sl=row.get('sl')
    lines=[f"  Origin: {row.get('engine_version') or LABELS.get(row.get('engine'),row.get('engine','UNKNOWN'))} · {row.get('strategy_version','N/A')}",
           f"  {levels_label} · SL {nfmt(initial_sl)} · "+(f"TP {nfmt(row.get('initial_tp2',row.get('tp2')))} · 100%" if row.get('single_tp') else f"TP1 {nfmt(row.get('initial_tp1',row.get('tp1')))} · TP2 {nfmt(row.get('initial_tp2',row.get('tp2')))}"),
           f"  Opened: {utc(row.get('opened_at'))}",
           f"  Initial qty {nfmt(row.get('initial_qty'))} · Fill risk {usd(row.get('fill_risk_usdt'))} · NetRR {journal_number(e.get('net_rr'))} · CostR {journal_number(e.get('cost_r'))}"]
    if row.get('tp_profile')=='ADAPTIVE_SINGLE_1.15_1.35':
        sp=row.get('sl_plan') or {}
        lines.append(f"  Single TP {journal_number(row.get('tp2_r'))}R · SL anchor {nfmt(sp.get('anchor'))} · ATR {nfmt(sp.get('atr'))} ({sp.get('tf','?')}) +0.20 ATR")
    if ctx.get('entry_policy'):
        lines.append(f"  Council {ctx['entry_policy']} · support {ctx.get('actual_support','?')}/5 · required {ctx.get('required_votes','?')}/5")
    lines.extend(vote_lines(ctx,row.get('entry_votes')))
    selected=ctx.get('selected')
    diag=ctx.get('diagnostics',{}).get(selected,{})
    if diag:
        parts=[]
        for k,v in diag.items():
            if v is None:continue
            parts.append(f"{k}={journal_number(v) if isinstance(v,(int,float)) and not isinstance(v,bool) else v}")
        if parts:lines.append('  Entry indicators: '+', '.join(parts))
    bars=ctx.get('closed_bars',{})
    if bars:
        lines.append('  Closed candle prices: '+ ' · '.join(f"{tf} {nfmt(b.get('close'))}" for tf,b in bars.items()))
    if ctx and ctx.get('quote'):
        q=ctx['quote'];lines.append(f"  Signal quote {nfmt(q.get('last'))} · bid/ask {nfmt(q.get('bid'))}/{nfmt(q.get('ask'))}")
    return lines

def close_details(row,report):
    ctx=row.get('exit_context') or {}
    proof=report.get('exit_evidence',{}).get(own_key(row),{})
    reason=exit_label(row,report)
    lines=[f"  Exit reason: {reason} · {proof.get('source') or ctx.get('source') or 'LEGACY LEDGER'}"]
    if proof:
        lines.append(f"  Bitget source: {proof.get('order_source')} · qty {nfmt(proof.get('qty'))} @ {nfmt(proof.get('price'))}")
    if reason=='EXCHANGE_FLAT':
        lines.append('  Exchange confirms flat only; exact cause not verified.')
    if ctx.get('target') is not None:
        lines.append(f"  Trigger level {nfmt(ctx['target'])} · observed {utc(ctx.get('observed_at'))}")
    if ctx.get('quote'):
        lines.append(f"  Exit observed quote: {' / '.join(nfmt(v) for v in ctx['quote'])} (last/bid/ask)")
    for leg in row.get('exit_orders') or []:
        lines.append(f"  Fill {leg.get('reason','LEGACY REDUCTION')} · {nfmt(leg.get('qty'))} @ {nfmt(leg.get('price'))}")
    if reason=='HEALTH_EXIT':
        decision=ctx.get('decision')
        if not decision:lines.append('  Exit decision snapshot unavailable; last recorded health votes below.')
        lines.extend(vote_lines(decision,row.get('health_votes')))
        shock=(decision or {}).get('shock')
        if shock:lines.append(f"  Reversal {shock.get('state')} · range {nfmt(shock.get('range_atr'))} ATR · volume {nfmt(shock.get('volume_ratio'))}x")
    elif row.get('latest_health_context'):
        health=row['latest_health_context']
        lines.append(f"  Last health: {health.get('action')} / {health.get('reason')} · {utc(health.get('asof'))} (not exit cause)")
    return lines

def render(snap,state,report,mode,age,detail=False):
    rows=list(state.get('closed',[]));rows.sort(key=lambda r:stamp(r.get('closed_at')))
    matches=report.get('matches',{});b=snap.get('balance',{});now=datetime.now(timezone.utc)
    m=metrics(rows,matches)
    mtd=metrics([r for r in rows if utc(stamp(r.get('closed_at')),'%Y-%m')==now.strftime('%Y-%m')],matches)
    pos=snap.get('positions',[]);owned=state.get('positions',{})
    lines=['📊 EMA HYBRID V5.3',f"Exchange: BITGET | Mode: {mode}",f"Stats since: {utc(report.get('since'))}",'',f'📌 OPEN POSITIONS ({len(pos)})',SEP]
    for p in pos:
        market=str(p.get('symbol','?'));side=str(p.get('holdSide','?'));o=next((x for x in owned.values() if x.get('market')==market and x.get('side')==side),None)
        entry,source=entry_display(o,p.get('openPriceAvg'))
        lines.extend([f"{market} {side.upper()} | x{p.get('leverage','?')} | {engine_label(o) if o else 'UNTRACKED'}",
                      f"Entry: {entry} | Mark: {nfmt(p.get('markPrice'))}",f"Entry source: {source}",
                      f"Qty: {nfmt(p.get('total'))} | Margin: {usd(p.get('marginSize'))} | uPnL: {usd(p.get('unrealizedPL'),signed=True)}"])
        if o:
            if tp1_hit(o):
                first=next(iter(o.get('exit_orders') or []),{})
                label='✅ TP1 HIT'
                if num(first.get('qty')) is not None:
                    label+=f" · ปิด {nfmt(first['qty'])}"
                if num(first.get('price')) is not None:
                    label+=f" @ {nfmt(first['price'])}"
                lines.append(label)
                value=partial_for(o,report)
                lines.append(f"Partial net (before funding): {usd(value,signed=True)}")
            plans=[r for r in snap.get('protection',[]) if str(r.get('symbol','')).upper()==market and r.get('planType') in ('loss_plan','pos_loss') and (r.get('posSide') or r.get('holdSide'))==side]
            if len(plans)==1:
                r=plans[0]
                lines.append(f"Exchange SL: {nfmt(r.get('triggerPrice'))} · Qty {nfmt(r.get('size')) if r.get('planType')=='loss_plan' else 'full position'} · {r.get('planStatus','?')}")
                if r.get('planType')=='loss_plan' and num(r.get('size'))!=num(p.get('total')):
                    lines.append('⚠️ SL quantity mismatch · awaiting sync')
            if o.get('sl_unverified'):
                lines.append('⚠️ SL ยังไม่ยืนยันบน Bitget')
            meta=o.get('entry_fill_metadata') or {}
            if meta.get('entry_source')=='BITGET_FILL_HISTORY':
                lines.append(f"Initial filled qty: {nfmt(meta.get('fill_qty'))}"+(f" | First fill: {utc(stamp(meta['first_fill_ms'])/1000)}" if meta.get('first_fill_ms') else ''))
            lines.append(f"SL: {nfmt(o.get('sl'))} | "+(f"TP: {nfmt(o.get('tp2'))}" if o.get('single_tp') else f"TP1: {nfmt(o.get('tp1'))} | TP2: {nfmt(o.get('tp2'))}"))
            if detail:
                lines.extend(entry_details(o))
                if o.get('latest_health_context'):
                    lines.append('  Latest health vote:')
                    lines.extend(vote_lines(o['latest_health_context']))
    if not pos:lines.append('None')
    live_label='DEMO' if 'DEMO' in mode else 'LIVE'
    u=b.get('unrealized') if b.get('unrealized') is not None else (ZERO if not pos else None)
    closed_ids={own_key(r) for r in rows if own_key(r)}
    active=[r for r in owned.values() if own_key(r) not in closed_ids]
    partials=[partial_for(r,report) for r in active if r.get('exit_orders')]
    partial_net=sum(partials,ZERO) if all(v is not None for v in partials) else None
    realized=m['net']+partial_net if m['net'] is not None and partial_net is not None else None
    tp1=sum(tp1_hit(r) for r in rows+active)
    tp2=sum(r.get('reason')=='TP2' for r in rows)
    single=sum(r.get('reason')=='TP_SINGLE' for r in rows);sl=sum(r.get('reason')=='SL' for r in rows);locked=sum(r.get('reason') in ('TP1_LOCK','LOCK') for r in rows)
    unknown=sum(exit_label(r,report)=='EXCHANGE_FLAT' for r in rows)
    lines+=['',f'💰 ACCOUNT BALANCE — {live_label}',SEP,
            f"Starting Balance: {usd(report.get('starting_wallet'))}",f"Wallet (equity − uPnL): {usd(wallet(snap))}",
            f"Current Equity: {usd(b.get('equity'))}",f"Available Balance (cross): {usd(b.get('cross_available'))}",f"Used Margin: {usd(b.get('margin_used'))}",
            f"Realized (fully closed): {usd(m['net'],signed=True)}",f"Partial net (before funding): {usd(partial_net,signed=True)}",
            f"Combined realized (open funding excluded): {usd(realized,signed=True)}",f"Unrealized PnL (Bitget): {usd(u,signed=True)}",'',
            '📈 OVERALL — SINCE START',SEP,
            f"Total Trades: {len(rows)+len(active)} | Open: {len(active)}",f"Closed Trades: {m['n']} ({m['w']}W / {m['l']}L / {m['be']}BE"+(f" / {m['pending']} pending" if m['pending'] else '')+')',
            f"Win rate: {m['wr']}",f"TP1 HIT: {tp1} | TP2: {tp2} | SL: {sl} | Locked: {locked}",
            f"Emergency exits: {sum(str(r.get('reason')).endswith('EMERGENCY_EXIT') for r in rows)} | Vote exits: {sum(r.get('reason')=='HEALTH_EXIT' for r in rows)}",
            f"Single TP: {single} | Exchange-flat (reason unknown): {unknown}",
            f"Exchange verified exits: SL {sum(exit_label(r,report)=='EXCHANGE_SL' for r in rows)} | TP {sum(exit_label(r,report)=='EXCHANGE_TP' for r in rows)} | Manual {sum(exit_label(r,report)=='MANUAL_CLOSE' for r in rows)}",
            f"Gross PnL: {usd(m['gross'],signed=True)} | Net: {usd(m['net'],signed=True)}",
            f"Fees: {usd(m['fees'],4)} | Funding cost: {usd(m['funding'],4,True)}",
            f"Profit Factor: {m['pf']} | Avg R: {m['avg_r']}",f"Max realized DD: {usd(m['dd'])} | Avg hold: {m['hold']}m",
            f"MTD {now.strftime('%b')}: {mtd['n']} closes | WR {mtd['wr']} | Net {usd(mtd['net'],signed=True)}",'',
            '🧬 BY STRATEGY VERSION',SEP]
    if m['pending']:
        idx=lines.index('🧬 BY STRATEGY VERSION')
        lines[idx:idx]=[f"Verified subset only: {m['n']-m['pending']}/{m['n']} closes | WR {m['verified_wr']} | Net {usd(m['verified_net'],signed=True)}",'']
    # Existing dual router is V3.1B plus TH V2.2; gold remains distinct.
    version=lambda r:r.get('entry_policy') or r.get('strategy_version') or ('XAU V1.1' if str(r.get('engine','')).startswith('XAU') else ('TH V2.2 + EMA V3.1B' if r.get('engine') in ('TH_V22','EMA_V31B') else 'UNKNOWN'))
    vg=group_rows(rows,version,matches)
    if not rows:vg=[('DUAL_SELECTIVE_LIVE' if os.getenv('EMA_DUAL_POLICY','FIRST_VALID').strip().upper()=='SELECTIVE' else 'DUAL_FIRST_VALID_LIVE')+' (active): 0 closes | WR N/A | Net $0.00','XAU V1.1: 0 closes | WR N/A | Net $0.00']
    lines+=vg+['','🌐 BY SYMBOL',SEP]+group_rows(rows,lambda r:str(r.get('market','UNKNOWN')),matches)
    lines+=['','🧩 BY ENGINE',SEP]+group_rows(rows,engine_label,matches)
    if detail:
        lines+=['','🎯 BY EXIT REASON',SEP]+group_rows(rows,lambda r:exit_label(r,report),matches)
    lines+=['','📝 LAST '+('20' if detail else '5')+' CLOSES',SEP]
    for row in list(reversed(rows))[:20 if detail else 5]:
        h=matches.get(own_key(row)) or {}
        lines.append(f"{utc(h.get('closed_at',row.get('closed_at')),'%m-%d %H:%MZ')} {row.get('market','?')} {str(row.get('side','?')).upper()} | {engine_label(row)} | {exit_label(row,report)} | Net {usd(h.get('net'),signed=True)}")
        if tp1_hit(row):lines[-1]+=' · ✅ TP1 HIT'
        if detail:
            lines.extend(entry_details(row))
            entry,source=entry_display(row)
            lines.append(f"  Entry {entry} ({source}) → Exit avg {nfmt(h.get('exit'))} | fee {usd(h.get('fees'),4)} | funding {usd(h.get('funding'),4,True)}")
            lines.extend(close_details(row,report))
            lines.append('')
    if not rows:lines.append('None')
    lines+=['',f"Reconciled closes: {m['n']-m['pending']}/{m['n']}. Bot-owned LIVE ledger only; manual/PAPER trades excluded.",
            'N/A = not recorded or not verified; exchange-flat reason requires order history.',
            f"🕒 Updated: {utc(time.time()-max(0,age))} | age {age}s"+(' STALE' if age>150 else ''),
            'Details: /statsdetail' if not detail else 'Summary: /stats']
    return '\n'.join(lines)
