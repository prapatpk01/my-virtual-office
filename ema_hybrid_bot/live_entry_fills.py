"""Bitget Classic signed GET fill verification. Never submits orders."""
from __future__ import annotations
import asyncio
from decimal import Decimal
from bitget_real_history import num, nfmt, parse_response

PRODUCT='USDT-FUTURES'

class FillHistoryError(ValueError):pass

async def get_entry_fills(exchange, market, order_id, side, expected_qty):
    """Exact order identity and total quantity; weighted execution price."""
    expected=num(expected_qty)
    if expected is None or expected<=0 or side not in ('long','short') or not order_id:
        raise FillHistoryError('INVALID_EXPECTATION')
    params=dict(productType=PRODUCT,symbol=market,orderId=str(order_id),limit='100')
    seen={};cursor=None;cursors=set()
    for _ in range(3):
        response=await exchange.privateMixGetV2MixOrderFills(dict(params,**({'idLessThan':cursor} if cursor else {})))
        rows,end=parse_response(response,'fillList')
        if len(rows)>100:raise FillHistoryError('OVERSIZE_PAGE')
        for row in rows:
            tid=str(row.get('tradeId') or '')
            if (not tid or str(row.get('orderId'))!=str(order_id)
                    or str(row.get('symbol','')).upper()!=market.upper()
                    or row.get('tradeSide')!='open' or row.get('posMode')!='hedge_mode'
                    or row.get('side')!=('buy' if side=='long' else 'sell')):
                raise FillHistoryError('FILL_IDENTITY_MISMATCH')
            q,p=num(row.get('baseVolume')),num(row.get('price'))
            if q is None or p is None or q<=0 or p<=0:raise FillHistoryError('INVALID_FILL_VALUES')
            if tid in seen:
                if seen[tid]!=row:raise FillHistoryError('CONFLICTING_TRADE_ID')
                continue
            seen[tid]=row
        if len(rows)<100:break
        cursor=str(end or (rows[-1].get('tradeId') if rows else '') or '')
        if not cursor or cursor in cursors:raise FillHistoryError('INCOMPLETE_PAGINATION')
        cursors.add(cursor)
    else:raise FillHistoryError('INCOMPLETE_PAGINATION')
    total=sum((num(r['baseVolume']) for r in seen.values()),Decimal(0))
    if total!=expected:raise FillHistoryError('FILL_QTY_NOT_RECONCILED')
    vwap=sum((num(r['baseVolume'])*num(r['price']) for r in seen.values()),Decimal(0))/total
    verified=dict(entry_source='BITGET_FILL_HISTORY',fill_vwap=str(vwap),fill_qty=str(total),fill_count=len(seen))
    try:
        times=[int(r['cTime']) for r in seen.values()]
        if all(1_500_000_000_000<=t<=4_000_000_000_000 for t in times):
            verified.update(first_fill_ms=min(times),last_fill_ms=max(times))
    except (KeyError,ValueError,TypeError,OverflowError):pass
    return verified

async def try_entry_fills(exchange,market,order_id,side,qty,attempts=2):
    # Bounded GET only. Confirmed order detail stays available for protection
    # if execution history is delayed. No raw API payload is logged.
    reason='UNAVAILABLE'
    for i in range(attempts):
        try:
            async with asyncio.timeout(5):
                return await get_entry_fills(exchange,market,order_id,side,qty),None
        except asyncio.CancelledError:raise
        except FillHistoryError as exc:reason=str(exc)
        except Exception as exc:reason=type(exc).__name__
        if i+1<attempts:await asyncio.sleep(1)
    return None,reason

def entry_display(row, exchange_price=None):
    if row:
        m=row.get('entry_fill_metadata') or {}
        if m.get('entry_source')=='BITGET_FILL_HISTORY' and num(m.get('fill_vwap')) is not None:
            return nfmt(m['fill_vwap']),'Bitget Fill History'+(f" ({m['fill_count']} fills)" if isinstance(m.get('fill_count'),int) else '')
        if m.get('entry_source')=='ORDER_DETAIL_PENDING_HISTORY':
            return nfmt(row.get('entry')),'Bitget Order Detail — fill history pending'
        if row.get('entry') is not None:return nfmt(row['entry']),'Bitget Order Detail / legacy'
    return nfmt(exchange_price),'Bitget Position Snapshot'


def small_drift(reference, fill, stop):
    ref, px, sl = map(num, (reference, fill, stop))
    return (None not in (ref, px, sl) and min(ref, px, sl)>0
            and (ref-sl)*(px-sl)>0
            and abs(px-ref)<=min(ref*Decimal('.0005'),abs(ref-sl)*Decimal('.10')))


def apply_late_history(p, single_rr):
    """Called by the position manager only, before first reduction. Preserve exchange SL."""
    m=p.get('entry_fill_metadata') or {}
    if (m.get('entry_source')!='BITGET_FILL_HISTORY' or not p.get('entry_quote')
            or p.get('exit_orders') or p.get('needs_lock') or p.get('emergency_exit')
            or (p.get('trimmed') and not p.get('single_tp'))):
        return False
    px=num(m.get('fill_vwap'))
    if px==num(p['entry']) or p.get('history_review_required'):
        return False
    from live_risk import estimate, HARD_CAP
    q=num(p['qty'])
    sl=num(p['sl'])
    if (not small_drift(p['entry'],px,sl) or not small_drift(p['entry_quote'],px,sl)
            or q is None or q<=0 or q!=num(m.get('fill_qty')) or q!=num(p['initial_qty'])
            or p['side'] not in ('long','short') or (px>sl)!=(p['side']=='long')):
        p['history_review_required']=True
        return True
    cost=estimate(q,px,sl,p['side'],p['entry_bid'],p['entry_ask'])
    if cost>HARD_CAP or q*px>Decimal('404'):
        p['history_review_required']=True
        return True
    delta=px-sl
    tp1=Decimal(0) if p.get('single_tp') else px+delta*Decimal('1.22')
    tp2=px+delta*(Decimal(str(p.get('tp2_r',single_rr) if p.get('tp_profile')=='ADAPTIVE_SINGLE_1.15_1.35' else single_rr)) if p.get('single_tp') else Decimal(str(p.get('tp2_r','1.68'))))
    if tp2<=0 or tp1<0:
        p['history_review_required']=True
        return True
    p.update(entry=str(px),risk=str(abs(delta)),fill_risk_usdt=str(cost),tp1=float(tp1),tp2=float(tp2))
    return True
