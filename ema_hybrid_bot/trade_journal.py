"""Bounded, JSON-safe evidence for the LIVE reporting ledger only.

Capture the already computed decision, never re-evaluate a signal or infer
an historical reason from current prices. Legacy records remain readable.
"""
from collections.abc import Mapping
from decimal import Decimal
from math import isfinite
import logging

LOG = logging.getLogger('ema_trade_journal')
ENGINES = ('TH_V22', 'EMA_V31B', 'REGIME', 'FIB', 'SMC')
DIR = {1: 'LONG', -1: 'SHORT', 0: 'NEUTRAL'}
LABELS = dict(TH_V22='Trend Hunter', EMA_V31B='EMA V3.1B',
              REGIME='Hybrid Regime', FIB='EMA Fibonacci', SMC='SMC Reversal')


def scalar(value):
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, str):
        return value[:200]
    if isinstance(value, (float, Decimal)):
        return float(value) if isfinite(float(value)) else None
    if hasattr(value, 'item'):
        try:
            return scalar(value.item())
        except (TypeError, ValueError, OverflowError):
            pass
    return None


def pick(source, keys):
    if not isinstance(source, Mapping):
        return {}
    return {k: scalar(source[k]) for k in keys.split() if k in source}


def diagnostic(pair, regime, fib, trace, reasons):
    """Allowlist numeric/boolean/text indicators only; no raw API or credentials."""
    native = pair.native_status or {}
    hs = pair.hunter_status or {}
    hd = hs.get('diagnostics') or getattr(pair.hunter_signal, 'diagnostics', None) or {}
    return {
        'EMA_V31B': dict(pick(native, 'arbitration trigger score threshold wma10_1h wma20_1h ema13 adx chop pdi mdi roc rvol structure ob_near regime'), reason=scalar(reasons.get('EMA_V31B'))),
        'TH_V22': dict(pick(hd, 'quality_score context_ema21 context_ema55 ema_fast ema_exit ema_signal adx atr bos_direction pullback_candidate rsi14 chop cost_r ema30_distance_atr'), reason=scalar(reasons.get('TH_V22'))),
        'REGIME': dict(pick(regime, 'regime adx bias zone_low zone_high cost_cap side'), reason=scalar(reasons.get('REGIME'))),
        'FIB': dict(pick(fib, 'regime ema10 ema50 ema200 atr hatr shock hshock fib_low fib_high retest reclaim side'), reason=scalar(reasons.get('FIB'))),
        'SMC': dict(pick(trace, 'sweep displaced_break retest'), reason=scalar(reasons.get('SMC'))),
    }


def snapshot(decision, votes, plans, ts, quote, data, *, tf='15M', shock=None, execution=None):
    """Best effort: a reporting error must not change entry/exit execution."""
    try:
        details = getattr(plans, 'details', ()) or ()
        lines, gaps, filters = details if len(details) == 3 else ([], (), {})
        diagnoses = getattr(plans, 'journal_diagnostics', {}) or {}
        result = {
            'schema': 1, 'asof': int(ts), 'tf': tf,
            'action': decision.action, 'reason': decision.reason,
            'selected': decision.selected or None,
            'votes': {k: int(v) for k, v in votes.items()},
            'candidates': {k: scalar(v) for k, v in plans.items()},
            'engine_versions': dict(getattr(plans,'engine_versions',{}) or {}),
            'diagnostics': diagnoses, 'closed_bars': getattr(plans,'journal_bars',{}) or {}, 'engine_lines': {k: str(v)[:360] for k, v in lines},
            'filters': {k: [scalar(x) for x in v] for k, v in filters.items()},
            'gaps_m15_h1': [int(x) for x in gaps],
            'quote': dict(zip(('last','bid','ask'), [scalar(x) for x in quote])),
            'hunter_tf': '%sM/%sH' % (data[4], data[5] // 60),
        }
        if execution:
            from council_policy import VERSION, entry_required
            result['entry_policy']=VERSION
            result['required_votes']=entry_required(decision.selected)
            result['actual_support']=list(votes.values()).count(votes.get(decision.selected))
            result['execution'] = {k: scalar(v) for k, v in execution.items()}
        if shock is not None:
            result['shock'] = {k: scalar(getattr(shock,k,None)) for k in
                               ('state','adverse','threshold','atr','range_atr','volume_ratio')}
        return result
    except Exception as exc:
        LOG.warning('[EMA JOURNAL] decision details unavailable %s', type(exc).__name__)
        return None


def entry_snapshot(decision,votes,plans,ts,quote,data,*,rr,quality,live_quote,qty,sl,planned_risk,fee,tp_r=None,sl_plan=None):
    try:
        from live_single_tp import LIVE_COST_CAP, LIVE_MIN_NET_RR
        _,bid,ask=map(float,live_quote)
        entry=ask if decision.side==1 else bid
        stop=float(sl)
        cost_r=(2*fee*max(entry,stop)+max(ask-bid,.0002*entry))/abs(entry-stop)
        return snapshot(decision,votes,plans,ts,quote,data,execution=dict(
            net_rr=rr,quality=quality,cost_cap=LIVE_COST_CAP,min_net_rr=LIVE_MIN_NET_RR,
            requote_entry=entry,requote_bid=bid,requote_ask=ask,planned_risk_usdt=planned_risk,
            planned_qty=qty,planned_sl=sl,cost_r=cost_r,target_r=tp_r,
            sl_anchor=(sl_plan or {}).get('anchor'),sl_atr=(sl_plan or {}).get('atr'),
            sl_buffer_atr=(sl_plan or {}).get('buffer_atr'),opposing_room=(sl_plan or {}).get('room'),
            sl_tf=(sl_plan or {}).get('tf'),tp_profile='ADAPTIVE_SINGLE' if tp_r is not None else None))
    except Exception as exc:
        LOG.warning('[EMA JOURNAL] entry details unavailable %s',type(exc).__name__)
        return None


def close_evidence(reason, p, q, observed_at, decision=None):
    """Capture trigger/threshold as observed; actual fill is stored separately."""
    try:
        target = p.get({'SL':'sl','TP1':'tp1','TP2':'tp2','TP_SINGLE':'tp2'}.get(reason,''))
        return dict(reason=reason, source='BOT_CONFIRMED_FILL', observed_at=int(observed_at),
                    target=scalar(target), active_sl=scalar(p.get('sl')),
                    quote=[scalar(v) for v in q] if q else None,
                    decision=decision if reason=='HEALTH_EXIT' else None)
    except Exception as exc:
        LOG.warning('[EMA JOURNAL] exit details unavailable %s', type(exc).__name__)
        return None


def exchange_close_evidence(row, match, orders):
    """Only attribute an exchange-flat close from a unique, fully filled order
    with exact size, weighted average, gross and signed fee reconciliation.
    Do not infer SL/TP from a price crossing or a loss. Read-only reporting.
    """
    from bitget_real_history import num
    if row.get('reason') != 'EXCHANGE_FLAT' or not match.get('position_id'):
        return None
    try:
        qty = num(row.get('initial_qty'))
        close_ms = int(float(match['closed_at'])*1000)
        opened_ms = int(row.get('exchange_open_ms') or int(row['opened_at'])*1000)
        entry_fee = num((row.get('entry_fill_metadata') or {}).get('fee'))
        if qty is None or qty <= 0 or entry_fee is None:
            return None
        legs = row.get('exit_orders') or []
        if any(not x.get('id') for x in legs) or len({str(x['id']) for x in legs}) != len(legs):
            return None
        remaining = qty - sum((num(x.get('qty')) for x in legs), Decimal(0))
        gross = num(match['gross']) - sum((num(x.get('totalProfits')) for x in legs), Decimal(0))
        fee = -num(match['fees']) - entry_fee - sum((num(x.get('fee')) for x in legs), Decimal(0))
        value = qty*num(match['exit']) - sum((num(x.get('qty'))*num(x.get('price')) for x in legs), Decimal(0))
        if remaining <= 0:
            return None
        candidates = []
        for o in orders:
            t = int(o.get('uTime') or 0)
            if (not o.get('orderId') or str(o['orderId']) in {str(x['id']) for x in legs}
                or o.get('symbol') != row.get('market') or o.get('posSide') != row.get('side')
                or o.get('marginCoin') != 'USDT' or o.get('tradeSide') != 'close'
                or o.get('status') != 'filled' or not opened_ms <= t
                or abs(t-close_ms) > 15000
                or num(o.get('baseVolume')) != remaining or num(o.get('priceAvg')) != value/remaining
                or num(o.get('fee')) != fee or num(o.get('totalProfits')) != gross):
                continue
            candidates.append(o)
        if len(candidates) != 1:
            return None
        o = candidates[0]
        code = o.get('orderSource')
        if code in ('loss_market','loss_limit','pos_loss_market','pos_loss_limit'):
            reason = 'EXCHANGE_SL'
        elif code in ('profit_market','profit_limit','pos_profit_market','pos_profit_limit'):
            reason = 'EXCHANGE_TP'
        elif code in ('normal','market') and o.get('enterPointSource') in ('WEB','IOS','ANDROID'):
            reason = 'MANUAL_CLOSE'
        else:
            return None
        return dict(reason=reason, source='BITGET_ORDER_HISTORY', order_id=str(o['orderId']),
                    order_source=code, qty=str(remaining), price=str(num(o['priceAvg'])),
                    closed_at=int(o['uTime'])/1000)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        return None
