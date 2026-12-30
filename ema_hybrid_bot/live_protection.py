"""Strict Classic Bitget protective-plan validation; no network access."""
from decimal import Decimal
from bitget_live import positive

STOP_TYPES={'loss_plan','pos_loss'}

def plan_side(row):
    """Pending plans use posSide; accept holdSide only when unambiguous."""
    a,b=row.get('posSide'),row.get('holdSide')
    if a and b and a!=b:
        raise ValueError('conflicting protection direction')
    side=a or b
    if side not in ('long','short'):
        raise ValueError('unknown protection direction')
    return side

def stop_for(rows, position, *, allow_old_size=None, target=None):
    expected=position['side']
    matches=[r for r in rows if r.get('symbol')==position['market']
             and r.get('planType') in STOP_TYPES and plan_side(r)==expected]
    if len(matches)!=1:
        raise ValueError('unique exchange stop not verified')
    row=matches[0]
    if row.get('tradeSide') in ('open','open_long','open_short'):
        raise ValueError('not a closing stop')
    if row.get('orderType') not in (None,'','market'):
        raise ValueError('not a market order')
    if not row.get('orderId') or row.get('planStatus') not in ('not_trigger','live'):
        raise ValueError('stop is not verified pending')
    if str(row.get('marginCoin','')).upper()!='USDT':
        raise ValueError('unexpected stop settlement')
    if row.get('triggerType') not in ('fill_price','mark_price'):
        raise ValueError('unknown stop trigger type')
    # Bitget documents 0 or unfilled executePrice as market TPSL execution.
    # An explicit market orderType is required when the execution price is blank.
    execute=row.get('executePrice')
    if execute in ('',None):
        if row.get('orderType')!='market':
            raise ValueError('stop execution type not verified')
    elif Decimal(str(execute))!=0:
        raise ValueError('stop is not a market stop')
    if positive(row['triggerPrice'])!=positive(position['sl'] if target is None else target):
        raise ValueError('exchange stop price mismatch')
    if row.get('stopLossTriggerPrice') not in (None,'') and Decimal(str(row['stopLossTriggerPrice'])) not in (Decimal(0),positive(row['triggerPrice'])):
        raise ValueError('conflicting stop triggers')
    if row['planType']=='loss_plan':
        valid={positive(position['qty'])}
        if allow_old_size is not None:
            valid.add(positive(allow_old_size))
        if positive(row['size']) not in valid:
            raise ValueError('exchange stop quantity mismatch')
    return row
