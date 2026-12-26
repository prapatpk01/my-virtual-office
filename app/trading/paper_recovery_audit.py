"""PAPER-only historical correction based on verified Railway ENTRY/TP1/EXIT
records from 2026-12-20/21 UTC. Strict identity/timestamp guards and retained
original values make the correction idempotent and auditable. No live fills.
"""
import logging
import math
from copy import deepcopy

from .signal_state import PAPER_TAKER_FEE

logger = logging.getLogger(__name__)
# Entry quantity/initial SL and TP1 prices are taken from ENTRY and Partial TP
# logs. The two extra BTC TP1 events were duplicate restart trims.
EVIDENCE = [
  {
    "symbol": "SOL/USDT:USDT",
    "strategy": "SentinelV9(SOL/USDT:USDT):L",
    "side": "long",
    "entry": 60.316,
    "amount": 6.63174,
    "sl": 60.084696,
    "tp1": 60.547304,
    "tp2": 60.824869,
    "module": "TREND",
    "opened": 1797795026000,
    "closed": 1797798682000,
    "partial": [
      {
        "ts": 1797797423000,
        "price": 60.545,
        "fraction": 0.5
      }
    ]
  },
  {
    "symbol": "BTC/USDT:USDT",
    "strategy": "SentinelV9(BTC/USDT:USDT):S",
    "side": "short",
    "entry": 46410.9,
    "amount": 0.008619,
    "sl": 46602.668,
    "tp1": 46219.132,
    "tp2": 45989.0104,
    "module": "TREND",
    "opened": 1797811224000,
    "closed": 1797814463000,
    "partial": [
      {
        "ts": 1797812723000,
        "price": 46212.7,
        "fraction": 0.5
      }
    ]
  },
  {
    "symbol": "SOL/USDT:USDT",
    "strategy": "SentinelV9(SOL/USDT:USDT):S",
    "side": "short",
    "entry": 59.204,
    "amount": 6.7563,
    "sl": 59.52004,
    "tp1": 58.88796,
    "tp2": 58.508711,
    "module": "TREND",
    "opened": 1797812128000,
    "closed": 1797819443000,
    "partial": [
      {
        "ts": 1797814283000,
        "price": 58.885,
        "fraction": 0.5
      }
    ]
  },
  {
    "symbol": "BTC/USDT:USDT",
    "strategy": "SentinelV9(BTC/USDT:USDT):S",
    "side": "short",
    "entry": 45861.5,
    "amount": 0.008721,
    "sl": 46143.003002,
    "tp1": 45579.996998,
    "tp2": 45242.193395,
    "module": "TREND",
    "opened": 1797816325000,
    "closed": 1797819143000,
    "partial": []
  },
  {
    "symbol": "BTC/USDT:USDT",
    "strategy": "SentinelV9(BTC/USDT:USDT):S",
    "side": "short",
    "entry": 45960.4,
    "amount": 0.008703,
    "sl": 46228.858235,
    "tp1": 45694.341765,
    "tp2": 45373.631883,
    "module": "TREND",
    "opened": 1797820225000,
    "closed": 1797834263000,
    "partial": [
      {
        "ts": 1797821664000,
        "price": 45675.2,
        "fraction": 0.5
      }
    ]
  },
  {
    "symbol": "SOL/USDT:USDT",
    "strategy": "SentinelV9(SOL/USDT:USDT):S",
    "side": "short",
    "entry": 59.006,
    "amount": 6.778972,
    "sl": 59.248806,
    "tp1": 58.763194,
    "tp2": 58.471827,
    "module": "TREND",
    "opened": 1797820527000,
    "closed": 1797822743000,
    "partial": [
      {
        "ts": 1797821784000,
        "price": 58.667,
        "fraction": 0.5
      }
    ]
  },
  {
    "symbol": "SOL/USDT:USDT",
    "strategy": "SentinelV9(SOL/USDT:USDT):S",
    "side": "short",
    "entry": 58.937,
    "amount": 6.786908,
    "sl": 59.281356,
    "tp1": 58.602644,
    "tp2": 58.195416,
    "module": "TREND",
    "opened": 1797824728000,
    "closed": 1797833064000,
    "partial": []
  },
  {
    "symbol": "BTC/USDT:USDT",
    "strategy": "SentinelV9(BTC/USDT:USDT):S",
    "side": "short",
    "entry": 45362.2,
    "amount": 0.008818,
    "sl": 45620.613511,
    "tp1": 45103.786489,
    "tp2": 44793.690276,
    "module": "TREND",
    "opened": 1797845134000,
    "closed": None,
    "partial": [
      {
        "ts": 1797847953000,
        "price": 45101,
        "fraction": 0.5
      },
      {
        "ts": 1797857916000,
        "price": 45053,
        "fraction": 0.5
      },
      {
        "ts": 1797858485000,
        "price": 45094,
        "fraction": 0.5
      }
    ]
  },
  {
    "symbol": "SOL/USDT:USDT",
    "strategy": "SentinelV9(SOL/USDT:USDT):S",
    "side": "short",
    "entry": 57.945,
    "amount": 6.903098,
    "sl": 58.250274,
    "tp1": 57.639726,
    "tp2": 57.273398,
    "module": "TREND",
    "opened": 1797845437000,
    "closed": 1797853953000,
    "partial": [
      {
        "ts": 1797852753000,
        "price": 57.629,
        "fraction": 0.5
      }
    ]
  },
  {
    "symbol": "SOL/USDT:USDT",
    "strategy": "SentinelV9(SOL/USDT:USDT):S",
    "side": "short",
    "entry": 57.784,
    "amount": 6.922331,
    "sl": 58.049272,
    "tp1": 57.504728,
    "tp2": 57.178002,
    "module": "TREND",
    "opened": 1797855037000,
    "closed": None,
    "partial": []
  }
]

def _same(row, e):
    return (row.get("strategy", e["strategy"]) == e["strategy"]
            and row.get("symbol", e["symbol"]) == e["symbol"]
            and row.get("side") == e["side"]
            and math.isclose(float(row.get("entry") or 0), e["entry"], rel_tol=0, abs_tol=0.000051))

def _leg(entry, price, amount, side):
    fee = (entry + price) * amount * PAPER_TAKER_FEE
    gross = (price-entry if side=="long" else entry-price)*amount
    return gross-fee, fee

def _first_partial(e):
    if not e["partial"]:
        return 0., 0., 0.
    p = e["partial"][0]
    amount = round(e["amount"]*p["fraction"],8)
    net, fee = _leg(e["entry"],p["price"],amount,e["side"])
    return amount,net,fee

def repair_audited_paper_ledger(sig):
    # Known historical fee is 0.05% per side. Avoid replay under different fee model.
    if not math.isclose(PAPER_TAKER_FEE, .0005):
        logger.warning("[PAPER AUDIT] fee model differs; no historical monetary repair")
        return 0,0
    closes = opens = 0
    delta = 0.
    for e in EVIDENCE:
        if e["closed"] is not None:
            matches = [o for o in sig._outcomes if o.get("ledger_version") != 2
                       and o.get("paper_mode") is not False and not o.get("virtual")
                       and _same(o,e) and abs(float(o.get("ts") or 0)-e["closed"]) <= 90_000]
            if len(matches)!=1:
                continue
            o=matches[0]
            exit_price=float((o.get("fill") or {}).get("exit_avg_px") or o.get("exit") or 0)
            if exit_price<=0:
                continue
            amount,partial,fees=_first_partial(e)
            final,finalfee=_leg(e["entry"],exit_price,e["amount"]-amount,e["side"])
            net=partial+final
            original=deepcopy(o)
            risk=abs(e["entry"]-e["sl"])*e["amount"]
            # Old outcome amounts were rounded to cents; keep the old ledger
            # snapshot and adjust cash only by the observed rounded difference.
            delta+=round(net,2)-float(o.get("pnl_usd") or 0)
            o.update(legacy_original=original, ledger_version=2, paper_mode=True,
                     accounting_source="audited_railway_replay", module=e["module"],
                     tp1=e["tp1"], tp1_hit=bool(e["partial"]),
                     pnl_usd=round(net,2), pnl_r=round(net/risk,2),
                     won=round(net,2)>0, partial_realized=partial, fees=fees+finalfee,
                     pnl_pct=None, balance_after=None)
            closes+=1
            continue
        key=sig._paper_key(e["symbol"],e["strategy"])
        pp=sig._paper_positions.get(key)
        if (not pp or pp.get("ledger_version")==2 or not pp.get("paper_mode")
                or not _same(pp,e) or abs(float(pp.get("ts") or 0)-e["opened"])>90_000):
            continue
        init=float(pp.get("init_amount") or 0)
        # Abort if additional partial events occurred after the collected audit.
        fraction=math.prod(1-p["fraction"] for p in e["partial"])
        if init<=0 or not math.isclose(float(pp.get("amount") or 0)/init,fraction,abs_tol=1e-6):
            logger.warning("[PAPER AUDIT] %s changed since collected logs; retained legacy amounts",key)
            continue
        amount,partial,fees=_first_partial(e)
        initial_risk=abs(e["entry"]-e["sl"])
        stop=(e["entry"]+(.15*initial_risk if e["side"]=="long" else -.15*initial_risk)
              if e["partial"] else e["sl"])
        delta+=partial-float(pp.get("realized") or 0)
        original=deepcopy(pp)
        pp.update(legacy_original=original,ledger_version=2,accounting_source="audited_railway_replay",
                  init_amount=e["amount"],amount=round(e["amount"]-amount,8),
                  risk_price=initial_risk,sl=round(stop,8),tp=e["tp2"],tp1=e["tp1"],
                  tp1_hit=bool(e["partial"]),partial_count=int(bool(e["partial"])),
                  realized=partial,fees=fees,module=e["module"],leverage=20)
        opens+=1
    if closes or opens:
        sig._paper_balance+=delta
        sig._save()
        logger.warning("[PAPER AUDIT] repaired closes=%d open=%d cash_adjustment=%+.4f; originals retained",closes,opens,delta)
    return closes,opens

def prepare_recovery(saved, strategy):
    """Recover a known Sentinel partial without re-trimming or widening its SL."""
    if saved.get("module") in ("MEAN_REVERSION", "VOLATILITY_EXPANSION", "BB_TRENDLINE", "OB_STRUCTURE_VWAP", "FIB_TRENDLINE_PROFILE", "EMA_STRUCTURE_PULLBACK", "DONCHIAN_MOMENTUM", "EMA_FIB_PULLBACK"):
        return False  # quant targets and trailing lock are already durable
    if not hasattr(strategy, "TP1_LOCK_R"):
        return False
    initial=float(saved.get("risk_price") or 0)
    entry=float(saved.get("entry") or 0)
    init=float(saved.get("init_amount") or 0)
    remaining=float(saved.get("amount") or 0)
    if initial<=0 or entry<=0:
        return False
    # Legacy state had no flag; reduced quantity is durable evidence.
    already=bool(saved.get("tp1_hit")) or (init>0 and 0<remaining<init-1e-8)
    if not already:
        return False
    long=saved.get("side") in ("buy","long")
    lock=entry+(1 if long else -1)*float(strategy.TP1_LOCK_R)*initial
    old=saved.get("sl")
    stop=lock if old is None else (max(float(old),lock) if long else min(float(old),lock))
    changed=not saved.get("tp1_hit") or old!=round(stop,8)
    saved["tp1_hit"]=True
    saved["sl"]=round(stop,8)
    if saved.get("tp1") is None:
        saved["tp1"]=entry+(1 if long else -1)*float(strategy.TP1_R)*initial
        changed=True
    return changed
