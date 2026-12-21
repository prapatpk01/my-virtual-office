"""EMA-only PAPER accounting. Never sends exchange orders."""
from __future__ import annotations

import asyncio
import math
import os
import time

VERSION = "V2.1"
LEGACY_RATE = 0.0005


def fee_schedule(exchange_id, environ=None):
    env = os.environ if environ is None else environ
    taker = float(env.get("EMA_PAPER_TAKER_FEE", "0.0006" if exchange_id == "bitget" else "0.0005"))
    maker = float(env.get("EMA_PAPER_MAKER_FEE", "0.0002"))
    if not all(math.isfinite(v) and 0 <= v <= 0.01 for v in (taker, maker)):
        raise ValueError("Invalid EMA PAPER fee rates")
    return taker, maker


def valid_number(value, default=None):
    try:
        n = float(value)
        return n if math.isfinite(n) else default
    except (ValueError, TypeError):
        return default


def fill_metadata(order, price, qty, leverage, exchange_id, fee_rate):
    fee = valid_number(getattr(order, "fee_cost", None))
    # A simulator fill returns a signed positive cost, including legitimate zero.
    return dict(exchange_id=exchange_id, accounting_version=VERSION,
                fee_model_version="PAPER_TAKER_V2.1", fee_rate=fee_rate,
                open_fee=qty*price*fee_rate if fee is None else fee,
                open_fee_source="ESTIMATED" if fee is None else "RECORDED_FILL",
                notional_usd=qty*price, margin_usd=qty*price/leverage)


def mark_from_ticker(ticker):
    info = ticker.get("info") or {}
    for value in (ticker.get("mark"), info.get("markPrice"), info.get("markPx"), ticker.get("last"), ticker.get("close")):
        n = valid_number(value)
        if n is not None and n > 0:
            return n
    return None


async def account_snapshot(bot):
    """Approximate cross-margin accounting, not a liquidation simulation."""
    wallet = await bot.client.fetch_balance_usdt()
    used = reserved = unrealized = 0.0
    missing = []
    # Use the simulator's filled quantities, not requested notional.
    for key, p in list(bot.client._paper_positions.items()):
        symbol, side = key.rsplit("||", 1)
        qty, entry = float(p["amount"]), float(p["entry"])
        local_pos = (bot.state.get(symbol) or {}).get("pos") or {}
        leverage = float(local_pos.get("leverage") or bot.cfg.leverage)
        used += qty*entry/leverage
        try:
            mark = mark_from_ticker(await asyncio.wait_for(bot.client.fetch_ticker(symbol), timeout=4))
            if mark is None:
                raise ValueError("unavailable mark")
            unrealized += qty*(mark-entry)*(1 if side == "long" else -1)
        except Exception:
            missing.append(symbol)
    for st in bot.state.values():
        pending = st.get("pending") or {}
        if pending:
            reserved += float(pending.get("margin_usd") or bot.cfg.margin_per_position_usd)
    equity = None if missing else wallet+unrealized
    return dict(wallet=wallet, equity=equity, available=None if equity is None else equity-used-reserved,
                used=used, reserved=reserved, unrealized=None if missing else unrealized, missing=missing)


async def entry_size(bot, symbol, amount, price):
    """Do not alter the shared quantizer or other bots."""
    contracts, qty = await bot.client.quantize_amount(symbol, amount)
    if contracts <= 0 or qty <= 0:
        return 0.0
    market = bot.client._exchange.market(symbol)
    info = market.get("info") or {}
    minimum = max(0.0, valid_number(((market.get("limits") or {}).get("cost") or {}).get("min"), 0.0),
                  valid_number(info.get("minTradeUSDT"), 0.0))
    if qty*price < minimum:
        return 0.0
    return qty


def funding_delta(records, start, end, applied, timeline, entry, side):
    """Use exchange settlement timestamps and observed rates; entry price is an explicit proxy."""
    result = {}
    for row in records:
        stamp = int(row["timestamp"])
        rate = valid_number(row.get("fundingRate"))
        if rate is None:
            raise ValueError("missing funding rate")
        if not start < stamp <= end or str(stamp) in applied:
            continue
        qty = next((q for t,q in reversed(timeline) if t < stamp), 0.0)
        result[str(stamp)] = qty*entry*rate*(1 if side == "long" else -1)
    return result


async def settle_funding(bot, symbol, pos, force=False):
    """Persist funding debits and settlement IDs together in PAPER account.
    Legacy positions are not retroactively reconstructed. Never delay a protective
    exit on data failure: mark incomplete rather than represent missing as zero.
    """
    if bot.cfg.exchange_id != "bitget" or pos.get("accounting_version") != VERSION:
        return
    key = f"{symbol}||{pos['side']}"
    p = bot.client._paper_positions.get(key)
    if not p:
        return
    now = int(time.time()*1000)
    meta = p.setdefault("funding_v21", {
        "start": int(pos["opened_ms"]), "timeline": [[int(pos["opened_ms"]), float(pos["initial_amount"])]],
        "events": {}, "last_check": 0, "incomplete": False,
    })
    # A persisted timeline is mandatory if a partial close occurred.
    if abs(float(p["amount"])-float(meta["timeline"][-1][1])) > 1e-10:
        meta["incomplete"] = True
        meta["timeline"].append([now, float(p["amount"])])
    if force or now-int(meta["last_check"]) >= 300_000:
        try:
            history = await asyncio.wait_for(bot.client._exchange.fetch_funding_rate_history(symbol, limit=100), timeout=4)
            if not history:
                raise ValueError("empty funding history")
            oldest = min(int(r["timestamp"]) for r in history)
            if len(history) >= 100 and oldest > int(meta["start"]):
                # No evidence of complete coverage of the holding period.
                meta["incomplete"] = True
            new = funding_delta(history, int(meta["start"]), now, meta["events"], meta["timeline"],
                                float(p["entry"]), str(pos["side"]))
            total = sum(new.values())
            bot.client._paper_balance["USDT"] -= total
            meta["events"].update(new)
            meta["last_check"] = now
        except Exception:
            meta["last_check"] = now
            meta["incomplete"] = True
        bot._save_paper_account()
    pos["funding_fee"] = sum(meta["events"].values())
    pos["funding_source"] = "ESTIMATED_ENTRY_PRICE_INCOMPLETE" if meta["incomplete"] else "ESTIMATED_ENTRY_PRICE"
    pos["funding_event_count"] = len(meta["events"])


def record_size_change(bot, symbol, pos, remaining):
    p = bot.client._paper_positions.get(f"{symbol}||{pos['side']}")
    if p and "funding_v21" in p:
        p["funding_v21"]["timeline"].append([int(time.time()*1000), float(remaining)])
        bot._save_paper_account()
