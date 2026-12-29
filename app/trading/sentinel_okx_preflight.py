"""Read-only OKX migration preflight. No order, leverage or position writes."""
import asyncio
import logging
from decimal import Decimal

log = logging.getLogger("sentinel_okx_preflight")
CREDENTIALS = ("api_key", "api_secret", "api_passphrase")

def rows(response):
    if str(response.get("code")) != "0" or not isinstance(response.get("data"), list):
        raise ValueError("Invalid OKX response")
    return response["data"]

async def inspect(exchange, symbols):
    markets = await exchange.load_markets()
    supported = []
    for symbol in symbols:
        m = markets.get(symbol, {})
        valid = (m.get("swap") is True and m.get("linear") is True
                 and m.get("settle") == "USDT" and m.get("active") is not False)
        log.info("OKX MARKET %s %s", symbol, "SUPPORTED" if valid else "UNAVAILABLE")
        if valid:
            supported.append(symbol)
    account = rows(await exchange.private_get_account_config())
    if len(account) != 1:
        raise ValueError("Missing OKX account config")
    account = account[0]
    balance = rows(await exchange.private_get_account_balance({"ccy": "USDT"}))
    if not balance:
        raise ValueError("Missing OKX balance")
    balances = [b for a in balance for b in a.get("details", []) if b.get("ccy") == "USDT"]
    available = any(Decimal(b.get("availEq") or b.get("availBal") or "0") > 0 for b in balances)
    positions = rows(await exchange.private_get_account_positions({"instType": "SWAP"}))
    orders = rows(await exchange.private_get_trade_orders_pending({"instType": "SWAP"}))
    mode = account.get("posMode")
    perm = str(account.get("perm", "")).split(",")
    result = dict(signed=True, supported=supported, requested=list(symbols),
                  hedge=mode == "long_short_mode", trade_permission="trade" in perm,
                  available_positive=available,
                  open_positions=sum(Decimal(x.get("pos") or "0") != 0 for x in positions),
                  pending_orders=len(orders))
    log.info("OKX PREFLIGHT signed account verified | hedge=%s | trade_permission=%s | USDT_available=%s | open_positions=%d | pending_orders=%d | markets=%d/%d",
             result["hedge"], result["trade_permission"], available, result["open_positions"],
             result["pending_orders"], len(supported), len(symbols))
    return result

async def run(config):
    log.info("Sentinel V5.3 OKX READ-ONLY | no order submissions; Bitget journals unchanged")
    missing = [k for k in CREDENTIALS if not str(config.get(k) or "").strip()]
    if missing:
        log.warning("OKX PREFLIGHT waiting for OKX_API_KEY / OKX_API_SECRET / OKX_API_PASSPHRASE")
        return
    import ccxt.async_support as ccxt
    exchange = ccxt.okx({
        "apiKey": config["api_key"].strip(),
        "secret": config["api_secret"].strip(),
        "password": config["api_passphrase"].strip(),
        "enableRateLimit": True,
        "options": {"defaultType": "swap", "adjustForTimeDifference": True},
    })
    try:
        exchange.has["fetchCurrencies"] = False
        await inspect(exchange, config["symbols"])
    except Exception as exc:
        # Never echo server messages that may contain credential fragments.
        log.error("OKX PREFLIGHT failed | %s | check API credentials, region/domain and permissions", type(exc).__name__)
    finally:
        await exchange.close()
