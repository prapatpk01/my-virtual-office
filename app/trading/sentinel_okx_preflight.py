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

async def run(config, probe=None):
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
        result = await inspect(exchange, config["symbols"])
        await inspect_execution_settings(exchange, result["supported"], config["leverage"])
        if probe is not None:
            await probe(exchange,result["supported"])
    except Exception as exc:
        # Never echo server messages that may contain credential fragments.
        log.error("OKX PREFLIGHT failed | %s | check API credentials, region/domain and permissions", type(exc).__name__)
    finally:
        await exchange.close()

async def inspect_execution_settings(exchange, symbols, leverage):
    """Only signed GETs; report exact cross leverage and foreign algo count."""
    good = []
    for sym in symbols:
        inst = exchange.market(sym)["id"]
        try:
            data = rows(await exchange.private_get_account_leverage_info({"instId":inst,"mgnMode":"cross"}))
            values = {r.get("posSide"):str(r.get("lever")) for r in data if r.get("instId")==inst and r.get("mgnMode")=="cross"}
            match = (set(values)=={"long","short"} and len(data)==2
                     and Decimal(values["long"])==Decimal(values["short"])
                     and 0 < Decimal(values["long"]) <= Decimal(str(leverage)))
            log.info("OKX READINESS %s | cross LONG=%s SHORT=%s cap=%sx within_cap=%s",
                     sym, values.get("long","unknown"), values.get("short","unknown"), leverage, match)
            if match:
                good.append(sym)
        except Exception as exc:
            log.warning("OKX READINESS %s leverage unavailable | %s",sym,type(exc).__name__)
    algo_count=0
    complete=True
    for kind in ("conditional","oco","trigger","move_order_stop"):
        try:
            data=rows(await exchange.private_get_trade_orders_algo_pending({"ordType":kind,"instType":"SWAP","limit":"100"}))
            algo_count+=len(data)
            if len(data)>=100: complete=False
        except Exception as exc:
            complete=False
            log.warning("OKX READINESS %s algo inventory unavailable | %s",kind,type(exc).__name__)
    log.info("OKX READINESS cross leverage within cap=%d/%d | pending_algo=%d complete=%s",
             len(good),len(symbols),algo_count,complete)
    return dict(leverage_matches=good,pending_algo=algo_count,algo_complete=complete)
