"""Sentinel production entry point. Previous router retained in run_legacy_router.py."""
import asyncio
import run_bot
from trading.smart_grid import run

async def main():
    config = run_bot.build_config()
    if config["exchange"] != "bitget" or not config["futures"] or not config["hedge_mode"]:
        raise RuntimeError("BTC grid requires Bitget Futures hedge mode")
    if config["paper"]:
        await run_bot.bitget_readonly_account_diagnostic(config)
        config.update(api_key="", api_secret="", api_passphrase="")
    await run(config, run_bot._make_telegram(config))

if __name__ == "__main__":
    asyncio.run(main())
