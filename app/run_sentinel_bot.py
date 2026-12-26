"""Backward-compatible entrypoint: Momentum V5.2 Dual Engine PAPER."""
import asyncio
import run_strategy_router
if __name__=='__main__':
    asyncio.run(run_strategy_router.run_bot.main())
