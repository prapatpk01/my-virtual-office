"""Backward-compatible entrypoint: ONLY Momentum V5.1 PAPER."""
import asyncio
import run_strategy_router
if __name__=='__main__':
    asyncio.run(run_strategy_router.run_bot.main())
