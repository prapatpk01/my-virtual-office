"""EMA-only Telegram command poller. Alerts retain the original notifier/dedup wrappers."""
import asyncio
import logging
import time
import aiohttp

LOG = logging.getLogger("ema_telegram_poll")


class TelegramPollMonitor:
    def __init__(self, notifier, clock=time.monotonic, sleep=asyncio.sleep, session_factory=aiohttp.ClientSession):
        self.notifier = notifier
        self.clock,self.sleep,self.session_factory=clock,sleep,session_factory
        self.failures=0
        self.down_since=None
        self.last_ok=None
        self.last_warning=None
        self.reason="STARTING"

    def status(self):
        if not self.notifier.enabled:
            return "DISABLED"
        if self.down_since is not None:
            return f"DEGRADED {self.reason} for {int(self.clock()-self.down_since)}s | failures={self.failures}"
        return "CONNECTED (command polling)" if self.last_ok is not None else "STARTING"

    async def fail(self, reason, retry=None):
        now=self.clock()
        if self.down_since is None:
            self.down_since=now
        self.failures+=1
        self.reason=reason
        delay=retry if retry is not None else min(60,3*2**min(self.failures-1,5))
        if self.last_warning is None or now-self.last_warning>=60:
            LOG.warning("[EMA TG] %s; retry in %ss; outage=%ss; trading loop unaffected",reason,delay,int(now-self.down_since))
            self.last_warning=now
        await self.sleep(delay)
        return []

    async def get_updates(self, offset, timeout=25):
        if not self.notifier.enabled:
            await self.sleep(timeout)
            return []
        # Preserve notifier-wide per-token mutual exclusion.
        lock = self.notifier._poll_locks.setdefault(self.notifier.token, asyncio.Lock())
        async with lock:
            try:
                async with self.session_factory() as session:
                    async with session.get(
                        f"https://api.telegram.org/bot{self.notifier.token}/getUpdates",
                        params={"offset":offset,"timeout":timeout,"allowed_updates":'["message"]'},
                        timeout=aiohttp.ClientTimeout(total=timeout+15),
                    ) as r:
                        if r.status==429:
                            try:
                                data=await r.json(content_type=None)
                                retry=max(1,int((data.get("parameters") or {}).get("retry_after",5)))
                            except (ValueError,TypeError,AttributeError,aiohttp.ClientError):
                                retry=5
                            return await self.fail("HTTP_429",retry)
                        if r.status==409:
                            return await self.fail("HTTP_409_DUPLICATE_POLLER",min(300,30*2**min(self.failures,4)))
                        if r.status!=200:
                            return await self.fail(f"HTTP_{r.status}")
                        data=await r.json()
                        if not data.get("ok") or not isinstance(data.get("result"),list):
                            return await self.fail("INVALID_RESPONSE")
                        now=self.clock()
                        if self.down_since is not None:
                            LOG.info("[EMA TG] command polling recovered after %ss (%s failures)",int(now-self.down_since),self.failures)
                        self.last_ok=now
                        self.down_since=self.last_warning=None
                        self.failures=0
                        self.reason="CONNECTED"
                        return data["result"]
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # Never log raw URL or exception text (may contain token).
                return await self.fail(type(exc).__name__)
