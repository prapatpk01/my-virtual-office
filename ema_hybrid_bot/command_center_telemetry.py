"""Non-blocking read-only heartbeat sender for Trading Bot Command Center."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

_LOG = logging.getLogger("command_center_telemetry")


def _post(url: str, token: str, payload: dict) -> tuple[int, str]:
    request = Request(
        url,
        data=json.dumps(payload, separators=(",", ":"), default=str).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "trading-bot-command-center/1.0",
        },
        method="POST",
    )
    with urlopen(request, timeout=5) as response:
        return response.status, response.read(512).decode("utf-8", "replace")


async def heartbeat_loop(snapshot_fn=None) -> None:
    """Send a heartbeat every 30s. Failures are isolated from trading tasks."""
    base = os.getenv("COMMAND_CENTER_URL", "").strip().rstrip("/")
    token = os.getenv("BOT_INGEST_TOKEN", "").strip()
    bot_id = os.getenv("BOT_ID", "").strip()
    if not (base and token and bot_id):
        _LOG.warning(
            "Command Center heartbeat disabled: COMMAND_CENTER_URL, "
            "BOT_INGEST_TOKEN or BOT_ID is missing"
        )
        return

    endpoint = f"{base}/api/heartbeat/{quote(bot_id, safe='')}"
    interval = max(10, int(os.getenv("COMMAND_CENTER_HEARTBEAT_SECONDS", "30")))
    _LOG.info("Command Center heartbeat enabled | bot_id=%s | interval=%ss", bot_id, interval)

    while True:
        try:
            payload = {}
            if snapshot_fn is not None:
                snapshot = snapshot_fn()
                if asyncio.iscoroutine(snapshot):
                    snapshot = await snapshot
                if isinstance(snapshot, dict):
                    payload.update(snapshot)
            status, response = await asyncio.to_thread(_post, endpoint, token, payload)
            if status not in (200, 202):
                _LOG.warning("Command Center heartbeat HTTP %s: %s", status, response[:200])
            else:
                _LOG.info("Command Center heartbeat accepted | bot_id=%s", bot_id)
        except asyncio.CancelledError:
            raise
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            _LOG.warning("Command Center heartbeat failed (trading continues): %s", str(exc)[:200])
        except Exception:
            _LOG.exception("Command Center heartbeat error (trading continues)")
        await asyncio.sleep(interval)
