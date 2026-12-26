"""One-time, PAPER-only capital reset through an immutable state namespace.

The previous simulated account remains untouched in its original directory, and
an explicit legacy ledger override remains archived at that original path.
Starting a generation is atomic; restarting the same generation never resets it.
"""
from __future__ import annotations

import errno
import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

ACCOUNT_EPOCH = "paper-300-2026-12-26"
LEDGER_NAME = "trade_ledger_smc_v7.json"
STATS_NAME = "stats_meta_smc_v7.json"
ACCOUNT_NAME = "paper_account_smc_v83b.json"
MANIFEST_NAME = "paper_epoch.json"


def read_required_json(path: Path, expected_type: type):
    # Never silently replace corrupted accounting data with an empty account.
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, expected_type):
        raise ValueError(f"Invalid {path.name}")
    return value


def _write(path: Path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())


def _sync_dir(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prepare_paper_epoch(base_dir, legacy_ledger, symbols, *, paper, starting_balance,
                        now=None):
    if not paper:
        raise RuntimeError("Account epoch reset is PAPER only")
    base = Path(base_dir)
    active = base / ACCOUNT_EPOCH
    created = False
    if not active.exists():
        start = float(starting_balance)
        at = float(time.time() if now is None else now)
        if not math.isfinite(start) or start <= 0 or not math.isfinite(at):
            raise ValueError("Invalid PAPER account capital or reset time")
        base.mkdir(parents=True, exist_ok=True)
        archived_positions = []
        for symbol in symbols:
            path = base / (symbol.replace("/", "_").replace(":", "_") + ".json")
            if path.is_file():
                old = read_required_json(path, dict)
                if old.get("position"):
                    archived_positions.append(symbol)
        staging = Path(tempfile.mkdtemp(prefix=".paper-epoch-", dir=base))
        try:
            _write(staging / LEDGER_NAME, [])
            _write(staging / STATS_NAME, {"started_at": at})
            _write(staging / ACCOUNT_NAME, {
                "starting_balance": start,
                "realized_pnl": 0.0,
                "v92_peak_equity": start,
                "council_applied_events": [],
                "created_at": at,
                "version": "adaptive-council-paper-account-v2",
                "epoch": ACCOUNT_EPOCH,
            })
            _write(staging / MANIFEST_NAME, {
                "epoch": ACCOUNT_EPOCH,
                "created_at": at,
                "previous_state_dir": str(base),
                "previous_ledger": str(legacy_ledger),
                "archived_positions": archived_positions,
            })
            _sync_dir(staging)
            try:
                os.rename(staging, active)
                created = True
                _sync_dir(base)
            except OSError as exc:
                # Another startup completed the same immutable account epoch.
                if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY} or not active.is_dir():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    manifest = read_required_json(active / MANIFEST_NAME, dict)
    account = read_required_json(active / ACCOUNT_NAME, dict)
    trades = read_required_json(active / LEDGER_NAME, list)
    stats = read_required_json(active / STATS_NAME, dict)
    if manifest.get("epoch") != ACCOUNT_EPOCH or account.get("epoch") != ACCOUNT_EPOCH:
        raise ValueError("Unexpected PAPER account epoch")
    for value in (manifest["created_at"], stats["started_at"], account["starting_balance"],
                  account["realized_pnl"], account["v92_peak_equity"]):
        if not math.isfinite(float(value)):
            raise ValueError("Invalid PAPER account numeric data")
    if account["starting_balance"] <= 0 or not isinstance(account["council_applied_events"], list):
        raise ValueError("Invalid PAPER account state")
    return active, account, trades, stats, manifest, created


def entry_after_reset(close_time, reset_time):
    """Prevent opening from any candle that closed before the reset."""
    return float(close_time) > float(reset_time)
