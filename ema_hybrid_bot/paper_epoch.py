"""Explicit, restart-safe PAPER account epoch reset. No exchange access."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time

_FILES = (
    "hma_state.json",
    "trade_journal.jsonl",
    "ema_hybrid_trades.jsonl",
    "ema_hybrid_stats_reset.json",
    "ema_hybrid_paper_account.json",
    "symbol_cooldowns.json",
    "besight_improved_paper.jsonl",
)


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
        dir_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _json(path: Path, obj) -> None:
    _atomic(path, json.dumps(obj, separators=(",", ":")).encode())


def _read(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError, TypeError):
        return default


def reset_if_requested(environ=None):
    """Archive a complete pre-reset snapshot, then publish fresh PAPER files.

    The archive's prepared manifest is durable before touching active files.
    If startup is interrupted, repeat the same reset on retry, but never
    overwrite archived originals. Commit the applied marker last. A completed
    token cannot reset an account on restart, even if the env var remains set.
    """
    env = os.environ if environ is None else environ
    token = env.get("EMA_PAPER_RESET_ID", "").strip()
    if not token:
        return None
    if env.get("PAPER_TRADING", "").lower() not in {"1", "true", "yes"}:
        raise RuntimeError("PAPER reset forbidden outside PAPER mode")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", token):
        raise ValueError("EMA_PAPER_RESET_ID must be a safe nonempty identifier")
    starting = float(env["EMA_PAPER_START_BALANCE"])
    if not math.isfinite(starting) or starting <= 0:
        raise ValueError("EMA_PAPER_START_BALANCE must be finite and positive")
    state = Path(env.get("STATE_DIR", "state"))
    archive = state / "paper_archive" / token
    applied, prepared = archive / "applied.json", archive / "prepared.json"
    if applied.exists():
        info = json.loads(applied.read_text())
        if info["id"] != token or info["starting_balance"] != starting:
            raise RuntimeError("PAPER reset token already used with a different account baseline")
        return dict(info, applied_now=False)

    if prepared.exists():
        info = json.loads(prepared.read_text())
        if info["id"] != token or info["starting_balance"] != starting:
            raise RuntimeError("PAPER reset does not match prepared archive")
    else:
        archive.mkdir(parents=True, exist_ok=True)
        archived = []
        for filename in _FILES:
            source = state / filename
            if source.is_file():
                _atomic(archive / filename, source.read_bytes())
                archived.append(filename)
        old_state = _read(archive / "hma_state.json", {})
        old_account = _read(archive / "ema_hybrid_paper_account.json", {})
        old_pos = old_account.get("positions") or {} if isinstance(old_account, dict) else {}
        old_st = old_state if isinstance(old_state, dict) else {}
        positions = sorted({str(key).split("||")[0] for key in old_pos}
                           | {str(symbol) for symbol, row in old_st.items()
                              if isinstance(row, dict) and row.get("pos")})
        pending = sorted(str(symbol) for symbol,row in old_st.items()
                         if isinstance(row, dict) and row.get("pending"))
        journal = archive / "ema_hybrid_trades.jsonl"
        rows = sum(bool(line.strip()) for line in journal.read_bytes().splitlines()) if journal.exists() else 0
        info = {"id": token, "starting_balance": starting, "reset_ms": int(time.time()*1000),
                "archived_files": archived, "archived_positions": positions,
                "archived_pending": pending, "archived_journal_lines": rows}
        _json(prepared, info)

    # A reset must not reopen the bar that was already closed at the reset time.
    last_open_ms = (info["reset_ms"] // 900_000 - 1) * 900_000
    last_bar = datetime.fromtimestamp(last_open_ms/1000, timezone.utc).isoformat()
    symbols = [s.strip() for s in env.get("SYMBOLS", "BTC/USDT:USDT,ETH/USDT:USDT").split(",") if s.strip()]
    _json(state / "hma_state.json", {s: {"last_bar": last_bar, "pos": None} for s in symbols})
    for journal in ("trade_journal.jsonl", "ema_hybrid_trades.jsonl", "besight_improved_paper.jsonl"):
        _atomic(state / journal, b"")
    _json(state / "symbol_cooldowns.json", {})
    _json(state / "ema_hybrid_stats_reset.json",
          {"schema_version": 2, "reset_ms": info["reset_ms"], "reset_reason": "paper_account_epoch",
           "account_start_balance": starting, "account_epoch_id": token})
    _json(state / "ema_hybrid_paper_account.json",
          {"version": 1, "updated_ms": info["reset_ms"], "balance": {"USDT": starting},
           "positions": {}})
    _json(applied, info)
    return dict(info, applied_now=True)
