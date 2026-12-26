"""
Persistent signal state — survives bot restarts.

Tracks:
  - Which symbols have an unresolved active signal (prevents re-entry)
  - Every signal fired (for signals/day stats)
  - Closed trade outcomes (win/loss history for /stats)
  - Pending virtual trades (for SL/TP outcome tracking on forex / paper-0-balance signals)
"""
import json
import logging
import math
import re
import os
import shutil
import tempfile
import time
from collections import defaultdict

logger = logging.getLogger("signal_state")

_DEFAULT_PATH = os.environ.get("SIGNAL_STATE_FILE", "/data/signal_state.json")
_PENDING_TTL_MS = 7 * 24 * 3600 * 1000  # 7 days
try:
    _RETENTION_DAYS = max(1, int(os.environ.get("STATE_RETENTION_DAYS", "90")))
except (TypeError, ValueError):
    _RETENTION_DAYS = 90
_RETENTION_MS = _RETENTION_DAYS * 24 * 60 * 60 * 1000

# ── Paper-account model (mirrors how the live bot is asked to size) ──────
#   start $1000, each trade uses 5% of the *current* balance as margin,
#   opened at 20x leverage. Every closed trade books a real $ P&L into this
#   account so notifications show money, not abstract R units.
PAPER_START_BALANCE = float(os.environ.get("PAPER_START_BALANCE", "1000"))
PAPER_MARGIN_PCT    = float(os.environ.get("PAPER_MARGIN_PCT", "0.05"))
PAPER_LEVERAGE      = float(os.environ.get("PAPER_LEVERAGE", "20"))
PAPER_TAKER_FEE     = float(os.environ.get("PAPER_TAKER_FEE", "0.0005"))  # per side


def classify_exit_reason(reason: str, won: bool) -> tuple[str, str]:
    """Map a raw exit-reason string to a human label + emoji.

    The strategy emits many exit reasons (hard SL/TP, EMA cross-back,
    trailed break-even stop, TP1 partial). The old code labelled anything
    that wasn't literally ``take_profit`` as a "Stop-Loss Hit", which was
    wrong for trend-exit and break-even closes. This inspects the reason
    text and returns what actually happened.
    """
    r = (reason or "").lower()
    if "adaptive_position_exit" in r:
        return ("Adaptive Position Exit", "↩️")
    if "partial" in r or "tp1" in r:
        return ("Partial Take-Profit", "💰")
    if "take_profit" in r or "tp2" in r or "hard_tp" in r or "take profit" in r:
        return ("Take-Profit Hit", "🎯")
    if "be+" in r or "break" in r or "trailed" in r or "trail" in r:
        return ("Break-Even / Trailing Stop", "🟰")
    if "stop_loss" in r or "hard_sl" in r or "stop loss" in r:
        return ("Stop-Loss Hit", "🛑")
    if "exit" in r or "hma" in r or "cross" in r or "trend" in r:
        return ("Trend Exit (EMA cross-back)", "↩️")
    return ("Position Closed", "☑️")


class SignalState:

    def __init__(self, path: str = _DEFAULT_PATH):
        self.path = path
        self._active: dict[str, dict] = {}
        self._fired: list[dict] = []       # every signal alert sent
        self._outcomes: list[dict] = []    # closed trade results
        self._pending: dict[str, dict] = {}  # virtual open trades awaiting SL/TP
        self._paper_balance: float = PAPER_START_BALANCE  # running paper account
        self._paper_positions: dict[str, dict] = {}  # symbol||strategy -> open paper pos
        self._stats_epoch: dict = {}
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self):
        legacy_path = "/app/signal_state.json"
        if not os.path.exists(self.path) and self.path != legacy_path and os.path.exists(legacy_path):
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                shutil.copy2(legacy_path, self.path)
                logger.warning("[STATE] Migrated legacy state %s -> %s", legacy_path, self.path)
            except Exception as e:
                logger.error("[STATE] Legacy state migration failed: %s", e)
        for candidate in (self.path, self.path + ".bak"):
            try:
                with open(candidate, encoding="utf-8") as f:
                    data = json.load(f)
                self._active = data.get("active", {})
                self._fired = data.get("fired", [])
                self._outcomes = data.get("outcomes", [])
                self._pending = data.get("pending", {})
                self._paper_balance = float(data.get("paper_balance", PAPER_START_BALANCE))
                self._paper_positions = data.get("paper_positions", {})
                self._stats_epoch = data.get("stats_epoch") or {}
                logger.info("[STATE] Loaded %s: %d locks, %d fired, %d outcomes, %d pending, %d paper positions",
                            candidate, len(self._active), len(self._fired), len(self._outcomes),
                            len(self._pending), len(self._paper_positions))
                if candidate.endswith(".bak"):
                    logger.error("[STATE] Restoring from backup after primary state read failure")
                    # Preserve the valid .bak while replacing the corrupt primary.
                    if os.path.exists(self.path):
                        os.replace(self.path, self.path + ".corrupt")
                if self._cleanup_expired_records():
                    logger.info("[STATE] Applied %d-day retention during startup", _RETENTION_DAYS)
                    self._save()
                elif candidate.endswith(".bak"):
                    self._save()
                return
            except FileNotFoundError:
                continue
            except Exception as e:
                logger.error("[STATE] Could not load %s: %s", candidate, e)
        logger.warning("[STATE] No previous state file found; starting with an empty journal")

    def _cleanup_expired_records(self) -> bool:
        """Prune only timestamped signal alerts and CLOSED trade outcomes.

        Active locks, pending virtual trades, paper balance, and open paper
        positions are intentionally outside this retention policy.
        Records without a valid timestamp are retained conservatively.
        """
        cutoff = int(time.time() * 1000) - _RETENTION_MS

        def keep_recent(record):
            try:
                ts = int(record.get("ts", 0) or 0)
            except (AttributeError, TypeError, ValueError):
                return True
            return ts <= 0 or ts >= cutoff

        old_fired = len(self._fired)
        old_outcomes = len(self._outcomes)
        self._fired = [item for item in self._fired if keep_recent(item)]
        self._outcomes = [item for item in self._outcomes if keep_recent(item)]
        removed = (old_fired - len(self._fired)) + (old_outcomes - len(self._outcomes))
        if removed:
            logger.info(
                "[STATE] Retention cleanup removed %d expired records (fired=%d, outcomes=%d; keep=%d days)",
                removed, old_fired - len(self._fired), old_outcomes - len(self._outcomes), _RETENTION_DAYS,
            )
        return bool(removed)

    def maintenance_cleanup(self) -> int:
        """Run retention cleanup independently of normal trade-state writes.

        Only expired signal alerts and CLOSED outcomes are pruned. Active
        locks, pending trades, paper balance and open paper positions remain.
        """
        before = len(self._fired) + len(self._outcomes)
        if self._cleanup_expired_records():
            self._save()
        after = len(self._fired) + len(self._outcomes)
        return before - after

    def _payload(self):
        return {
            "active": self._active,
            "fired": self._fired[-1000:],
            "outcomes": self._outcomes[-500:],
            "pending": self._pending,
            "paper_balance": self._paper_balance,
            "paper_positions": self._paper_positions,
            "stats_epoch": self._stats_epoch,
        }

    def _save(self):
        self._cleanup_expired_records()
        if self._stats_epoch.get("account_reset"):
            self._stats_epoch["peak_cash"] = max(self.paper_balance, float(self._stats_epoch.get("peak_cash", self.stats_start_balance)))
        payload = self._payload()
        tmp_path = None
        try:
            directory = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(directory, exist_ok=True)
            fd, tmp_path = tempfile.mkstemp(prefix=".signal_state.", suffix=".tmp", dir=directory)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            if os.path.exists(self.path):
                try:
                    shutil.copy2(self.path, self.path + ".bak")
                except OSError as backup_error:
                    logger.warning("[STATE] Backup snapshot could not be refreshed: %s", backup_error)
            os.replace(tmp_path, self.path)
            tmp_path = None
            return True
        except Exception as e:
            logger.error("[STATE] Could not save state to %s: %s", self.path, e)
            return False
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    @property
    def stats_start_balance(self) -> float:
        return float(self._stats_epoch.get("starting_balance", PAPER_START_BALANCE))

    def reset_paper_account_once(self, reset_id: str, starting_balance: float) -> str:
        """One-time fresh PAPER epoch. Must be invoked only in a PAPER runtime.

        Archive before any change; a restart with the same reset ID must never
        replenish cash or clear subsequent trades. Keep the normal /restats
        behavior separate (reporting window only).
        """
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", reset_id):
            raise ValueError("Invalid PAPER reset ID")
        if not math.isfinite(starting_balance) or starting_balance <= 0:
            raise ValueError("Invalid PAPER starting balance")

        def verify(path):
            try:
                with open(path, encoding="utf-8") as f:
                    epoch = json.load(f).get("stats_epoch") or {}
                return epoch.get("id") == reset_id and epoch.get("account_reset") is True
            except (OSError, ValueError):
                return False

        if self._stats_epoch.get("id") == reset_id and self._stats_epoch.get("account_reset"):
            if self.stats_start_balance != starting_balance:
                raise RuntimeError("PAPER reset ID already used for a different starting balance")
            if not verify(self.path + ".bak"):
                if not self._save() or not verify(self.path + ".bak"):
                    raise RuntimeError("Could not verify PAPER epoch backup")
            return "already_applied"

        if any(p.get("paper_mode") is False for p in self._paper_positions.values()):
            raise RuntimeError("Refusing PAPER reset with a LIVE position record")
        prior = self._payload()
        archive_path = self.path + ".archive-" + reset_id + ".json"
        directory = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(directory, exist_ok=True)
        if os.path.exists(archive_path):
            # A crash after the archive was committed but before resetting may
            # safely retry only when the old ledger is still exactly the same.
            with open(archive_path, encoding="utf-8") as f:
                archived = json.load(f)
            if archived.get("state") != prior:
                raise RuntimeError("PAPER archive exists but active epoch differs; refusing re-reset")
        else:
            raw = {}
            # Preserve exact pre-reset files as well as the successfully loaded
            # state, including an older recovery backup if present.
            for path, name in ((self.path, "primary"), (self.path + ".bak", "backup")):
                if os.path.exists(path):
                    with open(path, encoding="utf-8", errors="replace") as f:
                        raw[name] = f.read()
            fd, tmp_path = tempfile.mkstemp(prefix=".paper_archive.", dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump({"id": reset_id, "state": prior, "raw_files": raw}, f, indent=2)
                    f.flush()
                    os.fsync(f.fileno())
                # Never replace an existing archive; a duplicate container
                # cannot overwrite the only rollback copy.
                os.link(tmp_path, archive_path)
                with open(archive_path, encoding="utf-8") as f:
                    if json.load(f).get("state") != prior:
                        raise RuntimeError("PAPER archive verification failed")
            finally:
                os.unlink(tmp_path)

        self._active, self._fired, self._outcomes = {}, [], []
        self._pending, self._paper_positions = {}, {}
        self._paper_balance = float(starting_balance)
        self._stats_epoch = {"id": reset_id, "reset_at": int(time.time()*1000),
                             "starting_balance": self._paper_balance,
                             "account_reset": True, "peak_cash": self._paper_balance}
        # Two verified copies must carry the new epoch before trading starts.
        # Any failure aborts startup; the original remains in the archive.
        if not self._save() or not self._save() or not verify(self.path) or not verify(self.path + ".bak"):
            raise RuntimeError("Could not persist fresh PAPER account epoch")
        logger.info("[PAPER ACCOUNT RESET] APPLIED id=%s balance=%.2f archived_outcomes=%d archived_signals=%d archived_open=%d archived_pending=%d archived_locks=%d primary_and_backup=VERIFIED",
                    reset_id, self._paper_balance, len(prior["outcomes"]), len(prior["fired"]),
                    len(prior["paper_positions"]), len(prior["pending"]), len(prior["active"]))
        return "applied"

    def reset_paper_stats_once(self, reset_id: str) -> str:
        """Version-scoped purge while flat; never change paper cash or live positions."""
        def verify(path):
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            return saved.get("stats_epoch", {}).get("id") == reset_id

        if self._stats_epoch.get("id") == reset_id:
            # A failed backup write or interrupted migration must not resurrect old history.
            try:
                backup_current = verify(self.path + ".bak")
            except (OSError, ValueError):
                backup_current = False
            if not backup_current:
                if not self._save() or not verify(self.path + ".bak"):
                    raise RuntimeError("Could not refresh stats epoch backup")
            return "already_applied"
        if self._paper_positions or self._active:
            logger.warning("[QUANT STATS RESET] DEFERRED positions=%d locks=%d",
                           len(self._paper_positions), len(self._active))
            return "deferred"
        previous = self._fired, self._outcomes, self._pending, self._stats_epoch
        self._fired, self._outcomes, self._pending = [], [], {}
        self._stats_epoch = {"id": reset_id, "reset_at": int(time.time()*1000),
                             "starting_balance": self._paper_balance}
        if not self._save():
            self._fired, self._outcomes, self._pending, self._stats_epoch = previous
            raise RuntimeError("Could not persist fresh stats epoch")
        # Rotate the pre-reset backup out as well before any trading starts.
        if not self._save() or not verify(self.path) or not verify(self.path + ".bak"):
            raise RuntimeError("Could not verify fresh stats epoch on primary and backup")
        logger.info("[QUANT STATS RESET] APPLIED id=%s removed_fired=%d removed_outcomes=%d "
                    "removed_pending=%d trades=0 signals=0 positions=0 baseline=%.8f reset_at_ms=%d "
                    "primary_and_backup=VERIFIED",
                    reset_id, len(previous[0]), len(previous[1]), len(previous[2]),
                    self._paper_balance, self._stats_epoch["reset_at"])
        return "applied"

    # ------------------------------------------------------------------
    # Active signal lock
    # ------------------------------------------------------------------

    def is_locked(self, symbol: str) -> bool:
        return symbol in self._active

    def last_direction(self, symbol: str) -> tuple[str | None, int]:
        entry = self._active.get(symbol, {})
        return entry.get("direction"), entry.get("ts", 0)

    def lock(self, symbol: str, direction: str):
        self._active[symbol] = {"direction": direction, "ts": int(time.time() * 1000)}
        self._save()

    def unlock(self, symbol: str):
        if symbol in self._active:
            del self._active[symbol]
            self._save()

    def is_locked_for_strategy(self, symbol: str, strategy: str) -> bool:
        return f"{symbol}||{strategy}" in self._active

    def lock_strategy(self, symbol: str, strategy: str, direction: str):
        self._active[f"{symbol}||{strategy}"] = {"direction": direction, "ts": int(time.time() * 1000)}
        self._save()

    def unlock_strategy(self, symbol: str, strategy: str):
        key = f"{symbol}||{strategy}"
        if key in self._active:
            del self._active[key]
            self._save()

    def count_active(self, symbol: str) -> int:
        return sum(1 for k in self._active if k.startswith(f"{symbol}||"))

    # ------------------------------------------------------------------
    # Virtual outcome tracking (forex signal-only + paper/0-balance crypto)
    # ------------------------------------------------------------------

    def add_pending(self, key: str, symbol: str, side: str, entry: float,
                    sl: float, tp: float, strategy: str = ""):
        """Register a virtual open trade to monitor SL/TP virtually."""
        if not sl or not tp:
            return
        if key in self._pending:
            return
        self._pending[key] = {
            "symbol":   symbol,
            "side":     side,
            "entry":    round(entry, 8),
            "sl":       sl,
            "tp":       tp,
            "strategy": strategy,
            "ts":       int(time.time() * 1000),
        }
        self._save()
        logger.info("Virtual trade registered: %s %s @ %.4f  SL=%.4f TP=%.4f", side, symbol, entry, sl, tp)

    def check_and_resolve_pending(self, symbol: str, high: float, low: float) -> list[tuple[str, float, dict]]:
        """
        Check all pending virtual trades for symbol against high/low prices.
        Resolves any that hit SL or TP: records the outcome and removes the entry.
        Returns list of (reason, exit_price, outcome) for each resolved trade.
        """
        resolved = []
        now = int(time.time() * 1000)
        changed = False
        for key in list(self._pending):
            item = self._pending[key]
            if item["symbol"] != symbol:
                continue
            # Prune expired entries
            if now - item["ts"] > _PENDING_TTL_MS:
                del self._pending[key]
                changed = True
                logger.info("Virtual trade expired (7d): %s", key)
                continue
            sl = item["sl"]; tp = item["tp"]
            side = item["side"]
            entry = item["entry"]
            hit = None; exit_price = None
            if side in ("buy", "long"):
                if low <= sl:
                    hit = "stop_loss";   exit_price = sl
                elif high >= tp:
                    hit = "take_profit"; exit_price = tp
            else:
                if high >= sl:
                    hit = "stop_loss";   exit_price = sl
                elif low <= tp:
                    hit = "take_profit"; exit_price = tp
            if hit:
                del self._pending[key]
                changed = True
                outcome = self.record_outcome(
                    symbol=symbol, side=side,
                    entry=entry, exit_price=exit_price,
                    sl=sl, tp=tp, reason=hit,
                    strategy=item.get("strategy", ""), virtual=True,
                )
                resolved.append((hit, exit_price, outcome))
                logger.info("Virtual %s %s → %s @ %.4f (entry %.4f)", side, symbol, hit, exit_price, entry)
        if changed and not resolved:  # record_outcome already saves when resolved
            self._save()
        return resolved

    # ------------------------------------------------------------------
    # Signal firing log
    # ------------------------------------------------------------------

    def record_signal(self, symbol: str, direction: str, price: float,
                      confidence: float, strategy: str = ""):
        """Called every time a signal alert is actually sent to Telegram."""
        self._fired.append({
            "symbol":     symbol,
            "direction":  direction,
            "price":      round(price, 4),
            "confidence": round(confidence, 2),
            "strategy":   strategy,
            "ts":         int(time.time() * 1000),
        })
        self._save()

    # ------------------------------------------------------------------
    # Outcome recording
    # ------------------------------------------------------------------

    @property
    def paper_balance(self) -> float:
        return self._paper_balance

    def _paper_key(self, symbol: str, strategy: str) -> str:
        return f"{symbol}||{strategy}"

    def open_paper_position(self, symbol: str, side: str, entry: float,
                            sl, strategy: str = "", *, tp=None, tp1=None,
                            paper_mode: bool = True, amount=None, leverage=None,
                            module=None, initial_sl=None, paper_fee_rate=None,
                            tp1_close_pct=None, quant_version=None, target_tier=None) -> None:
        """Snapshot a paper position at entry so partial TPs and the final
        close book consistently against the filled paper size. Legacy/live-shadow
        callers without a paper fill retain the historical sizing model."""
        if not entry:
            return
        margin   = self._paper_balance * PAPER_MARGIN_PCT
        notional = margin * PAPER_LEVERAGE
        actual_size = paper_mode and amount is not None and amount > 0
        amount = float(amount) if actual_size else notional / entry
        risk_stop = initial_sl if actual_size and initial_sl is not None else sl
        self._paper_positions[self._paper_key(symbol, strategy)] = {
            "side":       side,
            "entry":      entry,
            "sl":         sl,
            "tp":          tp,
            "tp1":         tp1,
            "paper_mode":  bool(paper_mode),
            "amount":     amount,       # remaining size (shrinks on partials)
            "init_amount": amount,      # original size (for R computation)
            "risk_price": abs(entry - risk_stop) if risk_stop else 0.0,
            "ledger_version": 2 if actual_size else 1,
            "leverage": float(leverage) if leverage else None,
            "module": module or "UNKNOWN",
            "tp1_hit": False,
            "tp1_close_pct": tp1_close_pct,
            "quant_version": quant_version,
            "target_tier": target_tier,
            "partial_count": 0,
            "fees": 0.0,
            "paper_fee_rate": float(paper_fee_rate) if paper_fee_rate is not None else None,
            "realized":   0.0,          # net $ already banked from partials
            "ts":         int(time.time() * 1000),
        }
        self._save()

    def record_paper_partial(self, symbol: str, exit_price: float,
                             close_frac: float, strategy: str = "", *, filled_amount=None, reason="", new_sl=None) -> dict | None:
        """Book a partial close (e.g. TP1 taking 50%) into the paper account.
        Returns {pnl_usd, pnl_pct, balance_after} for the notifier, or None if
        no paper position is tracked (e.g. reconciled/legacy positions)."""
        pp = self._paper_positions.get(self._paper_key(symbol, strategy))
        if not pp or pp["amount"] <= 0:
            return None
        is_long = pp["side"] in ("buy", "long")
        amt = pp["amount"] * close_frac
        if pp.get("ledger_version") == 2 and filled_amount is not None:
            amt = float(filled_amount)
        amt = min(pp["amount"], max(0.0, amt))
        if not amt:
            return None
        entry = pp["entry"]
        gross = (exit_price - entry) * amt if is_long else (entry - exit_price) * amt
        fees  = (entry + exit_price) * amt * (pp.get("paper_fee_rate") or PAPER_TAKER_FEE)
        pnl   = gross - fees
        base  = self._paper_balance
        self._paper_balance += pnl
        pp["realized"] += pnl
        pp["partial_count"] = int(pp.get("partial_count") or 0) + 1
        pp["fees"] = float(pp.get("fees") or 0) + fees
        pp["tp1_hit"] = bool(pp.get("tp1_hit")) or "tp1" in reason.lower()
        if new_sl is not None:
            pp["sl"] = float(new_sl)
        pp["amount"]   -= amt
        self._save()
        return {
            "pnl_usd": round(pnl, 2),
            "pnl_pct": round((pnl / base * 100) if base else 0.0, 2),
            "balance_after": round(self._paper_balance, 2),
        }

    def persist_paper_stop(self, symbol, strategy, new_sl):
        pp = self._paper_positions.get(self._paper_key(symbol, strategy))
        if pp and pp.get("paper_mode") and new_sl is not None:
            pp["sl"] = float(new_sl)
            self._save()

    def record_outcome(self, symbol: str, side: str, entry: float,
                       exit_price: float, sl, tp, reason: str, strategy: str = "",
                       fill: dict | None = None, *, virtual=False, paper_mode=None) -> dict:
        """Book a closed trade into the paper account and log the outcome.

        Computes the *actual* directional P&L (in $ and %) from a $1000
        paper account sized at 5% margin × 20x leverage — for EVERY exit
        reason, not just take-profits. If a paper position was snapshotted at
        entry (open_paper_position), the remaining size is closed at `exit`
        and any banked partial (`realized`) is folded into the trade's total
        so the balance stays coherent. Returns the outcome dict.
        """
        is_long = side in ("buy", "long")
        pp = None if virtual else self._paper_positions.pop(self._paper_key(symbol, strategy), None)

        if pp is not None:
            # Coherent close: use the snapshotted size + any banked partials.
            entry_px = pp["entry"]
            amt      = pp["amount"]
            gross    = (exit_price - entry_px) * amt if is_long else (entry_px - exit_price) * amt
            fees     = (entry_px + exit_price) * amt * (pp.get("paper_fee_rate") or PAPER_TAKER_FEE)
            leg_pnl  = gross - fees
            pnl_usd  = pp["realized"] + leg_pnl
            self._paper_balance += leg_pnl
            init_risk = pp["init_amount"] * pp["risk_price"]
            pnl_r    = (pnl_usd / init_risk) if init_risk > 0 else 0.0
        else:
            # Fallback (reconciled/legacy/virtual): size off the balance now.
            price_move = (exit_price - entry) if is_long else (entry - exit_price)
            risk = abs(entry - sl) if sl else (abs(entry - exit_price) or 1.0)
            pnl_r = price_move / risk if risk else 0.0
            margin   = self._paper_balance * PAPER_MARGIN_PCT
            notional = margin * PAPER_LEVERAGE
            amount   = (notional / entry) if entry else 0.0
            gross    = price_move * amount
            fees     = (entry + exit_price) * amount * PAPER_TAKER_FEE
            pnl_usd  = gross - fees
            if not virtual:
                self._paper_balance += pnl_usd

        base_bal = self._paper_balance if virtual else self._paper_balance - pnl_usd
        pnl_pct  = (pnl_usd / base_bal * 100) if base_bal else 0.0

        # When the exchange's post-fill accounting is available (avgPx/fillSz/
        # fee/realized pnl -> net_pnl), ITS sign decides win/loss — the real
        # fill is the truth; the paper model above is just the running $1000
        # simulation for stats.
        mode = pp.get("paper_mode", paper_mode) if pp else paper_mode
        won = (fill["net_pnl"] > 0) if (mode is not True and fill and fill.get("net_pnl") is not None) else round(pnl_usd, 2) > 0
        label, emoji = classify_exit_reason(reason, won)

        outcome = {
            "symbol":       symbol,
            "side":         side,
            "entry":        round(entry, 4),
            "exit":         round(exit_price, 4),
            "sl":           sl,
            "tp":           tp,
            "pnl_r":        round(pnl_r, 2),
            "pnl_usd":      round(pnl_usd, 2),
            "pnl_pct":      round(pnl_pct, 2),
            "balance_after": round(self._paper_balance, 2),
            "reason":       reason,
            "reason_label": label,
            "emoji":        emoji,
            "won":          won,
            "strategy":     strategy,
            "fill":         fill,
            "virtual": virtual,
            "paper_mode": mode,
            "ledger_version": pp.get("ledger_version", 1) if pp else 0,
            "module": pp.get("module", "UNKNOWN") if pp else "UNKNOWN",
            "tp1_hit": pp.get("tp1_hit") if pp else None,
            "tp1_close_pct": pp.get("tp1_close_pct") if pp else None,
            "quant_version": pp.get("quant_version") if pp else None,
            "target_tier": pp.get("target_tier") if pp else None,
            "tp1": pp.get("tp1") if pp else None,
            "partial_realized": pp.get("realized", 0.0) if pp else None,
            "fees": pp.get("fees", 0.0) + fees if pp and pp.get("ledger_version") == 2 else None,
            "ts":           int(time.time() * 1000),
        }
        self._outcomes.append(outcome)
        self._save()
        return outcome

    # ------------------------------------------------------------------
    # Deep-dive learning analysis
    # ------------------------------------------------------------------

    def deep_analysis(self, days: int = 30) -> dict:
        """
        Runs LearningAnalysis over the full fired/outcome history and returns
        deep insights (win-rate by confidence/strategy/symbol/hour, trend,
        and plain-language recommendations).
        """
        from .learning_analysis import LearningAnalysis
        return LearningAnalysis(self._fired, self._outcomes).analyze(days=days)

    def ai_context(self, days: int = 30) -> str:
        """Short text digest of historical performance for use in AI prompts."""
        from .learning_analysis import LearningAnalysis
        return LearningAnalysis(self._fired, self._outcomes).context_for_ai(days=days)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def strategy_stats(self, days: int = 7) -> dict:
        """Per-strategy signal count and WR for the past N days."""
        cutoff = int(time.time() * 1000) - days * 86_400_000
        fired_r    = [f for f in self._fired    if f["ts"] >= cutoff]
        outcomes_r = [o for o in self._outcomes if o["ts"] >= cutoff and not o.get("virtual")]

        data: dict[str, dict] = {}
        for f in fired_r:
            s = f.get("strategy") or "unknown"
            if s not in data:
                data[s] = {"signals": 0, "wins": 0, "losses": 0,
                          "net_pnl": 0.0, "total_r": 0.0,
                          "gross_win": 0.0, "gross_loss": 0.0,
                          "win_r": [], "loss_r": []}
            data[s]["signals"] += 1
        for o in outcomes_r:
            s = o.get("strategy") or "unknown"
            if s not in data:
                data[s] = {"signals": 0, "wins": 0, "losses": 0,
                           "net_pnl": 0.0, "total_r": 0.0,
                           "gross_win": 0.0, "gross_loss": 0.0,
                           "win_r": [], "loss_r": []}
            pnl = float(o.get("pnl_usd", 0.0) or 0.0)
            r_value = float(o.get("pnl_r", 0.0) or 0.0)
            data[s]["net_pnl"] += pnl
            data[s]["total_r"] += r_value
            # Journal metrics must use the same simulated net P&L that
            # updates the journal balance; exchange fill outcomes are reported
            # separately by the OKX section.
            if pnl > 0:
                data[s]["wins"] += 1
                data[s]["gross_win"] += pnl
                data[s]["win_r"].append(r_value)
            else:
                data[s]["losses"] += 1
                data[s]["gross_loss"] += abs(min(0.0, pnl))
                data[s]["loss_r"].append(r_value)

        result = {}
        for s, d in sorted(data.items()):
            closed = d["wins"] + d["losses"]
            wr = round(d["wins"] / closed * 100, 1) if closed else None
            result[s] = {
                "signals": d["signals"],
                "wins":    d["wins"],
                "losses":  d["losses"],
                "win_rate": wr,
                "closed": closed,
                "net_pnl": round(d["net_pnl"], 2),
                "total_r": round(d["total_r"], 2),
                "avg_r": round(d["total_r"] / closed, 2) if closed else None,
                "avg_win_r": round(sum(d["win_r"]) / len(d["win_r"]), 2) if d["win_r"] else None,
                "avg_loss_r": round(sum(d["loss_r"]) / len(d["loss_r"]), 2) if d["loss_r"] else None,
                "profit_factor": round(d["gross_win"] / d["gross_loss"], 2) if d["gross_loss"] else None,
            }
        return result

    def signals_per_day(self) -> float:
        if not self._fired:
            return 0.0
        days: dict[int, int] = defaultdict(int)
        for s in self._fired:
            day_key = s["ts"] // (86_400_000)   # ms → day bucket
            days[day_key] += 1
        return round(sum(days.values()) / len(days), 1)

    def summary(self) -> dict:
        out = [o for o in self._outcomes if not o.get("virtual")]
        total_fired = len(self._fired)

        def _won(o):
            return float(o.get("pnl_usd", 0) or 0) > 0

        if not out:
            return {
                "trades": 0,
                "pending": len(self._pending),
                "total_signals": total_fired,
                "signals_per_day": self.signals_per_day(),
                "start_balance": round(self.stats_start_balance, 2),
                "paper_balance": round(self._paper_balance, 2),
                "total_pnl_usd": 0.0,
                "return_pct": round((self._paper_balance / self.stats_start_balance - 1) * 100, 2)
                              if self.stats_start_balance else 0.0,
            }

        wins       = [o for o in out if _won(o)]
        losses     = [o for o in out if not _won(o)]
        total_r    = sum(o.get("pnl_r", 0) for o in out)
        # Profit factor on real money (gross $ won / gross $ lost).
        gross_win_usd  = sum(o.get("pnl_usd", 0) for o in wins)
        gross_loss_usd = abs(sum(o.get("pnl_usd", 0) for o in losses))
        pf         = round(gross_win_usd / gross_loss_usd, 2) if gross_loss_usd else 999.0
        total_usd  = sum(o.get("pnl_usd", 0) for o in out)

        streak = 0
        if out:
            sign = 1 if _won(out[-1]) else -1
            for o in reversed(out):
                if _won(o) == (sign == 1):
                    streak += sign
                else:
                    break

        return {
            "trades":             len(out),
            "wins":               len(wins),
            "losses":             len(losses),
            "win_rate":           round(len(wins) / len(out) * 100, 1),
            "profit_factor":      pf,
            "total_r":            round(total_r, 2),
            "total_pnl_usd":      round(total_usd, 2),
            "start_balance":      round(self.stats_start_balance, 2),
            "paper_balance":      round(self._paper_balance, 2),
            "return_pct":         round((self._paper_balance / self.stats_start_balance - 1) * 100, 2)
                                  if self.stats_start_balance else 0.0,
            "streak":             streak,
            "pending":            len(self._pending),
            "total_signals":      total_fired,
            "signals_per_day":    self.signals_per_day(),
            "strategy_breakdown": self.strategy_stats(days=7),
            "recent":             out[-10:],
        }

