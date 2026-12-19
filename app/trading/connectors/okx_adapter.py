"""
OKX Adapter — production connector for OKX perpetual futures.

Implements both interfaces:
  1. BaseConnector (async, used by bot.py / run_bot.py)
  2. Synchronous execute() / fetch_open_position() (used by AdaptiveTradingBot)

Supports:
  - Hedge mode (posSide = long/short) required by OKX SWAP
  - Exchange-attached stop-loss on open orders (SL survives bot restart)
  - Retry + exponential backoff with jitter (network/rate-limit errors only)
  - Fatal-error fast-fail (auth, insufficient funds, invalid order)
  - Fill confirmation after order submission
  - Market data: OHLCV, ticker, balance
  - Async wrappers for bot.py compatibility

Environment variables (fallbacks when not passed directly):
    OKX_API_KEY
    OKX_API_SECRET
    OKX_API_PASSPHRASE
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import ccxt
import ccxt.async_support as ccxt_async

from .base import OHLCV, Balance, BaseConnector, OrderResult

logger = logging.getLogger("okx_adapter")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO)


# ── Error classification ──────────────────────────────────────────────────────

_FATAL_SYNC = (
    ccxt.AuthenticationError,
    ccxt.PermissionDenied,
    ccxt.InvalidOrder,
    ccxt.InsufficientFunds,
    ccxt.BadRequest,
    ccxt.AccountSuspended,
)

_RETRYABLE_SYNC = (
    ccxt.NetworkError,
    ccxt.ExchangeNotAvailable,
    ccxt.RateLimitExceeded,
    ccxt.DDoSProtection,
)

_FATAL_ASYNC = (
    ccxt_async.AuthenticationError,
    ccxt_async.PermissionDenied,
    ccxt_async.InvalidOrder,
    ccxt_async.InsufficientFunds,
    ccxt_async.BadRequest,
    ccxt_async.AccountSuspended,
)

_RETRYABLE_ASYNC = (
    ccxt_async.NetworkError,
    ccxt_async.ExchangeNotAvailable,
    ccxt_async.RateLimitExceeded,
    ccxt_async.DDoSProtection,
)


# ── OKX Adapter ───────────────────────────────────────────────────────────────

class OKXAdapter(BaseConnector):
    """
    Full OKX perpetual futures adapter.

    Async path (bot.py):
        adapter = OKXAdapter(api_key=..., api_secret=..., api_passphrase=..., paper=False)
        candles = await adapter.fetch_ohlcv("BTC/USDT:USDT", "15m", 300)
        result  = await adapter.create_order("BTC/USDT:USDT", "buy", 1.0, sl=..., position_side="LONG")

    Sync path (AdaptiveTradingBot):
        result = adapter.execute("OPEN_LONG", {"entry": ..., "sl": ..., "size": ...})
        pos    = adapter.fetch_open_position("BTC/USDT:USDT")
    """

    DEFAULT_TD_MODE    = "cross"
    MAX_RETRIES        = 5
    BASE_DELAY         = 1.0     # seconds
    MAX_DELAY          = 30.0    # seconds
    FILL_POLL_INTERVAL = 0.5     # seconds between fill-check polls
    FILL_POLL_TIMEOUT  = 15.0    # seconds before giving up on fill confirmation

    def __init__(
        self,
        api_key:        Optional[str] = None,
        api_secret:     Optional[str] = None,
        api_passphrase: Optional[str] = None,
        paper:          bool           = True,   # True = demo/sandbox
        td_mode:        str            = DEFAULT_TD_MODE,
        symbol:         Optional[str]  = None,   # default symbol for sync path
        max_retries:    int            = MAX_RETRIES,
        base_delay:     float          = BASE_DELAY,
        max_delay:      float          = MAX_DELAY,
        leverage:       int            = 10,
    ):
        super().__init__(
            api_key    = api_key    or os.environ.get("OKX_API_KEY",        ""),
            api_secret = api_secret or os.environ.get("OKX_API_SECRET",     ""),
            paper      = paper,
        )
        self._passphrase = api_passphrase or os.environ.get("OKX_API_PASSPHRASE", "")
        self.td_mode     = td_mode
        self.symbol      = symbol
        self.max_retries = max_retries
        self.base_delay  = base_delay
        self.max_delay   = max_delay
        self.leverage    = leverage
        self._swap_ready_symbols: set = set()  # symbols that have had leverage/mode set

        cfg = {
            "apiKey":          self.api_key,
            "secret":          self.api_secret,
            "password":        self._passphrase,
            "enableRateLimit": True,
            "options":         {"defaultType": "swap"},
        }

        # Sync exchange (for AdaptiveTradingBot / synchronous path)
        self._ex: ccxt.okx = ccxt.okx(cfg)

        # Async exchange (for bot.py / BaseConnector path)
        self._aex: ccxt_async.okx = ccxt_async.okx(cfg)

        if paper:
            self._ex.set_sandbox_mode(True)
            self._aex.set_sandbox_mode(True)
            logger.warning("[OKX] Sandbox/demo mode — orders go to OKX demo trading")

    # ── Sync retry wrapper ───────────────────────────────────────────────────

    def _call(self, fn, *args, label: str = "", **kwargs):
        """Synchronous call with retry/backoff."""
        name = label or getattr(fn, "__name__", str(fn))
        for attempt in range(1, self.max_retries + 2):
            try:
                return fn(*args, **kwargs)
            except _FATAL_SYNC as e:
                logger.error("[OKX][FATAL] %s: %s", name, e)
                raise
            except _RETRYABLE_SYNC as e:
                if attempt > self.max_retries:
                    logger.error("[OKX][EXHAUSTED] %s after %d retries: %s",
                                 name, self.max_retries, e)
                    raise
                delay = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
                delay += random.uniform(0, delay * 0.1)
                logger.warning("[OKX][RETRY %d/%d] %s: %s — wait %.1fs",
                               attempt, self.max_retries, name, e, delay)
                time.sleep(delay)
            except ccxt.ExchangeError as e:
                logger.error("[OKX][ERROR] %s unexpected: %s", name, e)
                raise

    # ── Async retry wrapper ──────────────────────────────────────────────────

    async def _acall(self, fn, *args, label: str = "", **kwargs):
        """Asynchronous call with retry/backoff."""
        name = label or getattr(fn, "__name__", str(fn))
        for attempt in range(1, self.max_retries + 2):
            try:
                return await fn(*args, **kwargs)
            except _FATAL_ASYNC as e:
                logger.error("[OKX][FATAL] %s: %s", name, e)
                raise
            except _RETRYABLE_ASYNC as e:
                if attempt > self.max_retries:
                    logger.error("[OKX][EXHAUSTED] %s after %d retries: %s",
                                 name, self.max_retries, e)
                    raise
                delay = min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)
                delay += random.uniform(0, delay * 0.1)
                logger.warning("[OKX][RETRY %d/%d] %s: %s — wait %.1fs",
                               attempt, self.max_retries, name, e, delay)
                await asyncio.sleep(delay)
            except ccxt_async.ExchangeError as e:
                logger.error("[OKX][ERROR] %s unexpected: %s", name, e)
                raise

    # ────────────────────────────────────────────────────────────────────────
    # BaseConnector  (async interface — used by bot.py)
    # ────────────────────────────────────────────────────────────────────────

    async def fetch_ohlcv(self, symbol: str, timeframe: str = "1h",
                          limit: int = 200) -> List[OHLCV]:
        if self.paper:
            return []
        raw = await self._acall(
            self._aex.fetch_ohlcv, symbol, timeframe, None, limit,
            label=f"fetch_ohlcv({symbol},{timeframe})",
        )
        return [
            OHLCV(
                timestamp=int(bar[0]),
                open=float(bar[1]),
                high=float(bar[2]),
                low=float(bar[3]),
                close=float(bar[4]),
                volume=float(bar[5]),
            )
            for bar in raw
        ]

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        if self.paper:
            return {}
        return await self._acall(
            self._aex.fetch_ticker, symbol,
            label=f"fetch_ticker({symbol})",
        )

    async def create_order(
        self,
        symbol:        str,
        side:          str,          # "buy" | "sell"
        amount:        float,
        order_type:    str           = "market",
        price:         Optional[float] = None,
        tp:            Optional[float] = None,
        sl:            Optional[float] = None,
        position_side: str            = "LONG",   # "LONG" | "SHORT"
    ) -> OrderResult:
        """
        Async order placement with optional exchange-attached SL.
        position_side: OKX hedge-mode posSide ("long" | "short").
        """
        if self.paper:
            return self._paper_order(symbol, side, amount, price or 0.0)

        pos_side = position_side.lower()
        params: Dict[str, Any] = {
            "tdMode":  self.td_mode,
            "posSide": pos_side,
        }
        if sl is not None:
            params["stopLoss"] = {"triggerPrice": str(sl), "type": "market"}
        if tp is not None:
            params["takeProfit"] = {"triggerPrice": str(tp), "type": "market"}

        amount_str = float(await self._acall(
            self._aex.amount_to_precision, symbol, amount,
            label="amount_to_precision",
        ) or amount)

        raw = await self._acall(
            self._aex.create_order,
            symbol, order_type, side, amount_str, price, params,
            label=f"create_order({symbol},{side},{pos_side})",
        )
        order_id = raw.get("id", "")
        logger.info("[OKX] %s %s %s qty=%.4f order_id=%s",
                    "OPEN" if "open" not in side else "CLOSE",
                    pos_side.upper(), symbol, amount_str, order_id)

        # Confirm fill
        filled, fill_price = await self._await_fill_async(symbol, order_id)
        return OrderResult(
            order_id  = order_id,
            symbol    = symbol,
            side      = side,
            amount    = amount_str,
            price     = fill_price,
            filled    = filled,
            status    = "closed" if filled > 0 else "open",
            timestamp = int(raw.get("timestamp") or time.time() * 1000),
        )

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        if self.paper:
            return True
        try:
            await self._acall(
                self._aex.cancel_order, order_id, symbol,
                label=f"cancel_order({order_id})",
            )
            return True
        except Exception as e:
            logger.error("[OKX] cancel_order %s failed: %s", order_id, e)
            return False

    async def fetch_open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        if self.paper:
            return self._paper_orders[:]
        raw = await self._acall(
            self._aex.fetch_open_orders, symbol,
            label="fetch_open_orders",
        )
        return [self._to_order_result(o) for o in raw]

    async def fetch_balance(self) -> List[Balance]:
        if self.paper:
            return [Balance("USDT", 10_000, 0, 10_000)]
        raw = await self._acall(self._aex.fetch_balance, label="fetch_balance")
        out = []
        for asset, info in (raw or {}).items():
            if isinstance(info, dict) and "free" in info:
                out.append(Balance(
                    asset=asset,
                    free=float(info.get("free")  or 0),
                    used=float(info.get("used")  or 0),
                    total=float(info.get("total") or 0),
                ))
        return out

    async def close(self):
        """Close the async ccxt session. Call on shutdown."""
        try:
            await self._aex.close()
        except Exception:
            pass

    # ────────────────────────────────────────────────────────────────────────
    # Synchronous interface — used by AdaptiveTradingBot
    # ────────────────────────────────────────────────────────────────────────

    def execute(self, order_type: str, trade_info: Dict[str, Any]) -> Optional[Dict]:
        """
        Synchronous execution entry point for AdaptiveTradingBot.
        order_type: "OPEN_LONG" | "OPEN_SHORT" | "CLOSE_PARTIAL" | "CLOSE_FULL" | "AMEND_SL"
        """
        if order_type in ("OPEN_LONG", "OPEN_SHORT"):
            return self._sync_open(order_type, trade_info)
        if order_type in ("CLOSE_PARTIAL", "CLOSE_FULL"):
            return self._sync_close(order_type, trade_info)
        if order_type == "AMEND_SL":
            return self._sync_amend_sl(trade_info)
        logger.error("[OKX] Unknown order_type: %s", order_type)
        return None

    def fetch_open_position(self, symbol: Optional[str] = None) -> Optional[Dict]:
        """
        Return the first non-zero position for reconciliation.
        Returns the raw ccxt position dict, or None if flat.
        """
        sym = symbol or self.symbol
        if not sym:
            logger.warning("[OKX] fetch_open_position: no symbol provided")
            return None
        positions = self._call(
            self._ex.fetch_positions, [sym],
            label=f"fetch_positions({sym})",
        )
        for p in (positions or []):
            if float(p.get("contracts") or 0) != 0:
                return p
        return None

    def fetch_balance_usdt(self) -> float:
        """Return free USDT balance (sync)."""
        raw = self._call(self._ex.fetch_balance, label="fetch_balance_sync")
        return float((raw.get("USDT") or {}).get("free", 0) or 0)

    def fetch_closed_positions_history(
        self,
        since_ms: Optional[int] = None,
        symbols: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Real closed-trade history straight from OKX (GET
        /account/positions-history) — one row per full open→close round trip
        (every partial close along the way, e.g. a T1 + T2 split, is folded
        into a single row once the position is fully flat). 'realizedPnl' is
        OKX's own number (trading pnl + trading fee + funding fee, fee/funding
        already negative) — exactly what OKX shows for that position, so /stats
        never has to re-derive or can drift from it.
        Paginates back in time (cursor = oldest uTime seen so far) until a
        short page comes back or every remaining row is older than since_ms.
        """
        if self.paper:
            return []
        out: List[Dict[str, Any]] = []
        cursor_after = None
        for _ in range(20):  # 20*100=2000 rows — far more than this account will ever need
            params: Dict[str, Any] = {"instType": "SWAP"}
            if cursor_after:
                params["after"] = cursor_after
            page = self._call(
                self._ex.fetch_positions_history, None, None, 100, params,
                label="fetch_positions_history",
            )
            if not page:
                break
            out.extend(page)
            oldest = min(page, key=lambda p: p.get("lastUpdateTimestamp") or p.get("timestamp") or 0)
            oldest_ts = oldest.get("lastUpdateTimestamp") or oldest.get("timestamp") or 0
            cursor_after = (oldest.get("info") or {}).get("uTime")
            if len(page) < 100 or not cursor_after or (since_ms and oldest_ts < since_ms):
                break

        if since_ms:
            out = [p for p in out if (p.get("lastUpdateTimestamp") or p.get("timestamp") or 0) >= since_ms]
        if symbols:
            wanted = set(symbols)
            out = [p for p in out if p.get("symbol") in wanted]

        trades = [
            {
                "symbol": p.get("symbol"),
                "side": p.get("side"),
                "pnl": float(p.get("realizedPnl") or 0.0),
                "entry_price": float(p.get("entryPrice") or 0.0),
                "close_price": float(p.get("lastPrice") or 0.0),
                "open_ts": int(p.get("timestamp") or 0),
                "close_ts": int(p.get("lastUpdateTimestamp") or p.get("timestamp") or 0),
            }
            for p in out
        ]
        trades.sort(key=lambda t: t["close_ts"])
        return trades

    def fetch_best_close_price(
        self,
        symbol: str,
        since_ms: int,
        until_ms: Optional[int],
        direction: str,
    ) -> Optional[float]:
        """Most-FAVORABLE closing fill price for a position that lived in the
        [since_ms, until_ms] window — the MAX sell price for a LONG, the MIN
        buy price for a SHORT. This is what tells whether the runner actually
        reached T2: a position's average close price (OKX closeAvgPx) can't,
        because the larger T1 partial (60%) drags the average below T2 even
        when the 40% runner closed exactly at T2. Bounding by the position's
        own open/close timestamps isolates THIS position's closes from any
        earlier/later trade on the same symbol.
        Returns None on paper mode, fetch failure, or no matching fills — the
        caller then falls back to the average close price."""
        if self.paper:
            return None
        try:
            fills = self._call(
                self._ex.fetch_my_trades, symbol, since_ms, 100, {},
                label=f"fetch_my_trades({symbol})",
            )
        except Exception as e:
            logger.warning("[OKX] fetch_best_close_price(%s) failed: %s", symbol, e)
            return None
        close_side = "sell" if direction == "LONG" else "buy"
        hi = (until_ms + 5_000) if until_ms else None
        prices = [
            float(f["price"])
            for f in (fills or [])
            if f.get("side") == close_side and f.get("price")
            and (hi is None or float(f.get("timestamp") or 0) <= hi)
        ]
        if not prices:
            return None
        return max(prices) if direction == "LONG" else min(prices)

    def cancel_all_open_orders_sync(self, symbol: Optional[str] = None) -> None:
        sym = symbol or self.symbol
        orders = self._call(self._ex.fetch_open_orders, sym, label="fetch_open_orders_sync")
        for o in (orders or []):
            try:
                self._call(self._ex.cancel_order, o["id"], sym,
                           label=f"cancel_order({o['id']})")
            except Exception as e:
                logger.warning("[OKX] cancel order %s failed: %s", o["id"], e)

    # ── Sync internals ───────────────────────────────────────────────────────

    def _ensure_swap_ready(self, sym: str) -> None:
        """Set hedge mode + leverage for sym before first order. Cached per symbol.
        Mirrors BinanceConnector._ensure_swap_ready for the synchronous path."""
        if sym in self._swap_ready_symbols:
            return
        try:
            self._call(self._ex.set_position_mode, True,
                       label=f"set_position_mode(hedge)")
        except ccxt.ExchangeError as e:
            # OKX returns an error if already in hedge mode — not fatal
            logger.debug("[OKX] set_position_mode (already set?): %s", e)
        try:
            lev = self.leverage
            self._call(
                self._ex.set_leverage, lev, sym,
                {"mgnMode": self.td_mode, "posSide": "long"},
                label=f"set_leverage({lev}, {sym}, long)",
            )
            self._call(
                self._ex.set_leverage, lev, sym,
                {"mgnMode": self.td_mode, "posSide": "short"},
                label=f"set_leverage({lev}, {sym}, short)",
            )
        except Exception as e:
            logger.warning("[OKX] set_leverage warning for %s: %s", sym, e)
        self._swap_ready_symbols.add(sym)
        logger.info("[OKX] Swap ready: %s (hedge mode + %dx leverage set)", sym, self.leverage)

    def _get_ct_val(self, sym: str) -> float:
        """Return contract size (ctVal) for a SWAP symbol — 1 contract = ctVal base coin.
        E.g. BTC/USDT:USDT → ctVal=0.01, so 1 contract = 0.01 BTC."""
        try:
            if not self._ex.markets:
                self._ex.load_markets()
            mkt  = self._ex.markets.get(sym, {})
            info = mkt.get("info", {})
            val  = float(info.get("ctVal") or mkt.get("contractSize") or 1)
            return val if val > 0 else 1.0
        except Exception as e:
            logger.warning("[OKX] _get_ct_val(%s) failed, defaulting to 1: %s", sym, e)
            return 1.0

    def _sync_open(self, order_type: str, trade_info: Dict[str, Any]) -> Dict:
        sym      = self.symbol or trade_info.get("symbol", "")
        side     = "buy"  if order_type == "OPEN_LONG" else "sell"
        pos_side = "long" if order_type == "OPEN_LONG" else "short"

        # Ensure hedge mode and leverage are configured before first order per symbol
        self._ensure_swap_ready(sym)

        # Convert base-currency coin quantity → OKX contracts (bot computes size in coins)
        ct_val         = self._get_ct_val(sym)
        raw_contracts  = float(trade_info["size"]) / ct_val
        contracts      = max(1, int(raw_contracts))
        amount         = float(self._ex.amount_to_precision(sym, contracts))

        # [RISK-FLOOR VISIBILITY] The exchange's 1-contract minimum can force a
        # position larger than the risk-based calc intended (e.g. small balance
        # + high-priced symbol → calculated size < 1 contract). When that
        # happens, actual risk taken exceeds the configured ADAPTIVE_RISK_PCT —
        # log it so this is visible instead of silently distorting risk.
        if raw_contracts < 1.0 and raw_contracts > 0:
            overshoot = (1.0 / raw_contracts - 1.0) * 100
            logger.warning(
                "[OKX] %s: risk-calc wanted %.3f contracts, floored to 1 "
                "(actual risk ≈ +%.0f%% over target — balance may be too small "
                "for this symbol's minimum lot at the configured risk %%)",
                sym, raw_contracts, overshoot,
            )

        params: Dict[str, Any] = {
            "tdMode":  self.td_mode,
            "posSide": pos_side,
        }
        sl = trade_info.get("sl")
        if sl is not None:
            params["stopLoss"] = {"triggerPrice": str(sl), "type": "market"}

        # Attach TP2 (the final/full-size target) as a real exchange-side order
        # so the position is protected even if the bot goes offline. TP1's 50%
        # partial close stays bot-managed — OKX's attach mechanism only supports
        # one take-profit leg per order, tied to the full position size, so it
        # can't express a partial-size leg. reduceOnly semantics mean this TP2
        # order safely closes whatever remains even after the bot's own TP1
        # partial close has already reduced the position.
        tp2 = trade_info.get("tp2")
        if tp2 is not None:
            params["takeProfit"] = {"triggerPrice": str(tp2), "type": "market"}

        raw = self._call(
            self._ex.create_order,
            sym, "market", side, amount, None, params,
            label=f"OPEN_{pos_side.upper()}({sym})",
        )
        order_id = raw.get("id", "")
        logger.info("[OKX] OPEN %s %s qty=%.4f SL=%s TP2=%s → order_id=%s",
                    pos_side.upper(), sym, amount, sl, tp2, order_id)

        filled, fill_price, fill_fields = self._await_fill_sync(sym, order_id)
        raw["_filled"]       = filled
        raw["_fill_price"]   = fill_price
        raw["_filled_coins"] = filled * ct_val   # actual size in coins for bot accounting
        # [OKX FILL DATA] entry-side avgPx/fee — stashed so the bot can later
        # allocate this fee proportionally across each partial close.
        raw["_entry_avg_px"] = fill_fields.get("avg_px") or fill_price
        raw["_entry_fee"]    = fill_fields.get("fee", 0.0)
        raw["_entry_fee_ccy"] = fill_fields.get("fee_ccy", "")
        # [REAL SIZE/MARGIN] Ground truth for Telegram — the exchange's
        # 1-contract minimum can round the requested size up a lot (small
        # balance + high-priced symbol), so these must come from the actual
        # fill, not the pre-fill request.
        raw["_entry_order_value"] = raw["_filled_coins"] * raw["_entry_avg_px"]
        raw["_entry_margin"] = raw["_entry_order_value"] / max(self.leverage, 1)

        # [SL AMEND] Locate the attached SL/TP algo order's id so later ladder
        # SL-ratchets (T1-T3) can amend the REAL exchange-side stop, not just
        # the bot's local one. Best-effort: OKX creates this as a derived algo
        # order a moment after the parent fills, so poll briefly. If it can't
        # be found, the position keeps its original (wider) exchange SL as
        # protection — local price-protection remains the fallback either way.
        raw["_sl_algo_id"] = None
        if sl is not None and filled > 0:
            for _ in range(3):
                algo_id = self._find_attached_sl_algo_id(sym, pos_side)
                if algo_id:
                    raw["_sl_algo_id"] = algo_id
                    break
                time.sleep(0.5)
            if not raw["_sl_algo_id"]:
                logger.warning(
                    "[OKX] %s: could not locate attached SL algo order after "
                    "open — SL ratchets will only update locally; exchange "
                    "keeps the original wider SL as a fallback.", sym,
                )
        return raw

    def _find_attached_algo_row(self, sym: str, pos_side: str) -> Optional[Dict[str, Any]]:
        """
        Find the raw SL/TP algo order OKX creates when a position is opened
        with attached stopLoss+takeProfit params (attachAlgoOrds) — it
        becomes a single 'oco'-type algo order once the parent order fills.
        Shared by _find_attached_sl_algo_id (amending the SL as the ladder
        ratchets) and fetch_attached_sl_tp (recovering the real risk distance
        for reconcile_with_exchange, instead of guessing one).
        """
        try:
            inst_id = self._ex.market(sym)["id"]
            raw = self._call(
                self._ex.privateGetTradeOrdersAlgoPending,
                {"instId": inst_id, "ordType": "oco"},
                label=f"orders_algo_pending({sym})",
            )
            rows = (raw or {}).get("data") or []
            matches = [r for r in rows if r.get("posSide", pos_side) == pos_side]
            if not matches:
                return None
            matches.sort(key=lambda r: int(r.get("cTime") or 0), reverse=True)
            return matches[0]
        except Exception as e:
            logger.warning(
                "[OKX] could not locate attached SL/TP algo order for %s: %s",
                sym, e,
            )
            return None

    def _find_attached_sl_algo_id(self, sym: str, pos_side: str) -> Optional[str]:
        """Needed so a later ladder SL-ratchet (T1-T3) can amend the attached
        order's trigger price instead of leaving the exchange-side stop at
        its original, wider level for the whole trade."""
        row = self._find_attached_algo_row(sym, pos_side)
        return row.get("algoId") if row else None

    def fetch_attached_sl_tp(self, sym: str, pos_side: str) -> Optional[Dict[str, float]]:
        """
        Read back the REAL SL/TP trigger prices currently attached on the
        exchange for an open position. Used by reconcile_with_exchange to
        recover the true risk distance for a position adopted after local
        state was lost (e.g. a restart without persistent state) — without
        this, reconcile has no way to know the original SL and has to guess
        an arbitrary placeholder, corrupting every ladder level derived from
        it for the rest of that trade.
        """
        row = self._find_attached_algo_row(sym, pos_side)
        if not row:
            return None
        sl = float(row.get("slTriggerPx") or 0) or None
        if sl is None:
            return None
        tp = float(row.get("tpTriggerPx") or 0) or None
        return {"sl": sl, "tp": tp, "algo_id": row.get("algoId")}

    def _sync_amend_sl(self, trade_info: Dict[str, Any]) -> Dict:
        """
        Amend the exchange-attached SL trigger price in place (OKX
        amend-algo-order), so the real stop on the exchange tracks the bot's
        local SL ratchet (T1-T3) instead of staying at the original wider
        level for the whole trade. Only the SL leg is touched — the TP leg
        (T4/TP2, fixed for the whole trade) is left alone by omitting the
        newTp* fields, which OKX's amend endpoint treats as "leave unchanged".
        Raises on failure (network/exchange error) — the caller treats an
        amend failure as non-fatal (unlike OPEN/CLOSE, this never flips the
        bot to ERROR: the position stays protected by whichever SL is
        currently live on the exchange either way).
        """
        sym     = self.symbol or trade_info.get("symbol", "")
        algo_id = trade_info.get("sl_algo_id")
        new_sl  = trade_info.get("new_sl")
        if not algo_id or new_sl is None:
            logger.warning(
                "[OKX] AMEND_SL skipped for %s: missing algo_id/new_sl (algo_id=%s)",
                sym, algo_id,
            )
            return {"_amended": False}

        inst_id = self._ex.market(sym)["id"]
        sl_px   = self._ex.price_to_precision(sym, new_sl)
        resp = self._call(
            self._ex.privatePostTradeAmendAlgos,
            {
                "instId":         inst_id,
                "algoId":         str(algo_id),
                "newSlTriggerPx": str(sl_px),
                "newSlOrdPx":     "-1",   # market-type SL, matches how it was attached at open
            },
            label=f"AMEND_SL({sym})",
        )
        logger.info("[OKX] AMEND_SL %s algoId=%s newSL=%s → %s", sym, algo_id, sl_px, resp)
        return {"_amended": True, "_response": resp}

    def _sync_close(self, order_type: str, trade_info: Dict[str, Any]) -> Dict:
        sym       = self.symbol or trade_info.get("symbol", "")
        direction = trade_info.get("direction", "LONG")
        side      = "sell" if direction == "LONG" else "buy"
        pos_side  = "long" if direction == "LONG" else "short"

        # Ensure hedge mode/leverage set (idempotent) before close
        self._ensure_swap_ready(sym)

        # Convert coin quantity → OKX contracts.
        # CLOSE_FULL uses the exchange's LIVE contract count, not the local
        # coin figure — int() truncation at open + partial-close truncation
        # otherwise drifts (e.g. open int(3.5)=3, TP1 closes int(1.75)=1,
        # final close int(1.75)=1 → 1 contract orphaned live on the exchange).
        # Partials use round() (min 1) instead of truncation for the same reason.
        ct_val        = self._get_ct_val(sym)
        raw_contracts = float(trade_info["size"]) / ct_val
        if order_type == "CLOSE_FULL":
            live = None
            try:
                live = self.fetch_open_position(sym)
            except Exception as e:
                logger.warning("[OKX] %s: live-position lookup for CLOSE_FULL failed: %s", sym, e)
            live_contracts = float((live or {}).get("contracts") or 0)
            if live_contracts > 0:
                contracts = live_contracts
            elif live is not None:
                # Position already flat — an exchange-side TP/SL beat us to it.
                logger.warning(
                    "[OKX] %s: CLOSE_FULL requested but exchange is already flat "
                    "(exchange-side TP/SL fired first) — skipping duplicate close.",
                    sym,
                )
                return {"id": "", "_filled": 0.0, "_fill_price": 0.0, "_already_flat": True}
            else:
                contracts = max(1, round(raw_contracts))
        else:
            contracts = max(1, round(raw_contracts))
        amount        = float(self._ex.amount_to_precision(sym, contracts))

        # [RISK-FLOOR VISIBILITY] A PARTIAL close (e.g. TP1's 50%) on a
        # minimum-lot position (1 contract) can't be split at the exchange's
        # integer-contract resolution — flooring back up to 1 contract closes
        # the ENTIRE remaining position instead of the intended fraction. The
        # bot's local accounting (remaining_size, realized_pnl) still reflects
        # the intended partial until the next periodic reconciliation (every
        # 5 min) corrects it against the real (now-flat) exchange position.
        if order_type == "CLOSE_PARTIAL" and raw_contracts < 1.0 and raw_contracts > 0:
            logger.warning(
                "[OKX] %s: PARTIAL close wanted %.3f contracts, floored to 1 "
                "— this closes the FULL remaining position, not the intended "
                "partial. Local PnL/remaining_size will be corrected by the "
                "next reconciliation pass.",
                sym, raw_contracts,
            )

        params = {"tdMode": self.td_mode, "posSide": pos_side, "reduceOnly": True}

        try:
            raw = self._call(
                self._ex.create_order,
                sym, "market", side, amount, None, params,
                label=f"CLOSE_{pos_side.upper()}({sym})",
            )
        except ccxt.InvalidOrder as e:
            # Reduce-only on a flat position → the exchange-attached TP/SL
            # already closed it between our poll and this order. Not an error:
            # report already-flat so the bot finalizes its local close instead
            # of locking itself into ERROR.
            msg = str(e)
            if any(code in msg for code in ("51169", "51023", "51000")) \
                    or "position" in msg.lower():
                logger.warning(
                    "[OKX] %s: close rejected — position already flat "
                    "(exchange-side TP/SL fired first): %s", sym, msg[:180],
                )
                return {"id": "", "_filled": 0.0, "_fill_price": 0.0, "_already_flat": True}
            raise
        order_id = raw.get("id", "")
        logger.info("[OKX] CLOSE(%s) %s %s qty=%.4f → order_id=%s",
                    trade_info.get("reason", ""), pos_side.upper(), sym, amount, order_id)

        filled, fill_price, fill_fields = self._await_fill_sync(sym, order_id)
        raw["_filled"]     = filled
        raw["_fill_price"] = fill_price
        # [OKX FILL DATA] ground truth for this close, used by the bot to
        # build the Telegram Net PnL figure instead of its own pre-fill
        # estimate (computed from the last candle close before the market
        # order actually executed) — see Net PnL formula in _close_position.
        raw["_exit_avg_px"]    = fill_fields.get("avg_px") or fill_price
        # NOTE: OKX's raw fillSz (like ccxt's `filled`) is in CONTRACTS for a
        # SWAP instrument, not base-currency coins — convert with ct_val the
        # same way _sync_open converts _filled_coins, rather than trusting
        # fillSz's units directly.
        raw["_exit_fill_sz"]   = filled * ct_val
        raw["_exit_fee"]       = fill_fields.get("fee", 0.0)
        raw["_exit_fee_ccy"]   = fill_fields.get("fee_ccy", "")
        if fill_fields.get("realized_pnl") is not None:
            raw["_realized_pnl"] = fill_fields["realized_pnl"]
        return raw

    # ── Fill confirmation ────────────────────────────────────────────────────

    @staticmethod
    def _extract_fill_fields(order: Dict[str, Any]) -> Dict[str, Any]:
        """
        Pull OKX's own post-fill figures out of a ccxt order dict — avgPx,
        fillSz, fee, realized pnl — straight from the raw OKX v5 fields in
        order['info'] (avgPx/fillSz/fee/pnl), falling back to ccxt's unified
        fields (average/filled/fee.cost) when the raw ones are absent. These
        are ground truth from the exchange, not the bot's own pre-fill
        estimate computed from the last candle close — Telegram alerts use
        this instead of that estimate whenever it's available.

        OKX reports `fee` as a negative number (a debit) — normalize to a
        positive cost. `pnl` is OKX's own realized-PnL calc for this fill
        (uses their server-side average cost basis) and is only meaningful
        on a reduce-only/closing order; it's "0" on an opening fill.
        """
        info = order.get("info") or {}
        avg_px = float(info.get("avgPx") or order.get("average") or order.get("price") or 0.0)
        fill_sz = float(info.get("fillSz") or order.get("filled") or 0.0)
        fee_raw = info.get("fee")
        if fee_raw is not None:
            fee = abs(float(fee_raw))
            fee_ccy = info.get("feeCcy") or ""
        else:
            fee_info = order.get("fee") or {}
            fee = abs(float(fee_info.get("cost") or 0.0))
            fee_ccy = fee_info.get("currency") or ""
        pnl_raw = info.get("pnl")
        realized_pnl = float(pnl_raw) if pnl_raw not in (None, "") else None
        return {
            "avg_px": avg_px, "fill_sz": fill_sz,
            "fee": fee, "fee_ccy": fee_ccy,
            "realized_pnl": realized_pnl,
        }

    def _fetch_order_fill_fee(self, symbol: str, order_id: str, order_timestamp: int = 0) -> Optional[Dict[str, Any]]:
        """Fallback to OKX trade fills when order summary omits fee or realized fill PnL."""
        try:
            since = max(0, int(order_timestamp or (time.time() * 1000)) - 60_000)
            fills = self._call(
                self._ex.fetch_my_trades, symbol, since, 100, {"ordId": str(order_id)},
                label=f"fetch_my_trades_fee({symbol},{order_id})",
            )
            matched = []
            for trade in fills or []:
                info = trade.get("info") or {}
                if str(trade.get("order") or info.get("ordId") or "") != str(order_id):
                    continue
                fee_info = trade.get("fee") or {}
                cost = fee_info.get("cost")
                currency = fee_info.get("currency") or ""
                if cost is None:
                    raw_fee = info.get("fee")
                    if raw_fee not in (None, ""):
                        cost = abs(float(raw_fee)); currency = info.get("feeCcy") or currency
                pnl_raw = info.get("fillPnl")
                if pnl_raw in (None, ""): pnl_raw = info.get("pnl")
                matched.append({
                    "fee": abs(float(cost or 0.0)) if cost is not None else None,
                    "fee_ccy": str(currency or "").upper(),
                    "realized_pnl": float(pnl_raw) if pnl_raw not in (None, "") else None,
                })
            if not matched:
                return None
            currencies = {item["fee_ccy"] for item in matched if item["fee"] is not None and item["fee_ccy"]}
            fee_known = all(item["fee"] is not None for item in matched) and len(currencies) == 1
            pnl_values = [item["realized_pnl"] for item in matched if item["realized_pnl"] is not None]
            return {
                "fee": sum(item["fee"] or 0.0 for item in matched) if fee_known else None,
                "fee_ccy": next(iter(currencies)) if fee_known else "",
                "realized_pnl": sum(pnl_values) if pnl_values else None,
            }
        except Exception as exc:
            logger.warning("[OKX] fill-fee fallback failed for %s order=%s: %s", symbol, order_id, exc)
            return None

    def _await_fill_sync(self, symbol: str,
                         order_id: str) -> Tuple[float, float, Dict[str, Any]]:
        """Poll order status until filled or timeout.
        Returns (filled_qty, avg_price, fill_fields) — fill_fields is
        _extract_fill_fields()'s dict (avg_px/fill_sz/fee/fee_ccy/realized_pnl),
        {} on timeout/no-fill."""
        if not order_id:
            return 0.0, 0.0, {}
        deadline = time.monotonic() + self.FILL_POLL_TIMEOUT
        while time.monotonic() < deadline:
            try:
                o = self._call(
                    self._ex.fetch_order, order_id, symbol,
                    label=f"fetch_order({order_id})",
                )
                status = o.get("status", "")
                filled = float(o.get("filled") or 0)
                price  = float(o.get("average") or o.get("price") or 0)
                if status == "closed" or filled > 0:
                    fields = self._extract_fill_fields(o)
                    if not fields.get("fee_ccy") or fields.get("realized_pnl") is None or fields.get("realized_pnl") == 0.0:
                        fallback_fee = self._fetch_order_fill_fee(symbol, order_id, int(o.get("timestamp") or 0))
                        if fallback_fee:
                            if not fields.get("fee_ccy") and fallback_fee.get("fee_ccy"):
                                fields["fee"] = fallback_fee.get("fee", 0.0)
                                fields["fee_ccy"] = fallback_fee["fee_ccy"]
                            if fields.get("realized_pnl") is None and fallback_fee.get("realized_pnl") is not None:
                                fields["realized_pnl"] = fallback_fee["realized_pnl"]
                    return filled, price, fields
                if status == "canceled":
                    logger.warning("[OKX] order %s was canceled", order_id)
                    return 0.0, 0.0, {}
            except Exception as e:
                logger.debug("[OKX] fill poll error (order=%s): %s", order_id, e)
            time.sleep(self.FILL_POLL_INTERVAL)
        logger.warning("[OKX] fill confirmation timeout for order %s", order_id)
        return 0.0, 0.0, {}

    async def _await_fill_async(self, symbol: str,
                                 order_id: str) -> Tuple[float, float]:
        """Async version of fill polling."""
        if not order_id:
            return 0.0, 0.0
        deadline = time.monotonic() + self.FILL_POLL_TIMEOUT
        while time.monotonic() < deadline:
            try:
                o = await self._acall(
                    self._aex.fetch_order, order_id, symbol,
                    label=f"fetch_order({order_id})",
                )
                status = o.get("status", "")
                filled = float(o.get("filled") or 0)
                price  = float(o.get("average") or o.get("price") or 0)
                if status == "closed" or filled > 0:
                    return filled, price
                if status == "canceled":
                    logger.warning("[OKX] order %s was canceled", order_id)
                    return 0.0, 0.0
            except Exception as e:
                logger.debug("[OKX] fill poll error (order=%s): %s", order_id, e)
            await asyncio.sleep(self.FILL_POLL_INTERVAL)
        logger.warning("[OKX] fill confirmation timeout for order %s", order_id)
        return 0.0, 0.0

    # ── Paper mode helpers ───────────────────────────────────────────────────

    def _paper_order(self, symbol: str, side: str,
                     amount: float, price: float) -> OrderResult:
        oid = f"paper-{int(time.time()*1000)}"
        r = OrderResult(
            order_id=oid, symbol=symbol, side=side,
            amount=amount, price=price, filled=amount,
            status="closed",
        )
        logger.info("[OKX][PAPER] %s %s qty=%.4f @ %.4f → %s", side, symbol, amount, price, oid)
        return r

    @staticmethod
    def _to_order_result(raw: Dict) -> OrderResult:
        return OrderResult(
            order_id  = raw.get("id", ""),
            symbol    = raw.get("symbol", ""),
            side      = raw.get("side", ""),
            amount    = float(raw.get("amount") or 0),
            price     = float(raw.get("price")  or 0),
            filled    = float(raw.get("filled") or 0),
            status    = raw.get("status", "open"),
            timestamp = int(raw.get("timestamp") or time.time() * 1000),
        )
