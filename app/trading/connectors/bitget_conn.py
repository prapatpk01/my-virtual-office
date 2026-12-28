"""Bitget Classic USDT-M Futures connector.

This connector uses Bitget Classic V2 futures endpoints. It is separate from
the legacy OKX/Binance connector so exchange-specific semantics stay isolated.
"""
import asyncio
import hashlib
import logging
import uuid
from typing import Optional

from .binance_conn import BinanceConnector
from .base import OrderResult

logger = logging.getLogger("bitget_conn")


class BitgetConnector(BinanceConnector):
    """Bitget Classic USDT-M perpetual connector (hedge mode supported)."""

    strict_exchange_protection = True
    PRODUCT_TYPE = "USDT-FUTURES"
    MARGIN_COIN = "USDT"

    def __init__(
        self, api_key: str = "", api_secret: str = "", passphrase: str = "",
        paper: bool = True, futures: bool = True, leverage: int = 20,
        hedge_mode: bool = True, margin_mode: str = "cross",
        demo_trading: bool = False, allow_live_trading: bool = False,
    ):
        if not paper and (not api_key or not api_secret or not passphrase):
            raise ValueError("Bitget requires API key, secret, and passphrase")
        if not paper and not demo_trading and not allow_live_trading:
            raise RuntimeError(
                "Live Bitget trading is locked. Validate with BITGET_DEMO_TRADING=true first; "
                "set BITGET_ALLOW_LIVE_TRADING=true only after demo verification."
            )
        if not futures:
            raise ValueError("BitgetConnector is configured for USDT-M Futures only")
        if margin_mode.lower() not in ("cross", "crossed"):
            raise ValueError("Bitget Classic migration requires MARGIN_MODE=cross")
        super().__init__(
            api_key=api_key, api_secret=api_secret, paper=paper,
            exchange_id="bitget", passphrase=passphrase, futures=True,
            leverage=leverage, hedge_mode=hedge_mode,
        )
        self._margin_mode = "crossed"
        self._demo_trading = bool(demo_trading)
        if self._demo_trading and not self.paper:
            self._exchange.set_sandbox_mode(True)
            logger.warning("[Bitget] DEMO TRADING enabled — orders route to the Bitget demo environment")

    def restore_paper_account(self, cash: float, ledger_positions: dict) -> None:
        """Mirror the durable paper ledger for synthetic fills; never touch LIVE."""
        if not self.paper:
            raise RuntimeError("Cannot restore paper accounting in LIVE mode")
        positions = {}
        total_margin = 0.0
        for key, p in ledger_positions.items():
            if p.get("paper_mode") is not True:
                continue
            symbol, _ = key.split("||", 1)
            direction = p["side"]
            direction = "long" if direction in ("long", "buy") else "short"
            amount, entry = float(p["amount"]), float(p["entry"])
            margin = amount * entry / float(p.get("leverage") or self._leverage)
            k = f"{symbol}|{direction}"
            old = positions.get(k)
            if old:
                size = old["amount"] + amount
                old["entry_price"] = (old["entry_price"]*old["amount"] + entry*amount)/size
                old["amount"], old["margin"] = size, old["margin"] + margin
            else:
                positions[k] = {"amount": amount, "entry_price": entry, "margin": margin}
            total_margin += margin
        self._paper_positions = positions
        self._paper_used = {"USDT": total_margin}
        self._paper_balance = {"USDT": cash - total_margin}

    @staticmethod
    def _map_hedge_order(side: str, pos_side: str) -> tuple[str, str]:
        """Return Classic V2 (side, tradeSide) for a hedge-mode order."""
        if pos_side not in ("long", "short"):
            raise ValueError("Bitget hedge-mode orders require pos_side long or short")
        opening_side = "buy" if pos_side == "long" else "sell"
        requested_side = str(side).lower()
        if requested_side not in ("buy", "sell"):
            raise ValueError(f"Unsupported order side: {side}")
        trade_side = "open" if requested_side == opening_side else "close"
        return opening_side, trade_side

    def _raw_symbol(self, symbol: str) -> str:
        return str(self._exchange.market(symbol)["id"]).upper()

    async def _private(self, path: str, method: str = "POST", params: dict = None):
        result = await self._exchange.request(path, ["private", "mix"], method, params or {})
        if isinstance(result, dict) and str(result.get("code", "00000")) != "00000":
            raise RuntimeError(
                f"Bitget {path} rejected request: {result.get('code')} {result.get('msg')}"
            )
        return result

    async def setup_futures(self, symbol: str) -> None:
        if self.paper or symbol in self._futures_setup_symbols:
            return
        common = {
            "symbol": self._raw_symbol(symbol),
            "productType": self.PRODUCT_TYPE,
            "marginCoin": self.MARGIN_COIN,
        }
        mode = "hedge_mode" if self._hedge_mode else "one_way_mode"
        # Read first so a restart with existing positions does not try to
        # change an already-correct account mode (Bitget rejects mode changes
        # while any product position/order is open).
        account = await self._private(
            "v2/mix/account/account", method="GET", params=common,
        )
        state = (account or {}).get("data") or {}
        if str(state.get("marginMode", "")).lower() != self._margin_mode:
            await self._private(
                "v2/mix/account/set-margin-mode",
                params={**common, "marginMode": self._margin_mode},
            )
        if str(state.get("posMode", "")).lower() != mode:
            await self._private(
                "v2/mix/account/set-position-mode",
                params={"productType": self.PRODUCT_TYPE, "posMode": mode},
            )
        current_leverage = float(state.get("crossedMarginLeverage") or 0)
        if abs(current_leverage - float(self._leverage)) > 1e-9:
            await self._private(
                "v2/mix/account/set-leverage",
                params={**common, "leverage": str(self._leverage)},
            )
        verified = await self._private(
            "v2/mix/account/account", method="GET", params=common,
        )
        verified_state = (verified or {}).get("data") or {}
        if str(verified_state.get("marginMode", "")).lower() != self._margin_mode:
            raise RuntimeError(f"Bitget margin mode verification failed for {symbol}: {verified_state.get('marginMode')}")
        if str(verified_state.get("posMode", "")).lower() != mode:
            raise RuntimeError(f"Bitget position mode verification failed: {verified_state.get('posMode')}")
        actual_leverage = float(verified_state.get("crossedMarginLeverage") or 0)
        if abs(actual_leverage - float(self._leverage)) > 1e-9:
            raise RuntimeError(f"Bitget leverage verification failed for {symbol}: expected {self._leverage}x, got {actual_leverage}x")
        self._futures_setup_symbols.add(symbol)
        logger.info(
            "[Bitget] futures configured %s margin=%s leverage=%sx position_mode=%s",
            symbol, self._margin_mode, self._leverage, mode,
        )

    async def create_order(
        self, symbol: str, side: str, amount: float,
        order_type: str = "market", price: Optional[float] = None,
        pos_side: Optional[str] = None, strategy_id: Optional[str] = None,
    ) -> OrderResult:
        if self.paper:
            return await self._paper_order(symbol, side, amount, order_type, price, pos_side)
        if not self._futures:
            raise RuntimeError("Bitget connector requires futures mode")
        await self.setup_futures(symbol)

        params = {
            "productType": self.PRODUCT_TYPE,
            "marginMode": self._margin_mode,
            "marginCoin": self.MARGIN_COIN,
            "clientOid": f"MSB-{self._strategy_token(strategy_id)}-ORD-{uuid.uuid4().hex[:8]}",
        }
        actual_side = side.lower()
        if self._hedge_mode:
            actual_side, trade_side = self._map_hedge_order(actual_side, pos_side)
            # Classic V2 hedge mode uses position direction as side for both
            # opening and closing; tradeSide distinguishes open from close.
            params["tradeSide"] = trade_side
        else:
            raise RuntimeError(
                "Bitget migration requires HEDGE_MODE=true; one-way mode is disabled"
            )

        send_amount = float(self._exchange.amount_to_precision(symbol, amount))
        order_price = price if order_type == "limit" else None
        raw = await self._exchange.create_order(
            symbol, order_type, actual_side, send_amount, order_price, params
        )
        order_id = str(raw.get("id") or uuid.uuid4())
        avg_px = raw.get("average") or raw.get("price") or 0.0
        filled = raw.get("filled") or 0.0
        fee_cost = 0.0
        realized_pnl = None
        status = raw.get("status") or "open"

        for attempt in range(4):
            try:
                fetched = await self._exchange.fetch_order(order_id, symbol)
                avg_px = fetched.get("average") or avg_px
                filled = fetched.get("filled") or filled
                status = fetched.get("status") or status
                fee = fetched.get("fee") or {}
                if fee.get("cost") is not None:
                    fee_cost = abs(float(fee["cost"]))
                elif fetched.get("fees"):
                    fee_cost = sum(abs(float(x.get("cost") or 0)) for x in fetched["fees"])
                info = fetched.get("info") or {}
                for key in ("totalProfits", "profit", "pnl", "realizedPnl"):
                    if info.get(key) not in (None, ""):
                        try:
                            realized_pnl = float(info[key])
                            break
                        except (TypeError, ValueError):
                            pass
                if status == "closed" and avg_px and filled:
                    break
            except Exception as exc:
                logger.debug("[Bitget] fetch_order retry %d for %s: %s", attempt + 1, order_id, exc)
            await asyncio.sleep(0.35)

        return OrderResult(
            order_id=order_id, symbol=symbol, side=actual_side, amount=amount,
            price=float(avg_px or price or 0.0),
            filled=float(filled or 0.0),
            status=status, fee=fee_cost, realized_pnl=realized_pnl,
        )

    @staticmethod
    def _strategy_token(strategy_id: Optional[str]) -> str:
        if not strategy_id:
            return "GLOBAL"
        return hashlib.sha1(str(strategy_id).encode("utf-8")).hexdigest()[:6].upper()

    async def _fetch_bot_plan_orders(
        self, symbol: str, pos_side: str, strategy_id: Optional[str] = None,
    ) -> list[dict]:
        response = await self._private(
            "v2/mix/order/orders-plan-pending", method="GET",
            params={
                "planType": "profit_loss", "productType": self.PRODUCT_TYPE,
                "symbol": self._raw_symbol(symbol), "limit": "100",
            },
        )
        rows = ((response or {}).get("data") or {}).get("entrustedList") or []
        out = []
        prefix = f"MSB-{self._strategy_token(strategy_id)}-"
        for row in rows:
            client_oid = str(row.get("clientOid") or "")
            row_side = str(row.get("posSide") or row.get("holdSide") or "").lower()
            if client_oid.startswith(prefix) and row_side in ("", pos_side, "net"):
                out.append(row)
        return out

    async def _cancel_plan_ids(
        self, symbol: str, plan_type: str, order_ids: list[dict],
    ) -> None:
        if not order_ids:
            return
        response = await self._private(
            "v2/mix/order/cancel-plan-order",
            params={
                "productType": self.PRODUCT_TYPE,
                "symbol": self._raw_symbol(symbol),
                "marginCoin": self.MARGIN_COIN,
                "planType": plan_type,
                "orderIdList": order_ids,
            },
        )
        failures = ((response or {}).get("data") or {}).get("failureList") or []
        actionable = [
            item for item in failures
            if str(item.get("errorMsg") or "").lower() not in ("notexistend", "not existed", "order does not exist")
        ]
        if actionable:
            raise RuntimeError(f"Bitget failed to cancel {plan_type} plans for {symbol}: {actionable}")

    async def _cancel_bot_plan_orders(
        self, symbol: str, pos_side: str, strategy_id: Optional[str] = None,
    ) -> None:
        rows = await self._fetch_bot_plan_orders(symbol, pos_side, strategy_id)
        grouped = {"loss_plan": [], "profit_plan": []}
        for row in rows:
            client_oid = str(row.get("clientOid") or "")
            plan_type = (
                "loss_plan" if "-SL-" in client_oid
                else "profit_plan" if "-TP-" in client_oid
                else None
            )
            if plan_type and row.get("orderId"):
                grouped[plan_type].append({"orderId": str(row["orderId"])})
        for plan_type, order_ids in grouped.items():
            await self._cancel_plan_ids(symbol, plan_type, order_ids)

    async def set_position_tpsl(
        self, symbol: str, pos_side: str, amount: float,
        sl: Optional[float] = None, tp: Optional[float] = None,
        strategy_id: Optional[str] = None,
    ) -> bool:
        if self.paper:
            return True
        if pos_side not in ("long", "short"):
            raise ValueError("Bitget TP/SL requires pos_side long or short")
        await self.setup_futures(symbol)

        if float(amount or 0) <= 0 and not sl and not tp:
            # Cancel only orders created by this bot; never remove a user's
            # unrelated manual TP/SL orders on the same symbol.
            await self._cancel_bot_plan_orders(symbol, pos_side, strategy_id)
            return True
        if float(amount or 0) > 0 and not sl:
            raise RuntimeError("Bitget live futures entries require an exchange-side stop loss")

        raw_symbol = self._raw_symbol(symbol)
        old_rows = await self._fetch_bot_plan_orders(symbol, pos_side, strategy_id)
        strategy_token = self._strategy_token(strategy_id)
        new_order_ids = {"loss_plan": [], "profit_plan": []}
        try:
            # Place replacement protection first. If placement fails, the old
            # bot-owned plans remain live; no unprotected gap is introduced.
            for plan_type, trigger, tag in (
                ("loss_plan", sl, "SL"), ("profit_plan", tp, "TP"),
            ):
                if trigger is None:
                    continue
                if float(trigger) <= 0:
                    raise ValueError(f"Invalid Bitget {plan_type} trigger: {trigger}")
                payload = {
                    "productType": self.PRODUCT_TYPE,
                    "symbol": raw_symbol,
                    "marginCoin": self.MARGIN_COIN,
                    "planType": plan_type,
                    "triggerPrice": self._exchange.price_to_precision(symbol, float(trigger)),
                    "triggerType": "mark_price",
                    "executePrice": "0",
                    "holdSide": pos_side,
                    "size": self._exchange.amount_to_precision(symbol, float(amount)),
                    "clientOid": f"MSB-{strategy_token}-{tag}-{uuid.uuid4().hex[:8]}",
                }
                placed = await self._private(
                    "v2/mix/order/place-tpsl-order", params=payload
                )
                order_id = ((placed or {}).get("data") or {}).get("orderId")
                if order_id:
                    new_order_ids[plan_type].append({"orderId": str(order_id)})
                logger.info(
                    "[Bitget TPSL] %s %s %s @ %s size=%s",
                    symbol, pos_side, plan_type, payload["triggerPrice"], payload["size"],
                )
            old_grouped = {"loss_plan": [], "profit_plan": []}
            for row in old_rows:
                client_oid = str(row.get("clientOid") or "")
                plan_type = (
                    "loss_plan" if "-SL-" in client_oid
                    else "profit_plan" if "-TP-" in client_oid
                    else None
                )
                if plan_type and row.get("orderId"):
                    old_grouped[plan_type].append({"orderId": str(row["orderId"])})
            for plan_type, order_ids in old_grouped.items():
                await self._cancel_plan_ids(symbol, plan_type, order_ids)
        except Exception:
            # If a replacement is only partially placed, remove those new
            # orders and preserve the previous protection. The bot's strict
            # protection handler will flatten the position if this update fails.
            for plan_type, order_ids in new_order_ids.items():
                if not order_ids:
                    continue
                try:
                    await self._cancel_plan_ids(symbol, plan_type, order_ids)
                except Exception as cancel_exc:
                    logger.critical(
                        "[Bitget TPSL] failed to cancel partial replacement orders %s (%s): %s",
                        symbol, plan_type, cancel_exc,
                    )
            raise
        return True

    async def _fetch_trigger_execution_tokens(
        self, symbol: Optional[str] = None,
    ) -> dict[str, str]:
        """Map exchange-generated close order IDs back to their strategy plan IDs."""
        params = {
            "planType": "profit_loss",
            "productType": self.PRODUCT_TYPE,
            "planStatus": "executed",
            "limit": "100",
        }
        if symbol:
            params["symbol"] = self._raw_symbol(symbol)
        try:
            response = await self._private(
                "v2/mix/order/orders-plan-history", method="GET", params=params,
            )
        except Exception as exc:
            logger.debug("[Bitget] trigger history lookup unavailable: %s", exc)
            return {}
        rows = ((response or {}).get("data") or {}).get("entrustedList") or []
        mapping = {}
        for row in rows:
            client_oid = str(row.get("clientOid") or "")
            execute_id = str(row.get("executeOrderId") or "")
            if execute_id and client_oid.startswith("MSB-"):
                parts = client_oid.split("-")
                if len(parts) > 2:
                    mapping[execute_id] = parts[1]
        return mapping

    async def fetch_positions_history(
        self, since: Optional[int] = None, limit: int = 100,
    ) -> list[dict]:
        """Aggregate Bitget Classic order history into completed hedge positions.

        Bitget exposes completed order/fill history rather than the same
        round-trip position-history shape used by OKX. This groups open and
        partial/final close orders by symbol + hedge side and emits a row only
        when the accumulated close size reaches the opened size.
        """
        if self.paper:
            return []
        records = []
        cursor = None
        max_pages = min(12, max(1, (max(int(limit), 1) * 4 + 99) // 100))
        for _ in range(max_pages):
            params = {"productType": self.PRODUCT_TYPE, "limit": "100"}
            if since:
                params["startTime"] = str(int(since))
            if cursor:
                params["idLessThan"] = str(cursor)
            response = await self._private(
                "v2/mix/order/orders-history", method="GET", params=params,
            )
            data = (response or {}).get("data") or {}
            rows = data.get("entrustedList") or []
            if not rows:
                break
            records.extend(rows)
            next_cursor = data.get("endId")
            if not next_cursor or len(rows) < 100 or str(next_cursor) == str(cursor):
                break
            cursor = next_cursor
        trigger_tokens = await self._fetch_trigger_execution_tokens()
        records.sort(key=lambda row: int(float(row.get("cTime") or 0)))

        close_sides = {
            "close", "reduce_close_long", "reduce_close_short",
            "burst_close_long", "burst_close_short",
            "offset_close_long", "offset_close_short",
            "delivery_close_long", "delivery_close_short",
            "dte_sys_adl_close_long", "dte_sys_adl_close_short",
        }
        active = {}
        completed = []

        def number(value, default=0.0):
            try:
                return float(value) if value not in (None, "") else default
            except (TypeError, ValueError):
                return default

        for row in records:
            if str(row.get("state") or row.get("status") or "").lower() != "filled":
                continue
            trade_side = str(row.get("tradeSide") or "").lower()
            if trade_side != "open" and trade_side not in close_sides:
                continue
            raw_symbol = str(row.get("symbol") or "").upper()
            pos_side = str(row.get("posSide") or "").lower()
            if not raw_symbol or pos_side not in ("long", "short"):
                continue
            try:
                symbol = self._exchange.safe_symbol(raw_symbol, marketType="swap")
            except Exception:
                symbol = raw_symbol
            qty = number(row.get("baseVolume"))
            if qty <= 0:
                continue
            px = number(row.get("priceAvg") or row.get("price"))
            fee = abs(number(row.get("fee")))
            if fee == 0:
                fee = sum(
                    abs(number(item.get("totalFee")))
                    for item in (row.get("feeDetail") or [])
                )
            pnl = number(row.get("totalProfits"))
            ts_open = int(number(row.get("cTime")))
            ts_close = int(number(row.get("uTime") or row.get("cTime")))
            client_oid = str(row.get("clientOid") or "")
            strategy_token = (
                client_oid.split("-")[1]
                if client_oid.startswith("MSB-") and len(client_oid.split("-")) > 2
                else trigger_tokens.get(str(row.get("orderId") or ""), "UNASSIGNED")
            )
            key = (symbol, pos_side, strategy_token)
            state = active.get(key)
            if trade_side == "open":
                if state is None:
                    state = {
                        "open_size": 0.0, "close_size": 0.0,
                        "entry_notional": 0.0, "close_notional": 0.0,
                        "fees": 0.0, "gross_pnl": 0.0,
                        "open_ts": ts_open, "close_ts": 0,
                        "lever": number(row.get("leverage")) or None,
                        "strategy_id": strategy_token,
                    }
                    active[key] = state
                state["entry_notional"] += px * qty
                state["open_size"] += qty
                state["fees"] += fee
                state["open_ts"] = min(state["open_ts"], ts_open) if state["open_ts"] else ts_open
                state["lever"] = number(row.get("leverage")) or state["lever"]
                continue

            if state is None:
                # History window may start after the opening order. Bitget's
                # posAvg still gives a usable average entry for this close.
                pos_avg = number(row.get("posAvg")) or px
                state = {
                    "open_size": qty, "close_size": 0.0,
                    "entry_notional": pos_avg * qty, "close_notional": 0.0,
                    "fees": 0.0, "gross_pnl": 0.0,
                    "open_ts": ts_open, "close_ts": 0,
                    "lever": number(row.get("leverage")) or None,
                    "strategy_id": strategy_token,
                }
                active[key] = state
            state["close_size"] += qty
            state["close_notional"] += px * qty
            state["fees"] += fee
            state["gross_pnl"] += pnl
            state["close_ts"] = max(state["close_ts"], ts_close)
            if state["close_size"] + 1e-10 >= state["open_size"]:
                entry_px = (
                    state["entry_notional"] / state["open_size"]
                    if state["open_size"] else 0.0
                )
                close_px = (
                    state["close_notional"] / state["close_size"]
                    if state["close_size"] else 0.0
                )
                completed.append({
                    "symbol": symbol, "side": pos_side,
                    "realized_pnl": round(state["gross_pnl"] - state["fees"], 6),
                    "open_ts": state["open_ts"], "close_ts": state["close_ts"],
                    "entry_px": entry_px, "close_px": close_px,
                    "size": round(state["close_size"], 8), "lever": state["lever"],
                    "strategy_id": state["strategy_id"],
                })
                active.pop(key, None)
        completed.sort(key=lambda item: item["close_ts"], reverse=True)
        return completed[:max(int(limit), 1)]

    async def fetch_closed_orders_raw(
        self, symbol: str, since: Optional[int] = None, limit: int = 100,
    ) -> list[dict]:
        """Normalize Bitget Classic V2 order history for close-fill accounting."""
        if self.paper:
            return []
        response = await self._private(
            "v2/mix/order/orders-history", method="GET",
            params={
                "productType": self.PRODUCT_TYPE,
                "symbol": self._raw_symbol(symbol),
                "limit": str(min(max(int(limit), 1), 100)),
            },
        )
        rows = ((response or {}).get("data") or {}).get("entrustedList") or []
        out = []
        close_sides = {
            "close", "reduce_close_long", "reduce_close_short",
            "burst_close_long", "burst_close_short",
            "offset_close_long", "offset_close_short",
            "delivery_close_long", "delivery_close_short",
            "dte_sys_adl_close_long", "dte_sys_adl_close_short",
        }
        for row in rows:
            filled = float(row.get("baseVolume") or 0)
            if filled <= 0 or str(row.get("state") or row.get("status") or "").lower() != "filled":
                continue
            trade_side = str(row.get("tradeSide") or "").lower()
            reduce_only = (
                trade_side in close_sides
                or str(row.get("reduceOnly") or "").upper() == "YES"
            )
            fee = abs(float(row.get("fee") or 0))
            if fee == 0:
                fee = sum(
                    abs(float(item.get("totalFee") or 0))
                    for item in (row.get("feeDetail") or [])
                )
            pnl_raw = row.get("totalProfits")
            try:
                pnl = float(pnl_raw) if pnl_raw not in (None, "") else None
            except (TypeError, ValueError):
                pnl = None
            ts_raw = row.get("uTime") or row.get("cTime") or 0
            try:
                ts = int(float(ts_raw))
            except (TypeError, ValueError):
                ts = 0
            out.append({
                "symbol": symbol,
                "side": str(row.get("side") or "").lower(),
                "pos_side": str(row.get("posSide") or "").lower(),
                "price": float(row.get("priceAvg") or row.get("price") or 0),
                "amount": filled,
                "fee": fee,
                "pnl": pnl,
                "reduce_only": reduce_only,
                "ts": ts,
                "ord_id": str(row.get("orderId") or ""),
                "client_oid": str(row.get("clientOid") or ""),
                "strategy_id": (
                    str(row.get("clientOid")).split("-")[1]
                    if str(row.get("clientOid") or "").startswith("MSB-")
                    and len(str(row.get("clientOid")).split("-")) > 2 else None
                ),
                "trade_side": trade_side,
                "leverage": float(row.get("leverage") or 0) if row.get("leverage") else None,
            })
        out.sort(key=lambda item: item["ts"])
        return out

    async def fetch_recent_closes(
        self, symbol: str, limit: int = 5, strategy_id: Optional[str] = None,
    ) -> list[dict]:
        orders = await self.fetch_closed_orders_raw(
            symbol, limit=max(int(limit) * 8, 50),
        )
        closes = [item for item in orders if item.get("reduce_only")]
        trigger_tokens = await self._fetch_trigger_execution_tokens(symbol)
        for item in closes:
            if not item.get("strategy_id"):
                item["strategy_id"] = trigger_tokens.get(item.get("ord_id", ""))
        if strategy_id:
            token = self._strategy_token(strategy_id)
            closes = [item for item in closes if item.get("strategy_id") == token]
        return list(reversed(closes))[:limit]

    async def fetch_position_tpsl(
        self, symbol: str, pos_side: str, entry_price: Optional[float] = None,
        strategy_id: Optional[str] = None,
    ) -> dict:
        if self.paper:
            return {"sl": None, "tp": None}
        rows = await self._fetch_bot_plan_orders(symbol, pos_side, strategy_id)
        result = {"sl": None, "tp": None}
        for row in rows:
            client_oid = str(row.get("clientOid") or "")
            trigger = row.get("triggerPrice")
            if trigger in (None, "", "0", 0):
                continue
            if client_oid.startswith(f"MSB-{self._strategy_token(strategy_id)}-SL-"):
                result["sl"] = float(trigger)
            elif client_oid.startswith(f"MSB-{self._strategy_token(strategy_id)}-TP-"):
                result["tp"] = float(trigger)
        return result
