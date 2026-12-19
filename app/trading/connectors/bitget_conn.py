"""Bitget Classic USDT-M Futures connector.

This connector uses Bitget Classic V2 futures endpoints. It is separate from
the legacy OKX/Binance connector so exchange-specific semantics stay isolated.
"""
import asyncio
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
        result = await self._exchange.request(path, "privateMix", method, params or {})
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
        pos_side: Optional[str] = None,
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

    async def _fetch_bot_plan_orders(self, symbol: str, pos_side: str) -> list[dict]:
        response = await self._private(
            "v2/mix/order/orders-plan-pending", method="GET",
            params={
                "planType": "profit_loss", "productType": self.PRODUCT_TYPE,
                "symbol": self._raw_symbol(symbol), "limit": "100",
            },
        )
        rows = ((response or {}).get("data") or {}).get("entrustedList") or []
        out = []
        for row in rows:
            client_oid = str(row.get("clientOid") or "")
            row_side = str(row.get("posSide") or row.get("holdSide") or "").lower()
            if client_oid.startswith("MSBOT-") and row_side in ("", pos_side, "net"):
                out.append(row)
        return out

    async def _cancel_bot_plan_orders(self, symbol: str, pos_side: str) -> None:
        rows = await self._fetch_bot_plan_orders(symbol, pos_side)
        order_ids = [
            {"orderId": str(row["orderId"])}
            for row in rows if row.get("orderId")
        ]
        if not order_ids:
            return
        await self._private(
            "v2/mix/order/cancel-plan-order",
            params={
                "productType": self.PRODUCT_TYPE,
                "symbol": self._raw_symbol(symbol),
                "marginCoin": self.MARGIN_COIN,
                "orderIdList": order_ids,
            },
        )

    async def set_position_tpsl(
        self, symbol: str, pos_side: str, amount: float,
        sl: Optional[float] = None, tp: Optional[float] = None,
    ) -> bool:
        if self.paper:
            return True
        if pos_side not in ("long", "short"):
            raise ValueError("Bitget TP/SL requires pos_side long or short")
        await self.setup_futures(symbol)

        if float(amount or 0) <= 0 and not sl and not tp:
            # Cancel only orders created by this bot; never remove a user's
            # unrelated manual TP/SL orders on the same symbol.
            await self._cancel_bot_plan_orders(symbol, pos_side)
            return True
        if float(amount or 0) > 0 and not sl:
            raise RuntimeError("Bitget live futures entries require an exchange-side stop loss")

        raw_symbol = self._raw_symbol(symbol)
        old_rows = await self._fetch_bot_plan_orders(symbol, pos_side)
        new_order_ids = []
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
                    "clientOid": f"MSBOT-{tag}-{uuid.uuid4().hex[:12]}",
                }
                placed = await self._private(
                    "v2/mix/order/place-tpsl-order", params=payload
                )
                order_id = ((placed or {}).get("data") or {}).get("orderId")
                if order_id:
                    new_order_ids.append({"orderId": str(order_id)})
                logger.info(
                    "[Bitget TPSL] %s %s %s @ %s size=%s",
                    symbol, pos_side, plan_type, payload["triggerPrice"], payload["size"],
                )
            old_ids = [
                {"orderId": str(row["orderId"])}
                for row in old_rows if row.get("orderId")
            ]
            if old_ids:
                await self._private(
                    "v2/mix/order/cancel-plan-order",
                    params={
                        "productType": self.PRODUCT_TYPE,
                        "symbol": raw_symbol,
                        "marginCoin": self.MARGIN_COIN,
                        "orderIdList": old_ids,
                    },
                )
        except Exception:
            # If a replacement is only partially placed, remove those new
            # orders and preserve the previous protection. The bot's strict
            # protection handler will flatten the position if this update fails.
            if new_order_ids:
                try:
                    await self._private(
                        "v2/mix/order/cancel-plan-order",
                        params={
                            "productType": self.PRODUCT_TYPE,
                            "symbol": raw_symbol,
                            "marginCoin": self.MARGIN_COIN,
                            "orderIdList": new_order_ids,
                        },
                    )
                except Exception as cancel_exc:
                    logger.critical(
                        "[Bitget TPSL] failed to cancel partial replacement orders %s: %s",
                        symbol, cancel_exc,
                    )
            raise
        return True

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
            if filled <= 0 or str(row.get("status") or "").lower() != "filled":
                continue
            trade_side = str(row.get("tradeSide") or "").lower()
            reduce_only = (
                trade_side in close_sides
                or str(row.get("reduceOnly") or "").upper() == "YES"
            )
            fee = abs(float(row.get("fee") or 0))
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
                "trade_side": trade_side,
                "leverage": float(row.get("leverage") or 0) if row.get("leverage") else None,
            })
        out.sort(key=lambda item: item["ts"])
        return out

    async def fetch_recent_closes(self, symbol: str, limit: int = 5) -> list[dict]:
        orders = await self.fetch_closed_orders_raw(
            symbol, limit=max(int(limit) * 8, 50),
        )
        closes = [item for item in orders if item.get("reduce_only")]
        return list(reversed(closes))[:limit]

    async def fetch_position_tpsl(
        self, symbol: str, pos_side: str, entry_price: Optional[float] = None,
    ) -> dict:
        if self.paper:
            return {"sl": None, "tp": None}
        rows = await self._fetch_bot_plan_orders(symbol, pos_side)
        result = {"sl": None, "tp": None}
        for row in rows:
            client_oid = str(row.get("clientOid") or "")
            trigger = row.get("triggerPrice")
            if trigger in (None, "", "0", 0):
                continue
            if client_oid.startswith("MSBOT-SL-"):
                result["sl"] = float(trigger)
            elif client_oid.startswith("MSBOT-TP-"):
                result["tp"] = float(trigger)
        return result
