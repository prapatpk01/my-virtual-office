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
        demo_trading: bool = False,
    ):
        if not paper and (not api_key or not api_secret or not passphrase):
            raise ValueError("Live Bitget requires API key, secret, and passphrase")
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
                for key in ("profit", "pnl", "realizedPnl"):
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

    async def set_position_tpsl(
        self, symbol: str, pos_side: str, amount: float,
        sl: Optional[float] = None, tp: Optional[float] = None,
    ) -> bool:
        if self.paper:
            return True
        if pos_side not in ("long", "short"):
            raise ValueError("Bitget TP/SL requires pos_side long or short")
        raw_symbol = self._raw_symbol(symbol)
        await self.setup_futures(symbol)
        if not sl and not tp:
            for plan_type in ("loss_plan", "profit_plan", "pos_loss", "pos_profit"):
                await self._private(
                    "v2/mix/order/cancel-plan-order",
                    params={
                        "productType": self.PRODUCT_TYPE, "symbol": raw_symbol,
                        "marginCoin": self.MARGIN_COIN, "planType": plan_type,
                    },
                )
            return True
        if float(amount) > 0 and not sl:
            raise RuntimeError("Bitget live futures entries require a valid exchange-side stop loss")

        # Bitget Classic exposes separate position-side TP and SL plan orders.
        # Cancel only the supported Classic V2 TP and SL plan types.
        # executePrice=0 means market execution when the trigger is reached.
        for plan_type in ("loss_plan", "profit_plan", "pos_loss", "pos_profit"):
            await self._private(
                "v2/mix/order/cancel-plan-order",
                params={
                    "productType": self.PRODUCT_TYPE, "symbol": raw_symbol,
                    "marginCoin": self.MARGIN_COIN, "planType": plan_type,
                },
            )
        for plan_type, trigger in (("loss_plan", sl), ("profit_plan", tp)):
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
            }
            await self._private("v2/mix/order/place-tpsl-order", params=payload)
            logger.info(
                "[Bitget TPSL] %s %s %s @ %s size=%s",
                symbol, pos_side, plan_type, payload["triggerPrice"], payload["size"],
            )
        return True

    async def fetch_position_tpsl(
        self, symbol: str, pos_side: str, entry_price: Optional[float] = None,
    ) -> dict:
        if self.paper:
            return {"sl": None, "tp": None}
        response = await self._private(
            "v2/mix/order/orders-plan-pending", method="GET",
            params={
                "planType": "profit_loss", "productType": self.PRODUCT_TYPE,
                "symbol": self._raw_symbol(symbol), "limit": "100",
            },
        )
        rows = ((response or {}).get("data") or {}).get("entrustedList") or []
        result = {"sl": None, "tp": None}
        for row in rows:
            row_side = str(row.get("posSide") or row.get("holdSide") or "").lower()
            if row_side and row_side not in (pos_side, "net"):
                continue
            plan_type = str(row.get("planType") or "").lower()
            trigger = row.get("triggerPrice")
            if trigger in (None, "", "0", 0):
                continue
            if plan_type == "loss_plan" or row.get("stopLossTriggerPrice"):
                result["sl"] = float(row.get("stopLossTriggerPrice") or trigger)
            elif plan_type == "profit_plan" or row.get("stopSurplusTriggerPrice"):
                result["tp"] = float(row.get("stopSurplusTriggerPrice") or trigger)
        return result
