"""Bitget USDT-M perpetual connector for Adaptive SMC.

Uses Bitget Classic Futures API through CCXT (V2). Live orders are hedge-mode,
isolated-margin, USDT-settled. Demo API keys require BITGET_DEMO=true.
"""
from __future__ import annotations

from decimal import Decimal
import asyncio
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import ccxt
import ccxt.async_support as ccxt_async

from ..live_execution_rules import OrderNotSent
from .base import OHLCV, Balance, BaseConnector, OrderResult

log = logging.getLogger("bitget_adapter")
PRODUCT_TYPE = os.getenv("BITGET_PRODUCT_TYPE", "USDT-FUTURES").upper()
MARGIN_COIN = "USDT"


class BitgetAdapter(BaseConnector):
    FILL_POLL_INTERVAL = 0.5
    FILL_POLL_TIMEOUT = 15.0

    def __init__(self, api_key: str = "", api_secret: str = "",
                 api_passphrase: str = "", paper: bool = False,
                 leverage: int = 20, margin_mode: str = "crossed",
                 demo: Optional[bool] = None):
        super().__init__(
            api_key=api_key or os.getenv("BITGET_API_KEY", ""),
            api_secret=api_secret or os.getenv("BITGET_API_SECRET", ""),
            paper=paper,
        )
        self.passphrase = api_passphrase or os.getenv("BITGET_API_PASSPHRASE", "")
        self.leverage = max(1, int(leverage))
        self.margin_mode = (os.getenv("BITGET_MARGIN_MODE", margin_mode) or margin_mode).lower()
        self.demo = (os.getenv("BITGET_DEMO", "false").lower() in {"1", "true", "yes", "on"}) if demo is None else bool(demo)
        if self.margin_mode not in {"isolated", "crossed"}:
            raise ValueError("BITGET_MARGIN_MODE must be isolated or crossed")
        if not self.paper:
            missing = [name for name, value in (("BITGET_API_KEY", self.api_key),
                       ("BITGET_API_SECRET", self.api_secret),
                       ("BITGET_API_PASSPHRASE", self.passphrase)) if not value]
            if missing:
                raise RuntimeError("Bitget live/demo execution blocked; missing credentials: " + ", ".join(missing))
        cfg = {
            "apiKey": self.api_key,
            "secret": self.api_secret,
            "password": self.passphrase,
            "enableRateLimit": True,
            "timeout": 30000,
            "options": {"defaultType": "swap", "defaultSubType": "linear"},
        }
        # Bitget Demo Trading requires a Demo API key and paptrading header.
        if self.demo:
            cfg["headers"] = {"paptrading": "1"}
        self._ex = ccxt.bitget(cfg)
        self._aex = ccxt_async.bitget(cfg)
        self._ready: set[str] = set()
        self._sl_ids: Dict[Tuple[str, str], str] = {}
        self._tp_ids: Dict[Tuple[str, str], str] = {}
        if self.demo and not self.paper:
            log.warning("[Bitget] Demo API mode enabled; use a Bitget Demo API key")

    def _call(self, fn, *args, **kwargs):
        last = None
        for attempt in range(5):
            try:
                return fn(*args, **kwargs)
            except (ccxt.NetworkError, ccxt.ExchangeNotAvailable, ccxt.RateLimitExceeded) as exc:
                last = exc
                if attempt == 4:
                    raise
                time.sleep(min(1.5 * (2 ** attempt), 8))
        raise last

    async def _acall(self, fn, *args, **kwargs):
        last = None
        for attempt in range(4):
            try:
                return await fn(*args, **kwargs)
            except (ccxt_async.NetworkError, ccxt_async.ExchangeNotAvailable,
                    ccxt_async.RateLimitExceeded) as exc:
                last = exc
                if attempt == 3:
                    raise
                await asyncio.sleep(min(1.5 * (2 ** attempt), 8))
        raise last

    def _market(self, symbol: str) -> dict:
        if not self._ex.markets:
            self._call(self._ex.load_markets)
        market = self._ex.market(symbol)
        if not market.get("swap") or market.get("quote") != "USDT":
            raise ValueError(f"{symbol} is not a Bitget USDT-margined perpetual contract")
        return market

    def _market_id(self, symbol: str) -> str:
        return str(self._market(symbol)["id"]).upper()

    def _contract_size(self, symbol: str) -> float:
        value = float(self._market(symbol).get("contractSize") or 1.0)
        return value if value > 0 else 1.0

    def _assert_write_allowed(self) -> None:
        # Defense in depth: even direct adapter calls fail closed in PAPER/unarmed mode.
        truthy = {"1", "true", "yes", "on"}
        if (self.paper or os.getenv("PAPER_TRADING", "true").strip().lower() != "false"
                or os.getenv("TRADING_MODE", "").strip().lower() == "paper"
                or os.getenv("BITGET_READONLY_DIAGNOSTIC", "false").strip().lower() in truthy
                or os.getenv("BITGET_LIVE_ARMED", "false").strip().lower() not in truthy):
            raise RuntimeError("Bitget write blocked: PAPER/read-only/unarmed")

    def _account_settings(self,symbol):
        response=self._call(self._ex.privateMixGetV2MixAccountAccount,{
            "symbol":self._market_id(symbol),"productType":PRODUCT_TYPE,"marginCoin":MARGIN_COIN})
        if str(response.get("code"))!="00000" or not isinstance(response.get("data"),dict):
            raise RuntimeError("Bitget account settings unavailable")
        return response["data"]

    def _ensure_ready(self, symbol: str) -> None:
        self._assert_write_allowed()
        try:
            params={"symbol":self._market_id(symbol),"productType":PRODUCT_TYPE,"marginCoin":MARGIN_COIN}
            current=self._account_settings(symbol)
            if current.get("posMode")!="hedge_mode":
                raise RuntimeError("Bitget Hedge Mode required; not changing account-wide mode")
            if current.get("marginMode")!="crossed":
                r=self._ex.privateMixPostV2MixAccountSetMarginMode({**params,"marginMode":"crossed"})
                if str(r.get("code"))!="00000":raise RuntimeError("Cross margin change rejected")
            current=self._account_settings(symbol)
            if current.get("marginMode")!="crossed" or current.get("posMode")!="hedge_mode":
                raise RuntimeError("Cross/Hedge readback mismatch")
            if float(current.get("crossedMarginLeverage") or 0)!=self.leverage:
                r=self._ex.privateMixPostV2MixAccountSetLeverage({**params,"leverage":str(self.leverage)})
                if str(r.get("code"))!="00000":raise RuntimeError("Leverage change rejected")
            current=self._account_settings(symbol)
            if current.get("marginMode")!="crossed" or current.get("posMode")!="hedge_mode" or float(current.get("crossedMarginLeverage") or 0)!=self.leverage:
                raise RuntimeError("Bitget Cross/leverage not independently confirmed")
            log.info("[Bitget] VERIFIED settings %s hedge / crossed / %sx",symbol,self.leverage)
        except Exception as exc:
            raise OrderNotSent(f"Bitget settings not verified; no order sent: {symbol}: {type(exc).__name__}") from exc

    def _place_raw(self,symbol,side,amount,params):
        # Classic V2 explicitly expects base-coin quantity and the literal crossed/isolated.
        size=format(Decimal(str(amount))*Decimal(str(self._contract_size(symbol))),"f")
        response=self._ex.privateMixPostV2MixOrderPlaceOrder({
            **params,"symbol":self._market_id(symbol),"side":side,"size":size,"orderType":"market"})
        data=response.get("data") or {}
        if str(response.get("code"))!="00000" or not data.get("orderId"):
            raise RuntimeError("Unconfirmed Bitget order submission")
        return {"id":str(data["orderId"]),"info":data}

    def _extract_fee(self, order: dict) -> dict:
        info = order.get("info") or {}
        fee_info = order.get("fee") or {}
        raw_fee = fee_info.get("cost")
        if raw_fee is None:
            raw_fee = info.get("fee", info.get("fillFee"))
        fee = abs(float(raw_fee)) if raw_fee not in (None, "") else None
        currency = str(fee_info.get("currency") or info.get("feeCoin") or info.get("feeCurrency") or "").upper()
        pnl = info.get("profit")
        if pnl is None:
            pnl = info.get("realizedPnl")
        if fee is None: currency = ""
        return {"avg_px": float(order.get("average") or order.get("price") or 0),
                "fill_sz": float(order.get("filled") or 0),
                "fee": fee, "fee_ccy": currency,
                "realized_pnl": float(pnl) if pnl not in (None, "") else None}

    def _fill_rows(self,symbol,params):
        r=self._call(self._ex.privateMixGetV2MixOrderFills,{"symbol":self._market_id(symbol),"productType":PRODUCT_TYPE,"limit":"100",**params})
        if str(r.get("code"))!="00000":raise RuntimeError("Fill history unavailable")
        rows=(r.get("data") or {}).get("fillList")
        if not isinstance(rows,list) or len(rows)>=100:raise RuntimeError("Fill history incomplete")
        return rows

    def _summarize_fills(self,symbol,rows):
        if not rows:return {}
        ids=[str(t.get("tradeId") or "") for t in rows]
        if any(not x for x in ids) or len(set(ids))!=len(ids):return {}
        sizes=[float(t["baseVolume"]) for t in rows];prices=[float(t["price"]) for t in rows]
        if not all(math.isfinite(x) and x>0 for x in sizes+prices):return {}
        qty=sum(sizes)
        fees=[f for t in rows for f in (t.get("feeDetail") or [])]
        known=all(t.get("feeDetail") for t in rows) and all(f.get("feeCoin")=="USDT" and f.get("totalFee") not in (None,"") for f in fees)
        pnl=[float(t["profit"]) for t in rows if t.get("profit") not in (None,"")]
        total_fee=-sum(float(f["totalFee"]) for f in fees) if known else None
        if total_fee is not None and (not math.isfinite(total_fee) or total_fee<0):known=False
        return {"fill_sz":qty/self._contract_size(symbol),"base_qty":qty,"avg_px":sum(x*y for x,y in zip(sizes,prices))/qty,
                "fee":total_fee if known else None,"fee_ccy":"USDT" if known else "",
                "realized_pnl":sum(pnl) if len(pnl)==len(rows) and all(math.isfinite(x) for x in pnl) else None}

    def _fetch_fill_fees(self,symbol,order_id,since_ms=0):
        try:
            rows=self._fill_rows(symbol,{"orderId":str(order_id)})
            if any(str(t.get("orderId"))!=str(order_id) for t in rows):return {}
            return self._summarize_fills(symbol,rows)
        except Exception as exc:
            log.warning("[Bitget] fill history lookup failed %s: %s",order_id,type(exc).__name__)
            return {}

    def match_open_fills(self,symbol,direction,opened_at,qty,entry,order_id=""):
        if order_id:
            rows=self._fill_rows(symbol,{"orderId":str(order_id)})
            if any(str(t.get("orderId"))!=str(order_id) for t in rows):return None
        else:
            at=int(opened_at*1000)
            rows=self._fill_rows(symbol,{"startTime":str(at-120000),"endTime":str(min(int(time.time()*1000),at+120000))})
        groups={}
        side="buy" if direction=="LONG" else "sell"
        for t in rows:
            if t.get("tradeSide")=="open" and t.get("side")==side and t.get("orderId"):
                groups.setdefault(str(t["orderId"]),[]).append(t)
        matches=[]
        for oid,rr in groups.items():
            d=self._summarize_fills(symbol,rr)
            if d and d.get("fee_ccy")=="USDT" and math.isclose(d["base_qty"],qty,rel_tol=1e-6) and math.isclose(d["avg_px"],entry,rel_tol=1e-5):
                matches.append(dict(d,order_id=oid))
        return matches[0] if len(matches)==1 else None

    def _await_fill_sync(self, symbol: str, order_id: str):
        if not order_id:
            return 0.0, 0.0, {}
        deadline = time.monotonic() + self.FILL_POLL_TIMEOUT
        while time.monotonic() < deadline:
            try:
                order = self._call(self._ex.fetch_order, order_id, symbol)
                filled = float(order.get("filled") or 0)
                status = str(order.get("status") or "")
                if filled > 0 and status in {"closed", "canceled", "expired"}:
                    fields = self._extract_fee(order)
                    fallback = self._fetch_fill_fees(symbol, order_id, int(order.get("timestamp") or 0))
                    if fallback and math.isclose(float(fallback.get("fill_sz",0)),filled,rel_tol=1e-6,abs_tol=1e-10):
                        fields.update(fallback)
                        fields["fill_history_verified"]=True
                    else:
                        # Order detail still confirms average fill, but fees remain unverified.
                        fields["fee_ccy"]=""
                        fields["fill_history_verified"]=False
                    return filled, fields.get("avg_px", 0.0), fields
                if status in {"canceled", "rejected", "expired"}:
                    return 0.0, 0.0, {}
            except Exception as exc:
                log.debug("[Bitget] fill poll %s: %s", order_id, exc)
            time.sleep(self.FILL_POLL_INTERVAL)
        log.warning("[Bitget] fill confirmation timeout: %s", order_id)
        return 0.0, 0.0, {}

    def _plan_rows(self, symbol: str, side: str) -> list:
        try:
            response = self._call(
                self._ex.privateMixGetV2MixOrderOrdersPlanPending,
                {"planType": "profit_loss", "productType": PRODUCT_TYPE,
                 "symbol": self._market_id(symbol)},
            )
            data = response.get("data") or {}
            rows = data.get("entrustedList") or data.get("list") or []
            return [r for r in rows if str(r.get("posSide") or r.get("holdSide") or "").lower() == side]
        except Exception as exc:
            log.warning("[Bitget] unable to read attached TPSL %s %s: %s", symbol, side, exc)
            return []

    @staticmethod
    def _classify_protection(rows: list) -> Optional[Dict[str, Any]]:
        """A TP trigger must never be accepted as an SL. Ambiguous plans fail closed."""
        stops, targets = [], []
        def positive(value):
            try:
                number = float(value or 0)
                return number if math.isfinite(number) and number > 0 else None
            except (TypeError, ValueError):
                return None
        for row in rows:
            if not isinstance(row, dict):
                continue
            status = str(row.get("planStatus") or "").lower()
            if status and status not in {"live", "not_trigger"}:
                continue
            plan = str(row.get("planType") or "").lower()
            source = str(row.get("orderSource") or "").lower()
            oid = str(row.get("orderId") or row.get("planOrderId") or "")
            sl, tp = None, None
            if plan in {"loss_plan", "pos_loss"} or source in {"loss_market", "loss_limit", "pos_loss_market", "pos_loss_limit"}:
                sl = positive(row.get("triggerPrice") or row.get("stopLossTriggerPrice"))
            elif plan in {"profit_plan", "pos_profit"} or source in {"profit_market", "profit_limit", "pos_profit_market", "pos_profit_limit"}:
                tp = positive(row.get("triggerPrice") or row.get("stopSurplusTriggerPrice"))
            if sl and oid:
                stops.append((sl, oid))
            if tp:
                targets.append(tp)
        if len(stops) != 1 or len(targets) > 1:
            return None
        return {"sl": stops[0][0], "tp": targets[0] if targets else None, "algo_id": stops[0][1]}

    def fetch_attached_sl_tp(self, symbol: str, side: str) -> Optional[Dict[str, Any]]:
        key = (symbol, side)
        self._sl_ids.pop(key, None)
        attached = self._classify_protection(self._plan_rows(symbol, side))
        if attached:
            self._sl_ids[key] = attached["algo_id"]
        return attached

    def _sync_open(self, order_type: str, trade_info: dict) -> dict:
        self._assert_write_allowed()
        symbol = self.symbol if hasattr(self, "symbol") and self.symbol else trade_info.get("symbol", "")
        direction = "LONG" if order_type == "OPEN_LONG" else "SHORT"
        side = "buy" if direction == "LONG" else "sell"
        hold_side = direction.lower()
        self._ensure_ready(symbol)
        market = self._market(symbol)
        contract_size = self._contract_size(symbol)
        requested = float(trade_info["size"]) / contract_size
        amount = float(self._ex.amount_to_precision(symbol, requested))
        minimum=float(((market.get("limits") or {}).get("amount") or {}).get("min") or 0)
        minimum_cost=float(((market.get("limits") or {}).get("cost") or {}).get("min") or 0)
        if amount <= 0 or amount > requested + 1e-12 or amount < minimum or amount*contract_size*float(trade_info["entry"]) < minimum_cost:
            raise OrderNotSent(f"Bitget order size below minimum or exceeds approved risk for {symbol}")
        params = {
            "productType": PRODUCT_TYPE, "marginMode": "crossed",
            "marginCoin": MARGIN_COIN, "tradeSide": "open",
            "clientOid": "adaptive-" + str(int(time.time() * 1000)),
        }
        sl = trade_info.get("sl")
        tp2 = trade_info.get("tp2")
        if sl is not None:
            params["presetStopLossPrice"] = self._ex.price_to_precision(symbol, sl)
        if tp2 is not None:
            params["presetStopSurplusPrice"] = self._ex.price_to_precision(symbol, tp2)
        raw = self._place_raw(symbol,side,amount,params)
        order_id = str(raw.get("id") or (raw.get("info") or {}).get("orderId") or "")
        filled, fill_price, fields = self._await_fill_sync(symbol, order_id)
        if filled <= 0:
            raise RuntimeError(f"Bitget entry not confirmed filled: {symbol} order={order_id}")
        fee = abs(float(fields.get("fee") or 0))
        fee_ccy = str(fields.get("fee_ccy") or "").upper()
        filled_coins = filled * contract_size
        log.info("[Bitget] OPEN %s %s contracts=%s filled=%s price=%s order=%s",
                 direction, symbol, amount, filled, fill_price, order_id)
        # Bitget creates position TPSL records asynchronously after the entry fill.
        sl_algo_id = ""
        if sl is not None:
            for _ in range(8):
                attached = self.fetch_attached_sl_tp(symbol, hold_side)
                if (attached and attached.get("sl") and attached.get("tp") and attached.get("algo_id")
                        and float(attached["sl"])==float(params["presetStopLossPrice"])
                        and float(attached["tp"])==float(params["presetStopSurplusPrice"])):
                    sl_algo_id = str(attached["algo_id"])
                    break
                time.sleep(0.25)
            if not sl_algo_id:
                log.critical("[Bitget] exchange SL not confirmed for %s; attempting emergency market close", symbol)
                try:
                    self._sync_close("CLOSE_FULL", {
                        "symbol": symbol, "direction": direction, "size": filled_coins,
                        "reason": "PROTECTION_NOT_CONFIRMED",
                    })
                except Exception as close_exc:
                    raise RuntimeError(
                        f"Bitget entry filled for {symbol}, but protective SL was not confirmed "
                        f"and emergency close failed: {close_exc}. MANUAL INTERVENTION REQUIRED."
                    ) from close_exc
                raise RuntimeError(
                    f"Bitget entry for {symbol} was emergency-closed because exchange SL could not be confirmed."
                )
        actual=self.fetch_open_position(symbol, direction)
        info=(actual or {}).get("info") or {}
        actual_mode=str(info.get("marginMode") or "").lower()
        actual_leverage=float(info.get("leverage") or 0)
        if actual_mode!="crossed" or actual_leverage!=self.leverage:
            log.critical("[Bitget] ACTUAL MODE MISMATCH %s margin=%s leverage=%s; protection retained",symbol,actual_mode,actual_leverage)
        else:
            log.info("[Bitget] VERIFIED actual position %s crossed / %sx",symbol,actual_leverage)
        return {
            **raw, "_margin_mode":actual_mode,"_leverage":actual_leverage,"_fill_history_verified":bool(fields.get("fill_history_verified")), "_filled": filled, "_filled_coins": filled_coins,
            "_fill_price": fill_price, "_entry_avg_px": fill_price,
            "_entry_fee": fee, "_entry_fee_ccy": fee_ccy,
            "_entry_order_value": filled_coins * fill_price,
            "_entry_margin": float(info["marginSize"]) if info.get("marginSize") not in (None,"") else None,
            "_sl_algo_id": sl_algo_id, "_confirmed_sl": float(attached["sl"]) if sl_algo_id else 0,
            "_confirmed_tp": float(attached["tp"]) if sl_algo_id else 0,
        }

    def _sync_close(self, order_type: str, trade_info: dict) -> dict:
        self._assert_write_allowed()
        symbol = self.symbol if hasattr(self, "symbol") and self.symbol else trade_info.get("symbol", "")
        direction = str(trade_info.get("direction") or "LONG").upper()
        hold_side = direction.lower()
        # Bitget hedge-mode close uses the SAME side as the position's opening side.
        side = "buy" if direction == "LONG" else "sell"
        contract_size = self._contract_size(symbol)
        requested_contracts = float(trade_info["size"]) / contract_size
        live = self.fetch_open_position(symbol, direction)
        if live is None:
            if order_type == "CLOSE_FULL":
                return {"id": "", "_filled": 0.0, "_fill_price": 0.0, "_already_flat": True}
            raise RuntimeError(f"Bitget partial close blocked: no {direction} position found for {symbol}")
        info=live.get("info") or {}
        actual_mode=str(info.get("marginMode") or live.get("marginMode") or "").lower()
        if actual_mode=="cross":actual_mode="crossed"
        if actual_mode not in {"crossed","isolated"} or info.get("posMode")!="hedge_mode":
            raise RuntimeError("Cannot confirm actual position mode for close")
        live_contracts = abs(float(live.get("contracts") or 0))
        contracts = live_contracts if order_type == "CLOSE_FULL" else min(live_contracts, requested_contracts)
        amount = float(self._ex.amount_to_precision(symbol, contracts))
        if abs(live_contracts-requested_contracts)>max(1e-9,requested_contracts*1e-6) and order_type=="CLOSE_FULL":
            raise RuntimeError("Full close size differs from trusted local position")
        if amount <= 0 or amount > live_contracts + 1e-12:
            raise ValueError(f"Bitget close amount invalid for {symbol}: requested={amount}, open={live_contracts}")
        params = {
            "productType": PRODUCT_TYPE, "marginMode": actual_mode,
            "marginCoin": MARGIN_COIN, "tradeSide": "close",
            "clientOid": "adaptive-close-" + str(int(time.time() * 1000)),
        }
        raw = self._place_raw(symbol,side,amount,params)
        order_id = str(raw.get("id") or (raw.get("info") or {}).get("orderId") or "")
        filled, fill_price, fields = self._await_fill_sync(symbol, order_id)
        if filled <= 0:
            raise RuntimeError(f"Bitget close not confirmed filled: {symbol} order={order_id}")
        fee = abs(float(fields.get("fee") or 0))
        fee_ccy = str(fields.get("fee_ccy") or "").upper()
        filled_coins = filled * contract_size
        log.info("[Bitget] CLOSE %s %s filled=%s price=%s order=%s",
                 direction, symbol, filled, fill_price, order_id)
        remaining_protected=False
        if order_type=="CLOSE_PARTIAL":
            remaining=self.fetch_open_position(symbol,direction)
            attached=self.fetch_attached_sl_tp(symbol,hold_side)
            expected=(live_contracts-filled)*contract_size
            remaining_protected=bool(remaining and attached and attached.get("sl") and attached.get("tp") and abs(float(remaining["contracts"])*contract_size-expected)<=max(1e-9,expected*1e-6))
        return {
            **raw, "_remaining_protected": remaining_protected, "_filled": filled, "_exit_fill_sz": filled_coins,
            "_exit_avg_px": fill_price, "_exit_fee": fee,
            "_exit_fee_ccy": fee_ccy,
            "_realized_pnl": fields.get("realized_pnl"),
        }

    def _sync_amend_sl(self, trade_info: dict) -> dict:
        self._assert_write_allowed()
        symbol = self.symbol if hasattr(self, "symbol") and self.symbol else trade_info.get("symbol", "")
        direction = str(trade_info.get("direction") or "LONG").upper()
        side = direction.lower()
        order_id = str(trade_info.get("sl_algo_id") or self._sl_ids.get((symbol, side)) or "")
        new_sl = trade_info.get("new_sl")
        if not order_id or new_sl is None:
            attached = self.fetch_attached_sl_tp(symbol, side)
            order_id = str((attached or {}).get("algo_id") or "")
        if not order_id:
            raise RuntimeError(f"Bitget SL amend blocked: no attached SL order id for {symbol} {side}")
        result = self._ex.privateMixPostV2MixOrderModifyTpslOrder(
            {"marginCoin": MARGIN_COIN, "productType": PRODUCT_TYPE,
             "symbol": self._market_id(symbol),
             "triggerPrice": self._ex.price_to_precision(symbol, float(new_sl)),
             "size": "", "orderId": order_id},
        )
        log.info("[Bitget] AMEND_SL %s %s order=%s newSL=%s",
                 symbol, side, order_id, new_sl)
        expected=float(self._ex.price_to_precision(symbol,float(new_sl)))
        for _ in range(8):
            attached=self.fetch_attached_sl_tp(symbol,side)
            if attached and float(attached["sl"])==expected and attached.get("tp"):
                return {"_amended":True,"_confirmed_sl":expected,"_response":result}
            time.sleep(.25)
        raise RuntimeError("Bitget amended stop could not be confirmed")

    def execute(self, order_type: str, trade_info: Dict[str, Any]) -> Optional[Dict]:
        self._assert_write_allowed()
        if order_type in {"OPEN_LONG", "OPEN_SHORT"}:
            return self._sync_open(order_type, trade_info)
        if order_type in {"CLOSE_PARTIAL", "CLOSE_FULL"}:
            return self._sync_close(order_type, trade_info)
        if order_type == "AMEND_SL":
            return self._sync_amend_sl(trade_info)
        raise ValueError(f"Unsupported Bitget action: {order_type}")

    def fetch_open_position(self, symbol: Optional[str] = None,
                            direction: Optional[str] = None) -> Optional[Dict[str, Any]]:
        if not symbol:
            return None
        self._market(symbol)
        rows = self._call(self._ex.fetch_positions, [symbol], {
            "productType": PRODUCT_TYPE, "marginCoin": MARGIN_COIN,
        })
        found = []
        for row in rows or []:
            contracts = abs(float(row.get("contracts") or 0))
            if contracts <= 0:
                continue
            info = row.get("info") or {}
            side = str(row.get("side") or info.get("holdSide") or "").lower()
            if direction and side != str(direction).lower():
                continue
            found.append({
                **row, "side": side, "contracts": contracts,
                "contractSize": float(row.get("contractSize") or self._contract_size(symbol)),
                "entryPrice": float(row.get("entryPrice") or info.get("openPriceAvg") or 0),
            })
        if len(found) > 1:
            raise RuntimeError(f"Multiple Bitget positions found for {symbol}; refusing ambiguous reconciliation")
        return found[0] if found else None

    def verify_account_positions(self,expected):
        rows=self._call(self._ex.fetch_positions,None,{"productType":PRODUCT_TYPE,"marginCoin":MARGIN_COIN})
        seen=set()
        for row in rows:
            contracts=abs(float(row.get("contracts") or 0))
            if not contracts:continue
            symbol=row.get("symbol"); side=str(row.get("side") or "").upper()
            qty=contracts*float(row.get("contractSize") or self._contract_size(symbol))
            if symbol in seen or symbol not in expected or expected[symbol][0]!=side or abs(expected[symbol][1]-qty)>max(1e-9,qty*1e-6):
                raise RuntimeError("Untrusted account-wide position; entries blocked")
            seen.add(symbol)
        if seen!=set(expected):raise RuntimeError("Trusted positions not yet reconciled")
        orders=self._call(self._ex.fetch_open_orders,None,None,None,{"productType":PRODUCT_TYPE})
        if orders:raise RuntimeError("Pending regular exchange order; entries blocked")

    def fetch_account_snapshot(self):
        raw=self._call(self._ex.fetch_balance,{"productType":PRODUCT_TYPE})
        account=raw.get("USDT") or {}
        free=float(account["free"])
        equity=float(account["total"])
        if not math.isfinite(free) or not math.isfinite(equity) or free<0 or equity<=0:
            raise RuntimeError("Invalid Bitget USDT account snapshot")
        return free,equity

    def fetch_balance_usdt(self) -> float:
        raw = self._call(self._ex.fetch_balance, {"productType": PRODUCT_TYPE})
        free = (raw.get("USDT") or {}).get("free")
        if free is None:
            raise RuntimeError("Bitget available USDT balance missing")
        return float(free)

    def fetch_confirmed_round_trip(self, symbol, direction, opened_at, initial_size, entry_price):
        """Classic v2 exchange position history; only unique full-size matching record."""
        start_ms = int(opened_at * 1000)
        response = self._call(self._ex.privateMixGetV2MixPositionHistoryPosition, {
            "productType": PRODUCT_TYPE, "symbol": self._market_id(symbol),
            "startTime": str(max(0, start_ms-120000)), "limit": "100",
        })
        if str(response.get("code")) != "00000":
            raise RuntimeError("Bitget history response incomplete")
        data = response.get("data") or {}
        rows = data.get("list") or []
        candidates = []
        for row in rows:
            try:
                if str(row.get("symbol","")).upper()!=self._market_id(symbol) or str(row.get("holdSide","")).upper()!=direction.upper() or row.get("marginCoin")!="USDT":
                    continue
                if abs(int(row["ctime"])-start_ms)>120000 or not row.get("positionId"):
                    continue
                if not math.isclose(float(row["openTotalPos"]),initial_size,rel_tol=1e-6,abs_tol=1e-9) or not math.isclose(float(row["closeTotalPos"]),initial_size,rel_tol=1e-6,abs_tol=1e-9):
                    continue
                if not math.isclose(float(row["openAvgPrice"]),entry_price,rel_tol=1e-5,abs_tol=1e-8):
                    continue
                gross, net, funding, ofee, cfee, close = [float(row[k]) for k in ("pnl","netProfit","totalFunding","openFee","closeFee","closeAvgPrice")]
                if not all(math.isfinite(x) for x in (gross,net,funding,ofee,cfee,close)) or close<=0:
                    continue
                if not math.isclose(net,gross+funding+ofee+cfee,rel_tol=1e-6,abs_tol=0.0001):
                    continue
                candidates.append({"exchange_position_id":str(row["positionId"]),"gross_pnl":gross,
                                   "net_pnl":net,"funding_usdt":funding,"fees_usdt":-(ofee+cfee),
                                   "close_price":close})
            except (TypeError,ValueError,KeyError):
                continue
        return candidates[0] if len(candidates)==1 else None

    def fetch_closed_positions_history(self, since_ms: Optional[int] = None,
                                        symbols: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        out = []
        for symbol in symbols or []:
            try:
                rows = self._call(self._ex.fetch_my_trades, symbol, since_ms, 100)
                for trade in rows or []:
                    info = trade.get("info") or {}
                    pnl = info.get("profit")
                    if pnl is not None:
                        out.append({
                            "symbol": symbol, "side": trade.get("side"),
                            "pnl": float(pnl), "entry_price": 0.0,
                            "close_price": float(trade.get("price") or 0),
                            "open_ts": int(trade.get("timestamp") or 0),
                            "close_ts": int(trade.get("timestamp") or 0),
                        })
            except Exception as exc:
                log.warning("[Bitget] trade history %s unavailable: %s", symbol, exc)
        return sorted(out, key=lambda item: item["close_ts"])

    def fetch_best_close_price(self, symbol: str, since_ms: int,
                               until_ms: Optional[int], direction: str) -> Optional[float]:
        close_side = "buy" if direction.upper() == "LONG" else "sell"
        try:
            rows = self._call(self._ex.fetch_my_trades, symbol, since_ms, 100)
            hi = until_ms + 5000 if until_ms else None
            prices = [float(t["price"]) for t in rows or []
                      if t.get("side") == close_side and t.get("price")
                      and (hi is None or int(t.get("timestamp") or 0) <= hi)]
            if not prices:
                return None
            return max(prices) if direction.upper() == "LONG" else min(prices)
        except Exception as exc:
            log.warning("[Bitget] best close price %s: %s", symbol, exc)
            return None

    def cancel_all_open_orders_sync(self, symbol: Optional[str] = None) -> None:
        self._assert_write_allowed()
        try:
            self._call(self._ex.cancel_all_orders, symbol)
        except Exception as exc:
            log.warning("[Bitget] cancel open orders %s: %s", symbol, exc)

    async def fetch_ohlcv(self, symbol: str, timeframe: str = "1h",
                          limit: int = 200) -> List[OHLCV]:
        rows = await self._acall(self._aex.fetch_ohlcv, symbol, timeframe, None, limit)
        return [OHLCV(int(x[0]), float(x[1]), float(x[2]), float(x[3]),
                      float(x[4]), float(x[5])) for x in rows or []]

    async def fetch_ticker(self, symbol: str) -> Dict[str, Any]:
        return await self._acall(self._aex.fetch_ticker, symbol)

    async def create_order(self, symbol: str, side: str, amount: float,
                           order_type: str = "market", price: Optional[float] = None,
                           tp: Optional[float] = None, sl: Optional[float] = None,
                           position_side: str = "LONG") -> OrderResult:
        if self.paper:
            return OrderResult("paper", symbol, side, amount, price or 0, amount, "closed")
        self._market(symbol)
        self._ensure_ready(symbol)
        params = {"productType": PRODUCT_TYPE, "marginMode": self.margin_mode,
                  "marginCoin": MARGIN_COIN, "tradeSide": "open"}
        if sl is not None:
            params["presetStopLossPrice"] = str(sl)
        if tp is not None:
            params["presetStopSurplusPrice"] = str(tp)
        raw = await self._acall(self._aex.create_order, symbol, order_type, side,
                                amount, price, params)
        return OrderResult(str(raw.get("id") or ""), symbol, side, amount,
                           float(raw.get("average") or price or 0),
                           float(raw.get("filled") or 0), str(raw.get("status") or "open"))

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        self._assert_write_allowed()
        await self._acall(self._aex.cancel_order, order_id, symbol)
        return True

    async def fetch_open_orders(self, symbol: Optional[str] = None) -> List[OrderResult]:
        rows = await self._acall(self._aex.fetch_open_orders, symbol)
        return [OrderResult(str(x.get("id") or ""), str(x.get("symbol") or ""),
                            str(x.get("side") or ""), float(x.get("amount") or 0),
                            float(x.get("price") or 0), float(x.get("filled") or 0),
                            str(x.get("status") or "open"), int(x.get("timestamp") or 0))
                for x in rows or []]

    async def fetch_balance(self) -> List[Balance]:
        raw = await self._acall(self._aex.fetch_balance)
        return [Balance(asset, float(v.get("free") or 0), float(v.get("used") or 0),
                        float(v.get("total") or 0))
                for asset, v in (raw or {}).items()
                if isinstance(v, dict) and ("free" in v or "total" in v)]

    async def close(self) -> None:
        for exchange in (self._aex, self._ex):
            try:
                result = exchange.close()
                if asyncio.iscoroutine(result):
                    await result
            except Exception:
                pass
