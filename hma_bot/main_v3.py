"""HMA Expert MTF V3.1 Balanced runtime.

4H direction -> 1H Q + soft DMI veto -> 15M location/structure -> recent 5M execution.
The 5M trigger may come from the latest 3 closed bars so a trigger that occurred
inside the just-closed 15M setup candle is not silently missed.
"""
from __future__ import annotations

import asyncio
import time

import pandas as pd

import main as base
import strategy_v3 as S


class Bot(base.Bot):
    def __init__(self):
        super().__init__()
        self.strat = S.PrecisionTrendStructureV3(self.cfg.strategy_config())

    async def start(self):
        problems = self.cfg.validate_live()
        if problems:
            raise RuntimeError("Cannot start: " + "; ".join(problems))
        if not self.cfg.paper:
            if not await self.client.ensure_hedge_mode():
                raise RuntimeError("Could not confirm OKX hedge mode.")
        balance = await self.client.fetch_balance_usdt()
        base.logger.info(
            "=== HMA EXPERT MTF V3.1 BALANCED [%s] symbols=%s margin=$%.2f leverage=x%d max_pos=%d balance=%.2f ===",
            "PAPER" if self.cfg.paper else "LIVE", self.cfg.symbols,
            self.cfg.margin_per_position_usd, self.cfg.leverage,
            self.cfg.max_positions, balance,
        )
        await self._reconcile_startup()
        self._running = True
        if self.tg.enabled:
            asyncio.create_task(self._command_loop())
            await self.tg.send_text(
                f"🤖 *HMA Expert MTF V3.1 Balanced started* [{'PAPER' if self.cfg.paper else 'LIVE'}]\n"
                f"Symbols: `{', '.join(self.cfg.symbols)}`\n"
                f"Balance: `{balance:.2f}` USDT | Margin `${self.cfg.margin_per_position_usd:.2f}`/position "
                f"| Leverage `x{self.cfg.leverage}` | Max `{self.cfg.max_positions}` positions\n"
                f"4H Direction → 1H Q+soft DMI → 15M Location → recent 5M Execution\n"
                f"SL: 15M structure + ATR buffer | T1 +0.6%→lock +0.3% | T2 +1.0%→lock +0.7% | TP +1.5%"
            )

    async def _entry_frames(self, symbol: str):
        df5, df15, df1h, df4h = await asyncio.gather(
            self._frame(symbol, "5m", 5, 360),
            self._frame(symbol, "15m", 15, 320),
            self._frame(symbol, "1h", 60, 240),
            self._frame(symbol, "4h", 240, 220),
        )
        return df5, df15, df1h, df4h

    async def _smc_frames(self, symbol: str):
        daily, one_minute = await asyncio.gather(
            self._frame(symbol, "1d", 1440, 260),
            self._frame(symbol, "1m", 1, 240),
        )
        return daily, one_minute

    async def _manage_pending(self, symbol: str, st: dict):
        pending = st.get("pending") or {}
        order_id = str(pending.get("order_id") or "")
        if not order_id:
            st["pending"] = None
            self._save_state()
            return
        now_ms = int(time.time() * 1000)
        if now_ms >= int(pending.get("expires_ms") or 0):
            try:
                await self.client.cancel_order(order_id, symbol)
            finally:
                st["pending"] = None
                self._save_state()
            self._view[symbol] = "SMC LIMIT EXPIRED/CANCELLED"
            return
        try:
            order = await self.client.fetch_order(order_id, symbol)
        except Exception as exc:
            base.logger.warning("[%s] pending order status unavailable: %s", symbol, exc)
            if self.cfg.paper and "Unknown PAPER order" in str(exc):
                # PAPER pending orders are in-memory only; after a process restart
                # the simulator cannot truthfully claim the old order still exists.
                st["pending"] = None
                self._save_state()
                self._view[symbol] = "PAPER LIMIT LOST ON RESTART — waiting for fresh setup"
            return
        status = str(order.get("status") or "").lower()
        filled = float(order.get("filled") or 0.0)
        if status == "open" and filled > 0:
            # Cancel the unfilled remainder before managing the partial position.
            try:
                await self.client.cancel_order(order_id, symbol)
                order = await self.client.fetch_order(order_id, symbol)
                status = str(order.get("status") or "").lower()
                filled = float(order.get("filled") or filled)
            except Exception as exc:
                base.logger.warning("[%s] partial SMC order cancel failed: %s", symbol, exc)
                return
        if status in ("canceled", "cancelled", "rejected", "expired") and filled <= 0:
            st["pending"] = None
            self._save_state()
            self._view[symbol] = "SMC LIMIT " + status.upper()
            return
        if status not in ("closed", "filled", "canceled", "cancelled") and filled <= 0:
            self._view[symbol] = f"SMC LIMIT WAIT {float(pending.get('entry') or 0):.6g}"
            return
        fill = float(order.get("average") or order.get("price") or pending["entry"])
        amount = filled or float(pending["amount"])
        side = pending["side"]
        risk = abs(fill - float(pending["sl"]))
        if risk <= 0:
            await self.client.cancel_order(order_id, symbol)
            st["pending"] = None
            self._save_state()
            return
        tp1 = fill + float(self.TP1_R) * risk if side == "long" else fill - float(self.TP1_R) * risk
        st["pos"] = {
            "side": side, "entry": fill, "sl": float(pending["sl"]),
            "initial_sl": float(pending["sl"]), "tp": float(pending["tp"]),
            "risk": risk, "risk_atr": float(pending.get("atr") or 0),
            "risk_source": "SMC_ICT_LIMIT", "tp1_price": tp1, "tp2_rr": 1.68,
            "amount": amount, "margin_usd": float(pending.get("margin_usd") or self.cfg.margin_per_position_usd),
            "leverage": self.cfg.leverage, "notional_usd": amount * fill,
            "opened_ms": now_ms, "exit_bar": None, "best_price": fill, "lock_stage": 0,
            "setup": "PULLBACK", "q_1h": 0.0, "room_pct": 0.0,
            "trigger": str(pending.get("trigger") or "SMC_ICT|LIMIT"), "strategy_id": "SMC_ICT",
        }
        st["pending"] = None
        self._save_state()
        await self.tg.send_text(
            f"🟢 *{base._sym(symbol)} SMC/ICT LIMIT FILLED* `{fill:.6g}`\\n"
            f"SL `{pending['sl']:.6g}` | TP1 `{tp1:.6g}` (+1.22R) | TP2 `{pending['tp']:.6g}` (+1.68R)"
        )

    def _set_view_v3(self, symbol: str, df5, df15, df1h, df4h):
        try:
            t = self.strat.trend_state_4h(df4h)
            q = self.strat.quality_state_1h(df1h)
            side = S.Side.LONG if t.trend == S.Trend.BULL else S.Side.SHORT
            dmi_edge = self.strat._dmi_edge(q, side) if t.trend != S.Trend.NEUTRAL else 0.0
            dmi_ok = self.strat._dmi_aligned(q, side) if t.trend != S.Trend.NEUTRAL else False
            dmi = f"DMI{'✓' if dmi_ok else '×'}({dmi_edge:+.1f})"

            if base._metal_halted(symbol, pd.Timestamp.now(tz="UTC")):
                why = "HALT"
            elif self.open_position_count() >= self.cfg.max_positions:
                why = f"MAX {self.cfg.max_positions}"
            else:
                why = self.strat.entry_status(df4h, df1h, df15, df5)

            px = float(df5["close"].iloc[-1]) if len(df5) else 0.0
            self._view[symbol] = (
                f"4H={t.trend.value} HMA={'UP' if t.hma_state>0 else 'DOWN' if t.hma_state<0 else 'FLAT'} "
                f"| 1H Q={q.q:.0f} ADX={q.adx:.1f} CHOP={q.chop:.1f} {dmi} "
                f"| 5M px={px:.6g} | {why}"
            )
        except Exception as exc:
            self._view[symbol] = f"view error: {str(exc)[:100]}"

    async def _look_for_entry(self, symbol: str, st: dict):
        df5, df15, df1h, df4h = await self._entry_frames(symbol)
        daily, df1m = await self._smc_frames(symbol)
        if len(df5) < 70 or len(df15) < 90 or len(df1h) < 60 or len(df4h) < 70:
            self._view[symbol] = f"warming up 5M={len(df5)} 15M={len(df15)} 1H={len(df1h)} 4H={len(df4h)}"
            return
        self._set_view_v3(symbol, df5, df15, df1h, df4h)
        bar_key = df5.index[-1].isoformat()
        if st.get("last_bar") == bar_key:
            return
        st["last_bar"] = bar_key
        self._save_state()
        if base._metal_halted(symbol, pd.Timestamp.now(tz="UTC")):
            return
        if self.open_position_count() >= self.cfg.max_positions or time.time() < self._cooldown_until.get(symbol, 0):
            return
        sig = self.strat.generate_entry(df4h, df1h, df15, df5,
            has_open_position=False, daily=daily, df1m=df1m)
        if sig is None:
            return
        engine = str(getattr(self.strat, "last_engine_status", {}).get("selected") or "UNKNOWN").upper()
        direction = "long" if sig.side == S.Side.LONG else "short"
        ticker = await self.client.fetch_ticker(symbol)
        market_px = float(ticker["last"])
        entry, sl, tp = float(sig.entry_price), float(sig.stop_loss), float(sig.take_profit)
        atr = float(getattr(sig, "atr", 0.0) or 0.0)
        if engine == "SMC_ICT":
            if not ((direction == "long" and entry < market_px) or (direction == "short" and entry > market_px)):
                self._view[symbol] = "SMC LIMIT BLOCKED: OTE is no longer passive"
                return
        else:
            entry = market_px
            sl_dist = abs(float(sig.entry_price) - float(sig.stop_loss))
            tp_dist = abs(float(sig.take_profit) - float(sig.entry_price))
            sl = entry - sl_dist if direction == "long" else entry + sl_dist
            tp = entry + tp_dist if direction == "long" else entry - tp_dist
        risk = abs(entry - sl)
        valid = entry > 0 and risk > 0 and ((direction == "long" and sl < entry < tp) or (direction == "short" and tp < entry < sl))
        if not valid:
            self._view[symbol] = "ENTRY BLOCKED: invalid entry/SL/TP geometry"
            return
        balance = await self.client.fetch_balance_usdt()
        margin = float(self.cfg.margin_per_position_usd)
        if balance < margin:
            self._view[symbol] = f"insufficient balance ${balance:.2f} for ${margin:.2f} margin"
            return
        notional = margin * float(self.cfg.leverage)
        amount = notional / entry
        if amount <= 0 or amount * entry < 5:
            return
        side = "buy" if direction == "long" else "sell"
        if engine == "SMC_ICT":
            expiry_minutes = max(1, int(os.getenv("SMC_LIMIT_EXPIRY_MINUTES", "90")))
            try:
                order = await self.client.create_limit_order(
                    symbol, side, amount, pos_side=direction, price=entry, tp_price=tp, sl_price=sl
                )
            except Exception as exc:
                base.logger.error("[%s] SMC limit placement failed: %s", symbol, exc)
                await self.tg.send_text(f"❌ `{base._sym(symbol)}` SMC limit placement failed: {str(exc)[:150]}")
                return
            st["pending"] = {
                "order_id": order.order_id, "side": direction, "entry": entry, "sl": sl, "tp": tp,
                "amount": amount, "atr": atr, "margin_usd": margin, "trigger": str(sig.trigger),
                "created_ms": int(time.time() * 1000),
                "expires_ms": int(time.time() * 1000) + expiry_minutes * 60_000,
            }
            self._save_state()
            self._view[symbol] = f"SMC ICT LIMIT PENDING {direction.upper()} @ {entry:.6g}"
            caption = (
                f"🟡 *{base._sym(symbol)} SMC/ICT LIMIT PENDING*\\n"
                f"Entry `{entry:.6g}` | SL `{sl:.6g}` | TP1 `{(entry + 1.22*risk if direction == 'long' else entry - 1.22*risk):.6g}` | TP2 `{tp:.6g}`\\n"
                f"Setup: `{str(sig.reason)[:240]}`\\nExpires in {expiry_minutes}m"
            )
            chart = None
            if base.build_entry_chart is not None:
                try:
                    tp1_chart = entry + 1.22*risk if direction == "long" else entry - 1.22*risk
                    chart = base.build_entry_chart(symbol, df5, direction.upper(), entry, sl,
                        tp1_chart, tp, ema_fast_len=8, ema_slow_len=13, tf_label="5M")
                except Exception as exc:
                    base.logger.warning("[%s] SMC limit chart failed: %s", symbol, exc)
            if chart:
                await self.tg._send_photo(chart, caption)
            else:
                await self.tg.send_text(caption)
            return
        order = await self.client.create_order(symbol, side, amount, pos_side=direction, tp_price=tp, sl_price=sl)
        fill = float(order.avg_price or market_px)
        risk = abs(fill - sl)
        tp1 = fill + float(self.TP1_R) * risk if direction == "long" else fill - float(self.TP1_R) * risk
        st["pos"] = {
            "side": direction, "entry": fill, "sl": sl, "initial_sl": sl, "tp": tp,
            "risk": risk, "risk_atr": atr, "risk_source": "ENTRY_5M_ATR_STRUCTURE",
            "tp1_price": tp1, "tp2_rr": abs(tp - fill) / risk if risk else 0.0,
            "amount": order.amount or amount, "margin_usd": margin, "leverage": self.cfg.leverage,
            "notional_usd": notional, "open_fee": float(order.fee_cost or 0.0),
            "open_fee_source": "OKX_FILL" if not self.cfg.paper else "PAPER_SIM",
            "opened_ms": int(time.time() * 1000), "exit_bar": None,
            "best_price": fill, "lock_stage": 0, "setup": sig.setup.value, "q_1h": sig.q_1h,
            "room_pct": sig.room_pct, "trigger": sig.trigger, "strategy_id": engine,
        }
        self._save_state()
        await self.tg.send_text(f"🟢 *{base._sym(symbol)} {direction.upper()}* @ `{fill:.6g}`\\n{sig.reason}")


async def _main():
    bot = Bot()
    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        try:
            loop.add_signal_handler(getattr(base._signal, sig_name), lambda: asyncio.ensure_future(bot.stop()))
        except (NotImplementedError, AttributeError):
            pass
    await bot.start()
    try:
        await bot.run_forever()
    finally:
        await bot.stop()


if __name__ == "__main__":
    asyncio.run(_main())
