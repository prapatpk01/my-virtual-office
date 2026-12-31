"""Live Council execution boundary. Ambiguous exchange writes require reconciliation.
Never simulates fills or shares the paper state directory.
"""
from __future__ import annotations
import json, math, os, time
from .adaptive_council_bot import CouncilPaperBot, journaled
from .live_execution_rules import OrderNotSent

class CouncilLiveBot(CouncilPaperBot):
    _council_live_adapter = True

    def __init__(self, symbol, margin, leverage, paper, state_file, execution_callback, risk_usdt):
        if paper or not state_file or not execution_callback:
            raise RuntimeError("Live Council requires persisted state and an execution adapter")
        self.intent_path = state_file + ".live-intent"
        self._exchange_callback = execution_callback
        self._intent_started = False
        super().__init__(symbol, margin, leverage, paper, state_file, self._execute_live, risk_usdt)

    @property
    def live_pending(self):
        return os.path.exists(self.intent_path)

    def _execute_live(self, kind, payload):
        if not self._council_tx:
            raise RuntimeError("Live write outside journaled Council transaction")
        if not self._intent_started:
            os.makedirs(os.path.dirname(self.intent_path) or ".", exist_ok=True)
            with open(self.intent_path, "x", encoding="utf-8") as f:
                json.dump({"action":kind,"payload":payload,"time":time.time()},f,default=str)
                f.flush();os.fsync(f.fileno())
            self._intent_started = True
        try:
            result = self._exchange_callback(kind,payload)
        except OrderNotSent:
            if kind.startswith("OPEN"):
                self.finish_live_intent()
            raise
        if not isinstance(result,dict) or result.get("paper"):
            raise RuntimeError("Expected confirmed live response")
        if kind.startswith("CLOSE"):
            qty=float(result.get("_exit_fill_sz") or 0)
            price=float(result.get("_exit_avg_px") or 0)
            requested=float(payload["size"])
            if result.get("_already_flat") or not (math.isfinite(qty) and math.isfinite(price) and 0<qty<=requested+1e-10 and price>0):
                raise RuntimeError("Unconfirmed/invalid close; manual reconciliation required")
            if kind=="CLOSE_PARTIAL":
                if qty>=self.position.size-1e-10 or not result.get("_remaining_protected"):
                    raise RuntimeError("Partial close or residual protection not confirmed")
            elif abs(qty-requested)>max(1e-10,requested*1e-6):
                raise RuntimeError("Full close incomplete")
        return result

    def finish_live_intent(self):
        if self._intent_started:
            # State and outbox already persisted by journaled outer transaction.
            os.unlink(self.intent_path)
            self._intent_started=False

    def confirm_open(self,result,requested,entry,sl,tp,sg):
        if not isinstance(result,dict) or result.get("paper"):
            raise RuntimeError("Live fill required")
        q=float(result.get("_filled_coins") or 0); px=float(result.get("_entry_avg_px") or 0)
        stop=float(result.get("_confirmed_sl") or 0); target=float(result.get("_confirmed_tp") or 0)
        oid=str(result.get("_sl_algo_id") or "")
        if not all(math.isfinite(x) and x>0 for x in (q,px,stop,target)) or q>requested+1e-10 or sg*(px-stop)<=0 or sg*(target-px)<=0 or not oid:
            raise RuntimeError("Invalid filled quantity, price or confirmed protection")
        ef=abs(float(result.get("_entry_fee") or 0))
        known=result.get("_entry_fee_ccy")=="USDT" and math.isfinite(ef)
        return q,px,ef if known else 0.,known,stop,target,oid

    def _record_outcome(self,total_pnl):
        # Keep the quality history. Only verified per-engine results trigger loss pauses.
        self.recent_outcomes=(self.recent_outcomes+["W" if total_pnl>0 else "L"])[-3:]

    def accrue_funding(self,mark,now):
        # Funding is taken from confirmed exchange round-trip history, never estimated.
        return None

    def _amend_exchange_sl(self,new_sl):
        p=self.position
        if not p or not p.sl_algo_id:
            raise RuntimeError("Missing trusted exchange stop ID")
        r=self.execution_callback("AMEND_SL",dict(symbol=self.symbol,direction=p.direction,sl_algo_id=p.sl_algo_id,new_sl=float(new_sl)))
        confirmed=float(r.get("_confirmed_sl") or 0)
        if not r.get("_amended") or not math.isfinite(confirmed) or confirmed<=0:
            raise RuntimeError("SL amendment not confirmed")
        p.sl=confirmed

    @journaled
    def reconcile_exchange_closed(self,price,reason="EXCHANGE_CLOSED",confirmed=None):
        if not confirmed:
            raise RuntimeError("Live close history required")
        p=self.position
        origin=self.position.council_origin
        single_tp=self.position.single_tp
        event=super().reconcile_exchange_closed(price,reason,confirmed)
        distance=abs(p.entry-p.initial_sl)
        if distance>0:
            event.update(mfe_r=p.mfe_price/distance,mae_r=p.mae_price/distance,initial_sl=p.initial_sl)
        event["council_origin"]=origin
        event["single_tp"]=single_tp
        return event
