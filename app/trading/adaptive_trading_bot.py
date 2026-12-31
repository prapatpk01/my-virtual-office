"""Adaptive SMC Execution Bot V8.3b.

Entry: 1H trend -> M15 structure + AMD -> M5 momentum -> IFVG -> micro BOS -> pullback/no-chase.

V8.3 keeps the V7.2 liquidity/structure architecture and adds:
- weighted quality score (RSI/SMA, MACD histogram slope, ADX, Bollinger),
- KDJ exhaustion veto,
- per-symbol loss adaptation without globally suppressing other symbols,
- momentum-aware post-TP1 protection plus M5 structure trailing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, field
from typing import Callable, Dict, Optional
import json
import math
import logging
import os
import sys
import time
from . import adaptive_v92 as v92

TP1_R = float(os.getenv("SMC_TP1_R", "1.22"))
TP2_R = float(os.getenv("SMC_TP2_R", "1.68"))
BE_LOCK_R = float(os.getenv("SMC_BE_LOCK_R", "0.10"))
RISK_USDT = float(os.getenv("MOM_RISK_USDT", "5.0"))
MIN_SL_PCT = float(os.getenv("SMC_MIN_SL_PCT", "0.0025"))
MAX_SL_PCT = float(os.getenv("SMC_MAX_SL_PCT", "0.030"))
COOLDOWN_BARS = int(os.getenv("SMC_COOLDOWN_5M_BARS", "1"))
BASE_QUALITY = float(os.getenv("SMC_QUALITY_MIN", "65"))
LOSS_QUALITY = float(os.getenv("SMC_LOSS_QUALITY_MIN", "80"))
LOSS_PAUSE_MIN = int(os.getenv("SMC_3LOSS_PAUSE_MIN", "45"))
STRONG_RUNNER_FLOOR_R = float(os.getenv("SMC_STRONG_RUNNER_FLOOR_R", "0.25"))
SUPPORTED_SCHEMAS = {"adaptive-smc-mtf-v2"}


@dataclass
class Position:
    direction: str
    entry: float
    sl: float
    initial_sl: float
    tp: float
    tp1: float
    tp2: float
    size: float
    initial_size: float
    strategy: str
    trigger: str
    opened_at: float
    tp1_hit: bool = False
    be_moved: bool = False
    style: str = "LEGACY"
    tp2_hit: bool = False
    runner_active: bool = False
    tss_bias: str = ""
    structure: str = ""
    amd_phase: str = ""
    ifvg_low: float = 0.0
    ifvg_high: float = 0.0
    manipulation_low: float = 0.0
    manipulation_high: float = 0.0
    amd_cycle_id: str = ""
    quality_score: float = 0.0
    realized_pnl: float = 0.0
    sl_algo_id: str = ""
    entry_health_score: int = 0
    mae_price: float = 0.0
    mfe_price: float = 0.0
    entry_fee_usdt: float = 0.0
    entry_fee_remaining_usdt: float = 0.0
    fees_paid_usdt: float = 0.0
    fee_data_complete: bool = False
    actual_entry_price: float = 0.0
    initial_risk_usdt: float = 0.0
    accounting_version: str = "legacy"
    paper_fee_rate: float = 0.0
    paper_slippage: float = 0.0
    paper_funding_rate: float = 0.0
    funding_cursor: float = 0.0
    funding_total: float = 0.0
    entry_build: str = ""
    v92_profile: str = ""
    v92_m15_seen: str = ""
    v92_opposing_count: int = 0
    council_origin: str = ""
    single_tp: bool = False
    council_reduced: bool = False
    council_last_review: int = -1
    council_opp_streak: int = 0
    signal_entry: float = 0.0
    exchange_order_id: str = ""
    entry_fill_verified: bool = False
    exchange_snapshot: dict = field(default_factory=dict)


class TradingBot:
    def __init__(self, symbol: str, margin_usdt: float = 20.0, leverage: int = 20,
                 paper: bool = True, state_file: str = "",
                 execution_callback: Optional[Callable] = None,
                 risk_usdt: float = RISK_USDT, **_kwargs):
        self.symbol = symbol
        self.margin_usdt = float(margin_usdt)
        self.leverage = int(leverage)
        self.paper = bool(paper)
        self.state_file = state_file
        self.execution_callback = execution_callback
        self.risk_usdt = float(risk_usdt)
        self.v92_risk_budget = min(self.risk_usdt,5.0)
        self.v92_margin_budget = min(self.margin_usdt,20.0)
        self.position: Optional[Position] = None
        self.cooldown_remaining = 0
        self.blocked_amd_cycle_id = ""
        self.recent_outcomes = []
        self.symbol_pause_until = 0.0
        self.last_signal = "WARMUP"
        self.counts = {"scans": 0, "entries": 0, "cooldown": 0, "wait": 0, "rearm": 0, "quality": 0, "symbol_pause": 0}
        self._identity()
        self.load_state()

    @staticmethod
    def _identity() -> None:
        try:
            runner = sys.modules.get("run_bot") or sys.modules.get("__main__")
            if runner is not None and hasattr(runner, "logger"):
                runner.logger = logging.getLogger("adaptive_smc_v9_2")
            if runner is not None and hasattr(runner, "BUILD_ID"):
                pass  # runner owns build identity
        except Exception:
            pass

    @property
    def position_open(self) -> bool:
        return self.position is not None

    def load_state(self) -> None:
        if not self.state_file or not os.path.exists(self.state_file): return
        try:
            with open(self.state_file, encoding="utf-8") as handle: raw = json.load(handle)
            position_raw = raw.get("position")
            if position_raw:
                allowed = {field.name for field in fields(Position)}
                self.position = Position(**{k:v for k,v in position_raw.items() if k in allowed})
            self.cooldown_remaining = min(COOLDOWN_BARS, max(0, int(raw.get("cooldown_remaining", 0))))
            self.blocked_amd_cycle_id = str(raw.get("blocked_amd_cycle_id", "") or "")
            self.recent_outcomes = [str(x) for x in raw.get("recent_outcomes", [])][-3:]
            self.symbol_pause_until = float(raw.get("symbol_pause_until", 0.0) or 0.0)
        except Exception as exc:
            logging.getLogger("adaptive_smc_v9_2").warning("state load failed: %s", exc)
            self.position = None; self.cooldown_remaining = 0; self.blocked_amd_cycle_id = ""
            self.recent_outcomes = []; self.symbol_pause_until = 0.0

    def save_state(self) -> None:
        if not self.state_file: return
        os.makedirs(os.path.dirname(self.state_file) or ".", exist_ok=True)
        temp = self.state_file + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump({"position": asdict(self.position) if self.position else None,
                       "cooldown_remaining": self.cooldown_remaining,
                       "blocked_amd_cycle_id": self.blocked_amd_cycle_id,
                       "recent_outcomes": self.recent_outcomes[-3:],
                       "symbol_pause_until": self.symbol_pause_until}, handle)
        os.replace(temp, self.state_file)

    def _record_outcome(self, total_pnl: float) -> None:
        self.recent_outcomes = (self.recent_outcomes + ["W" if total_pnl > 0 else "L"])[-3:]
        if len(self.recent_outcomes) >= 3 and self.recent_outcomes[-3:] == ["L", "L", "L"]:
            self.symbol_pause_until = time.time() + LOSS_PAUSE_MIN * 60

    def _required_quality(self) -> float:
        last3=self.recent_outcomes[-3:]
        losses=sum(1 for x in last3 if x=="L")
        return LOSS_QUALITY if len(last3)>=3 and losses>=2 else BASE_QUALITY

    def _debug(self, i: Dict, reason: str) -> str:
        s=self.symbol.split("/")[0]
        if reason=="COOLDOWN": return f"SMC V9.2 · {s} · COOLDOWN {self.cooldown_remaining}x5M · WAIT"
        if reason=="REARM": return f"SMC V9.2 · {s} · WAIT NEW AMD CYCLE"
        if reason=="PAUSE": return f"SMC V9.2 · {s} · 3-LOSS PAUSE · WAIT"
        tss=str(i.get("tss_bias","NEUTRAL")); st=str(i.get("structure","UNKNOWN")); amd=str(i.get("amd_phase","WAIT"))
        ml=i.get("micro_long") or {}; ms=i.get("micro_short") or {}; ql=i.get("quality_long") or {}; qs=i.get("quality_short") or {}
        blockers=i.get("blockers_long") if tss=="LONG" else i.get("blockers_short") if tss=="SHORT" else (i.get("blockers_long") or [])
        gate="PASS" if not blockers else "BLOCK "+"/".join(str(x) for x in blockers[:3])
        return (f"SMC V9.2 · {s} · 1H={tss} · M15={st}+AMD={amd} · 5M ENTRY · "
                f"Q L={float(ql.get('score',0)):.0f}/S={float(qs.get('score',0)):.0f} · "
                f"PB L={int(bool(ml.get('entry_ready')))}/S={int(bool(ms.get('entry_ready')))} · {gate} · WAIT")

    def _build(self, i: Dict, direction: str, trigger: str, live_price: float):
        quality_data=i.get("quality_long") if direction=="LONG" else i.get("quality_short")
        q=float(quality_data.get("score",0) if isinstance(quality_data,dict) else i.get("quality_score",0))
        required=self._required_quality()
        if q < required:
            self.counts["quality"] += 1; self.last_signal=f"WAIT QUALITY {q:.0f} < {required:.0f}"; return None
        p=v92.active_profile()
        if self.paper and p.name!="v91_baseline":
            fee=float(os.getenv("PAPER_FEE_RATE","0.0006")); slip=float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001"))
            if not all(math.isfinite(x) for x in (fee,slip)) or not (0<=fee<=.01 and 0<=slip<=.01):
                self.last_signal="WAIT V92 INVALID_COST_MODEL";return None
            plan,why=v92.entry_plan(i,float(live_price or i.get("close",0.)),p,required,
                risk_budget=self.v92_risk_budget,margin=self.v92_margin_budget,leverage=min(20,self.leverage),
                fee=fee,slip=slip,min_sl_pct=MIN_SL_PCT,max_sl_pct=MAX_SL_PCT)
            if not plan:
                self.last_signal=f"WAIT V92 {why}";return None
            qd=quality_data or {}
            return {**plan,"tp":plan["tp2"],"style":"SMC_MTF_V2","strategy":"adaptive_smc_mtf_v9_2",
                    "trigger":trigger+" | V9.2 "+p.name,"v92_profile":p.name,
                    "tss_bias":str(i.get("tss_bias","")),"tss_score":float(i.get("tss_score",0)),
                    "structure":str(i.get("structure","")),"structure_bias":str(i.get("structure_bias","")),
                    "amd_phase":str(i.get("amd_phase","")),"amd_cycle_id":str(i.get("v92_event_long" if direction=="LONG" else "v92_event_short","") or ""),
                    "ifvg_low":float(i.get("ifvg_low",0)),"ifvg_high":float(i.get("ifvg_high",0)),
                    "manipulation_low":float(i.get("manipulation_low",0)),"manipulation_high":float(i.get("manipulation_high",0)),
                    "atr5":float(i.get("atr5",0)),"quality_required":max(required,p.quality_min),"quality_parts":qd.get("parts",{}),
                    "rsi5":float(qd.get("rsi5",50)),"macd_hist":float(qd.get("macd_hist",0)),"adx5":float(qd.get("adx",0)),
                    "kdj_k":float(qd.get("kdj_k",50)),"kdj_j":float(qd.get("kdj_j",50))}
        entry=float(live_price or i.get("close",0.0)); raw_sl=float(i.get("sl",0.0) or 0.0)
        if entry<=0 or raw_sl<=0:return None
        if direction=="LONG":
            if raw_sl>=entry:return None
            risk=entry-raw_sl
        else:
            if raw_sl<=entry:return None
            risk=raw_sl-entry
        min_risk=entry*MIN_SL_PCT
        if risk<min_risk:
            raw_sl=entry-min_risk if direction=="LONG" else entry+min_risk; risk=min_risk
        sl_pct=risk/entry
        if sl_pct>MAX_SL_PCT:
            self.last_signal=f"WAIT SMC stop too wide {sl_pct*100:.2f}% > {MAX_SL_PCT*100:.2f}%"; return None
        tp1=entry+TP1_R*risk if direction=="LONG" else entry-TP1_R*risk
        tp2=entry+TP2_R*risk if direction=="LONG" else entry-TP2_R*risk
        size=min(self.risk_usdt/max(risk,1e-12),(self.margin_usdt*self.leverage)/max(entry,1e-12))
        if size<=0:return None
        quality=quality_data or {}
        return {"direction":direction,"style":"SMC_MTF_V2","strategy":"adaptive_smc_mtf_v8_0","trigger":trigger,
                "entry":entry,"sl":raw_sl,"tp":tp2,"tp1":tp1,"tp2":tp2,"size":size,
                "risk_usdt":size*risk,"sl_pct":100*sl_pct,"tss_bias":str(i.get("tss_bias","")),
                "tss_score":float(i.get("tss_score",0)),"structure":str(i.get("structure","")),
                "structure_bias":str(i.get("structure_bias","")),"amd_phase":str(i.get("amd_phase","")),
                "amd_cycle_id":str(i.get("amd_cycle_id","") or ""),"ifvg_low":float(i.get("ifvg_low",0)),
                "ifvg_high":float(i.get("ifvg_high",0)),"manipulation_low":float(i.get("manipulation_low",0)),
                "manipulation_high":float(i.get("manipulation_high",0)),"atr5":float(i.get("atr5",0)),
                "quality_score":q,"quality_required":required,"quality_parts":quality.get("parts",{}),
                "rsi5":float(quality.get("rsi5",50)),
                "macd_hist":float(quality.get("macd_hist",0)),"adx5":float(quality.get("adx",0)),
                "kdj_k":float(quality.get("kdj_k",50)),"kdj_j":float(quality.get("kdj_j",50))}

    def _position_id(self, p=None) -> str:
        p = p or self.position
        return "{}:{}".format(self.symbol, int(p.opened_at * 1000)) if p else ""

    def _update_excursions(self, price: float) -> None:
        p = self.position
        if not p or price <= 0:
            return
        if p.direction == "LONG":
            mae = max(0.0, p.entry - price)
            mfe = max(0.0, price - p.entry)
        else:
            mae = max(0.0, price - p.entry)
            mfe = max(0.0, p.entry - price)
        changed = mae > p.mae_price or mfe > p.mfe_price
        p.mae_price = max(p.mae_price, mae)
        p.mfe_price = max(p.mfe_price, mfe)
        if changed:
            self.save_state()

    def _paper_costs(self, p, price, qty):
        """Cost model only; signal/stop/target logic uses original market levels."""
        if not self.paper or p.accounting_version != "paper_v9":
            return price, 0.0, 0.0
        fill = price * (1 - p.paper_slippage if p.direction == "LONG" else 1 + p.paper_slippage)
        # Configurable fixed 8-hour funding scenario, allocated at UTC boundaries.
        now = time.time()
        cursor = p.funding_cursor or p.opened_at
        periods = max(0, int(now // 28800) - int(cursor // 28800))
        funding = periods * p.size * price * p.paper_funding_rate * (-1 if p.direction == "LONG" else 1)
        p.funding_cursor = now
        p.funding_total += funding
        return fill, fill * qty * p.paper_fee_rate, funding

    def _close(self, price: float, reason: str):
        p=self.position; assert p
        self._update_excursions(price)
        actual_qty=p.size; actual_price=float(price)
        accounting_entry=p.actual_entry_price or p.entry
        gross_pnl=(actual_price-accounting_entry)*actual_qty if p.direction=="LONG" else (accounting_entry-actual_price)*actual_qty
        exit_fee=0.0; exit_fee_known=self.paper
        funding=0.0
        result=self.execution_callback("CLOSE_"+p.direction,{"symbol":self.symbol,"direction":p.direction,"price":price,
            "entry":p.entry,"size":p.size,"reason":reason}) if self.execution_callback else None
        if isinstance(result,dict):
            if result.get("_already_flat"):
                # Exchange-side TP/SL already flattened the position; retain the
                # local estimate but mark fees incomplete because no close fill was returned.
                exit_fee_known=False
            else:
                filled=float(result.get("_exit_fill_sz") or 0.0)
                fill_px=float(result.get("_exit_avg_px") or 0.0)
                if filled>0: actual_qty=min(p.size,filled)
                if fill_px>0: actual_price=fill_px
                if result.get("_realized_pnl") is not None: gross_pnl=float(result.get("_realized_pnl") or 0.0)
                else: gross_pnl=(actual_price-accounting_entry)*actual_qty if p.direction=="LONG" else (accounting_entry-actual_price)*actual_qty
                exit_fee_ccy=str(result.get("_exit_fee_ccy","") or "").upper()
                if "_exit_fee" in result and exit_fee_ccy in {"USDT"}:
                    exit_fee=abs(float(result.get("_exit_fee") or 0.0)); exit_fee_known=True
                elif self.paper:
                    exit_fee_known=True
        elif self.paper:
            exit_fee_known=True
        if self.paper:
            actual_price, exit_fee, funding = self._paper_costs(p, actual_price, actual_qty)
            gross_pnl=(actual_price-accounting_entry)*actual_qty if p.direction=="LONG" else (accounting_entry-actual_price)*actual_qty
        if not self.paper and isinstance(result,dict) and (result.get("_already_flat") or actual_qty < p.size-1e-9):
            raise RuntimeError("Close requires exchange reconciliation; local position retained")
        entry_fee_alloc=(p.entry_fee_remaining_usdt if actual_qty>=p.size-1e-12 else
                         p.entry_fee_usdt*actual_qty/max(p.initial_size,1e-12))
        entry_fee_alloc=min(p.entry_fee_remaining_usdt,entry_fee_alloc)
        total_fees=entry_fee_alloc+exit_fee
        net_pnl=gross_pnl-total_fees+funding
        initial_risk=p.initial_risk_usdt or (abs(p.entry-p.initial_sl)*max(p.initial_size,1e-12))
        gross_r=gross_pnl/initial_risk if initial_risk else 0.0
        net_r=net_pnl/initial_risk if initial_risk else 0.0
        p.entry_fee_remaining_usdt=max(0.0,p.entry_fee_remaining_usdt-entry_fee_alloc)
        p.fees_paid_usdt+=exit_fee
        p.fee_data_complete=bool(p.fee_data_complete and exit_fee_known)
        risk_distance=abs(p.entry-p.initial_sl)
        payload={"symbol":self.symbol,"direction":p.direction,"style":p.style,"price":actual_price,"entry":p.entry,
                 "sl":p.sl,"initial_sl":p.initial_sl,"tp":p.tp2,"tp1":p.tp1,"tp2":p.tp2,"size":actual_qty,"initial_size":p.initial_size,"strategy":p.strategy,
                 "trigger":p.trigger,"reason":reason,"pnl":net_pnl,"gross_pnl":gross_pnl,"fees_usdt":total_fees,
                 "entry_fee_usdt":entry_fee_alloc,"exit_fee_usdt":exit_fee,"fee_data_complete":p.fee_data_complete,
                 "funding_usdt":funding,"accounting_version":p.accounting_version if self.paper else "live_provisional","opened_at":p.opened_at,
                 "actual_entry_price":accounting_entry,"initial_risk_usdt":initial_risk,
                 "r_multiple":net_r,"net_r_multiple":net_r,"gross_r_multiple":gross_r,"amd_cycle_id":p.amd_cycle_id,
                 "quality_score":p.quality_score,"entry_build":p.entry_build,"v92_profile":p.v92_profile,"position_id":self._position_id(p),
                 "entry_health_score":int(p.entry_health_score),"mae_price":float(p.mae_price),
                 "mfe_price":float(p.mfe_price),"mae_r":float(p.mae_price/risk_distance) if risk_distance else 0.0,
                 "mfe_r":float(p.mfe_price/risk_distance) if risk_distance else 0.0}
        total_trade_pnl=p.realized_pnl+net_pnl
        self._record_outcome(total_trade_pnl)
        profile=v92.by_name(p.v92_profile)
        if profile:
            self.symbol_pause_until=max(self.symbol_pause_until,time.time()+profile.cooldown_min*60)
            if p.amd_cycle_id:self.blocked_amd_cycle_id=p.amd_cycle_id
        if reason in {"SL","LOCKED_SL"}:
            self.cooldown_remaining=COOLDOWN_BARS
            if p.amd_cycle_id:self.blocked_amd_cycle_id=p.amd_cycle_id
        self.position=None; self.save_state(); self.last_signal="CLOSE {} net={:+.2f} ({:+.2f}R) fees={:.4f}".format(reason,net_pnl,net_r,total_fees)
        return {"event":"CLOSE",**payload}

    def _partial(self, price: float, qty: float, reason: str, r_multiple: float):
        p=self.position; assert p
        self._update_excursions(float(price))
        requested_qty=min(max(float(qty),0.0),p.size); requested_price=float(price)
        result=self.execution_callback("CLOSE_PARTIAL",{"symbol":self.symbol,"direction":p.direction,"price":requested_price,
            "entry":p.entry,"size":requested_qty,"reason":reason}) if self.execution_callback else None
        actual_qty=requested_qty; actual_price=requested_price
        accounting_entry=p.actual_entry_price or p.entry
        gross_pnl=((actual_price-accounting_entry)*actual_qty if p.direction=="LONG" else (accounting_entry-actual_price)*actual_qty)
        if isinstance(result,dict):
            if result.get("_already_flat"):
                actual_qty=p.size
                gross_pnl=((actual_price-accounting_entry)*actual_qty if p.direction=="LONG" else (accounting_entry-actual_price)*actual_qty)
            else:
                filled=float(result.get("_exit_fill_sz") or 0.0); fill_px=float(result.get("_exit_avg_px") or 0.0)
                if filled>0: actual_qty=min(p.size,filled)
                if fill_px>0: actual_price=fill_px
                if result.get("_realized_pnl") is not None: gross_pnl=float(result.get("_realized_pnl") or 0.0)
                else: gross_pnl=((actual_price-accounting_entry)*actual_qty if p.direction=="LONG" else (accounting_entry-actual_price)*actual_qty)
        exit_fee=0.0; exit_fee_ccy=str(result.get("_exit_fee_ccy","") or "").upper() if isinstance(result,dict) else ""
        exit_fee_known=self.paper
        if isinstance(result,dict) and "_exit_fee" in result and exit_fee_ccy in {"USDT"}:
            exit_fee=abs(float(result.get("_exit_fee") or 0.0)); exit_fee_known=True
        entry_fee_alloc=min(p.entry_fee_remaining_usdt,p.entry_fee_usdt*actual_qty/max(p.initial_size,1e-12))
        funding=0.0
        if self.paper:
            actual_price,exit_fee,funding=self._paper_costs(p,actual_price,actual_qty)
            gross_pnl=(actual_price-accounting_entry)*actual_qty if p.direction=="LONG" else (accounting_entry-actual_price)*actual_qty
        total_fees=entry_fee_alloc+exit_fee; net_pnl=gross_pnl-total_fees+funding
        initial_risk=p.initial_risk_usdt or (abs(p.entry-p.initial_sl)*max(p.initial_size,1e-12))
        gross_r=gross_pnl/initial_risk if initial_risk else r_multiple
        net_r=net_pnl/initial_risk if initial_risk else r_multiple
        p.entry_fee_remaining_usdt=max(0.0,p.entry_fee_remaining_usdt-entry_fee_alloc)
        p.fees_paid_usdt+=exit_fee; p.fee_data_complete=bool(p.fee_data_complete and exit_fee_known)
        p.realized_pnl += net_pnl
        risk_distance=abs(p.entry-p.initial_sl)
        payload={"symbol":self.symbol,"direction":p.direction,"style":p.style,"price":actual_price,"entry":p.entry,
                 "size":actual_qty,"initial_size":p.initial_size,"trigger":p.trigger,"reason":reason,"pnl":net_pnl,
                 "gross_pnl":gross_pnl,"fees_usdt":total_fees,"entry_fee_usdt":entry_fee_alloc,"exit_fee_usdt":exit_fee,
                 "funding_usdt":funding,"accounting_version":p.accounting_version if self.paper else "live_provisional","opened_at":p.opened_at,
                 "actual_entry_price":accounting_entry,"initial_risk_usdt":initial_risk,
                 "fee_data_complete":p.fee_data_complete,"r_multiple":net_r,"net_r_multiple":net_r,"gross_r_multiple":gross_r,
                 "position_id":self._position_id(p),"entry_build":p.entry_build,"v92_profile":p.v92_profile,"entry_health_score":int(p.entry_health_score),
                 "mae_price":float(p.mae_price),"mfe_price":float(p.mfe_price),
                 "mae_r":float(p.mae_price/risk_distance) if risk_distance else 0.0,
                 "mfe_r":float(p.mfe_price/risk_distance) if risk_distance else 0.0}
        return {"event":"PARTIAL",**payload,"already_flat":bool(isinstance(result,dict) and result.get("_already_flat"))}

    def _amend_exchange_sl(self,new_sl:float)->None:
        p=self.position
        if not p or not p.sl_algo_id or not self.execution_callback:return
        try:self.execution_callback("AMEND_SL",{"symbol":self.symbol,"direction":p.direction,"sl_algo_id":p.sl_algo_id,"new_sl":float(new_sl)})
        except Exception as exc:logging.getLogger("adaptive_smc_v9_2").warning("[%s] exchange SL amend failed %.4f: %s",self.symbol,new_sl,exc)

    def check_price(self,price:float,i:Optional[Dict]=None):
        p=self.position
        if not p:return None
        self._update_excursions(float(price))
        if (p.direction=="LONG" and price<=p.sl) or (p.direction=="SHORT" and price>=p.sl):
            return self._close(price,"LOCKED_SL" if p.be_moved else "SL")
        if not p.tp1_hit and ((p.direction=="LONG" and price>=p.tp1) or (p.direction=="SHORT" and price<=p.tp1)):
            profile=v92.by_name(p.v92_profile)
            qty=min(p.initial_size*.50,p.size); event=self._partial(price,qty,"TP1",profile.tp1_r if profile else TP1_R); p.size=max(0.0,p.size-float(event.get("size",qty)))
            if event.get("already_flat") or p.size<=1e-12:
                self._record_outcome(p.realized_pnl); self.position=None; self.save_state(); event["event"]="CLOSE"; event["reason"]="TP1_EXCHANGE_FULL"; return event
            p.tp1_hit=True; p.runner_active=True; risk=abs(p.entry-p.initial_sl)
            strong=bool((i or {}).get("runner_momentum_long" if p.direction=="LONG" else "runner_momentum_short"))
            trail=float((i or {}).get("runner_trail_long" if p.direction=="LONG" else "runner_trail_short",0) or 0)
            if profile and profile.cost_lock:
                lock=v92.runner_lock(p.entry,p.initial_sl,p.direction,p.paper_fee_rate,p.paper_slippage,BE_LOCK_R)
                if p.direction=="LONG":p.sl=max(p.sl,min(lock,price))
                else:p.sl=min(p.sl,max(lock,price))
            elif profile:
                lock=BE_LOCK_R*risk;p.sl=p.entry+lock if p.direction=="LONG" else p.entry-lock
            elif strong:
                # Give the runner room while guaranteeing the whole trade cannot
                # turn into a meaningful loss after banking 50% at 1R.
                floor=p.entry-STRONG_RUNNER_FLOOR_R*risk if p.direction=="LONG" else p.entry+STRONG_RUNNER_FLOOR_R*risk
                if p.direction=="LONG": p.sl=max(p.sl,floor,trail if 0<trail<price else p.sl)
                else: p.sl=min(p.sl,floor,trail if trail>price else p.sl)
            else:
                lock=BE_LOCK_R*risk; p.sl=p.entry+lock if p.direction=="LONG" else p.entry-lock
            p.be_moved=True; self._amend_exchange_sl(p.sl); self.save_state(); return event
        if p.tp1_hit and not p.tp2_hit and ((p.direction=="LONG" and price>=p.tp2) or (p.direction=="SHORT" and price<=p.tp2)):
            p.tp2_hit=True; return self._close(price,"TP2")
        return None

    def aegis_exit(self, price: float):
        """Experimental PAPER-only close via the existing accounting pipeline."""
        if not self.paper or not self.position:
            return None
        profile = v92.by_name(self.position.v92_profile)
        if profile and not profile.aegis_exit:
            return None
        event = self._close(price, "AEGIS_M5_SHOCK")
        self.symbol_pause_until = max(self.symbol_pause_until, time.time()+900)
        self.save_state()
        return event

    def reconcile_flat(self,price:float,reason:str="EXCHANGE_CLOSED"):
        return self.reconcile_exchange_closed(price,reason) if self.position else None

    def reconcile_exchange_closed(self,price:float,reason:str="EXCHANGE_CLOSED",confirmed:Optional[Dict]=None):
        p=self.position
        if not p:return None
        px=float(price or p.entry); accounting_entry=p.actual_entry_price or p.entry
        pnl=(px-accounting_entry)*p.size if p.direction=="LONG" else (accounting_entry-px)*p.size
        ir=p.initial_risk_usdt or (abs(p.entry-p.initial_sl)*max(p.initial_size,1e-12)); rr=pnl/ir if ir else 0.0
        payload={"symbol":self.symbol,"direction":p.direction,"style":p.style,"price":px,"entry":p.entry,"sl":p.sl,
                 "tp":p.tp2,"tp1":p.tp1,"tp2":p.tp2,"size":p.size,"strategy":p.strategy,"trigger":p.trigger,
                 "reason":reason,"pnl":pnl,"r_multiple":rr}
        if confirmed is not None:
            px=float(confirmed["close_price"])
            pnl=float(confirmed["net_pnl"])-p.realized_pnl
            payload.update(price=px,pnl=pnl,r_multiple=pnl/ir if ir else 0.0,
                           exchange_round_trip=confirmed,accounting_version="live_verified",
                           position_id=self._position_id(p),initial_risk_usdt=ir,opened_at=p.opened_at,
                           actual_entry_price=accounting_entry,initial_size=p.initial_size,
                           fee_data_complete=True)
        else:
            payload.update(position_id=self._position_id(p),fee_data_complete=False,
                           accounting_version="live_provisional",opened_at=p.opened_at,
                           actual_entry_price=accounting_entry,initial_size=p.initial_size,initial_risk_usdt=ir)
        self._record_outcome(p.realized_pnl+pnl)
        self.position=None; self.save_state(); self.last_signal=f"RECONCILED {reason} @ {px:.4f}"; return {"event":"CLOSE",**payload}

    def adopt_exchange_position(self,direction:str,entry:float,size:float,sl:float,tp2:float,sl_algo_id:str="")->None:
        direction=direction.upper(); risk=abs(float(entry)-float(sl))
        if direction not in {"LONG","SHORT"} or entry<=0 or size<=0 or risk<=0:raise ValueError("invalid exchange position for adoption")
        tp1=entry+risk*TP1_R if direction=="LONG" else entry-risk*TP1_R; target=float(tp2 or 0)
        if target<=0:target=entry+risk*TP2_R if direction=="LONG" else entry-risk*TP2_R
        self.position=Position(direction=direction,entry=float(entry),sl=float(sl),initial_sl=float(sl),tp=target,tp1=tp1,tp2=target,
                               size=float(size),initial_size=float(size),strategy="recovered_exchange",trigger="Recovered after restart",
                               opened_at=time.time(),style="RECOVERED",sl_algo_id=str(sl_algo_id or ""),
                               actual_entry_price=float(entry),initial_risk_usdt=abs(float(entry)-float(sl))*float(size))
        self.save_state(); self.last_signal=f"RECOVERED {direction} entry={entry:.4f} size={size:.6g}"

    def _manage_runner(self,i:Dict,live_price:float):
        p=self.position
        if not p or not p.runner_active:return None
        if p.style in {"SMC_MTF_V1","SMC_MTF_V2"}:
            trail=float(i.get("runner_trail_long" if p.direction=="LONG" else "runner_trail_short",0) or 0)
            if trail>0:
                better=(p.direction=="LONG" and trail>p.sl and trail<live_price) or (p.direction=="SHORT" and trail<p.sl and trail>live_price)
                if better:p.sl=trail; p.be_moved=True; self._amend_exchange_sl(p.sl); self.save_state()
            invalid=(p.direction=="LONG" and bool(i.get("runner_exit_long"))) or (p.direction=="SHORT" and bool(i.get("runner_exit_short")))
            if invalid:return self._close(float(i.get("close",live_price)),"RUNNER_M15_CHOCH")
            amd_phase=str(i.get("amd_phase","WAIT")).upper()
            opposite_distribution=(
                (p.direction=="LONG" and amd_phase=="DISTRIBUTION_SHORT")
                or (p.direction=="SHORT" and amd_phase=="DISTRIBUTION_LONG")
            )
            if opposite_distribution:
                return self._close(float(i.get("close",live_price)),"RUNNER_M5_OPPOSITE_DISTRIBUTION")
        else:
            mc=float(i.get("m15_close",0) or 0); me=float(i.get("m15_ema20",0) or 0)
            if mc and me and ((p.direction=="LONG" and mc<me) or (p.direction=="SHORT" and mc>me)):
                return self._close(mc,"RUNNER_EMA20_EXIT")
        return None

    def on_bar(self,i:Dict,_i1=None,_i4=None,price:float=0.0):
        if not i:self.last_signal="WAIT INDICATOR_WARMUP"; return None
        if i.get("schema") not in SUPPORTED_SCHEMAS:raise RuntimeError(f"ADAPTIVE_SMC_SCHEMA_MISMATCH: {i.get('schema')}")
        live_price=float(price or i.get("close",0.0))
        if self.position:
            event=self.check_price(live_price,i)
            if event:return event
            p=self.position;profile=v92.by_name(p.v92_profile)
            if profile and not p.tp1_hit:
                why,stamp,count=v92.early_decision(profile,p.direction,p.entry,p.initial_sl,p.opened_at,p.mfe_price,time.time(),i,live_price,p.v92_m15_seen,p.v92_opposing_count)
                if (stamp,count)!=(p.v92_m15_seen,p.v92_opposing_count):
                    p.v92_m15_seen=stamp or "";p.v92_opposing_count=count;self.save_state()
                if why:return self._close(live_price,why)
            event=self._manage_runner(i,live_price)
            if event:return event
            p=self.position
            levels=f"TP={p.tp:.4f} (100%)" if p.single_tp else f"TP1={p.tp1:.4f} | TP2={p.tp2:.4f} | Runner={int(p.runner_active)}"
            self.last_signal=f"MANAGE {p.style} {p.direction} | Q={p.quality_score:.0f} | SL={p.sl:.4f} | {levels}"
            return None
        self.counts["scans"]+=1
        if self.symbol_pause_until>time.time():
            self.counts["symbol_pause"]+=1; self.last_signal=self._debug(i,"PAUSE"); return None
        elif self.symbol_pause_until:
            self.symbol_pause_until=0.0; self.save_state()
        if self.cooldown_remaining>0:
            self.cooldown_remaining-=1; self.counts["cooldown"]+=1; self.save_state(); self.last_signal=self._debug(i,"COOLDOWN"); return None
        direction="LONG" if i.get("long_signal") else "SHORT" if i.get("short_signal") else "NONE"
        if direction=="NONE":self.counts["wait"]+=1; self.last_signal=self._debug(i,"WAIT"); return None
        selected=v92.active_profile()
        cycle=str(i.get("v92_event_long" if direction=="LONG" else "v92_event_short","") if self.paper and selected.name!="v91_baseline" else i.get("amd_cycle_id","") or "")
        if cycle and cycle==self.blocked_amd_cycle_id:
            self.counts["rearm"]+=1; self.last_signal=self._debug(i,"REARM"); return None
        if cycle and self.blocked_amd_cycle_id and cycle!=self.blocked_amd_cycle_id:
            self.blocked_amd_cycle_id=""; self.save_state()
        trigger=str(i.get("trigger") or "1H → M15 STRUCTURE+AMD → 5M MOMENTUM → IFVG → BOS → PULLBACK")
        payload=self._build(i,direction,trigger,live_price)
        if not payload:
            if not self.last_signal.startswith("WAIT"):self.last_signal=f"SMC V9.2 · {self.symbol.split('/')[0]} · WAIT RISK BUILD"
            return None
        payload["symbol"]=self.symbol; payload["entry_build"]=getattr(self,"entry_build",""); result=self.execution_callback("OPEN_"+direction,payload) if self.execution_callback else None
        actual_size=payload["size"]
        if isinstance(result,dict):actual_size=float(result.get("_filled_coins") or actual_size)
        entry_fee_ccy=str(result.get("_entry_fee_ccy","") or "").upper() if isinstance(result,dict) else ""
        entry_fee_raw=float(result.get("_entry_fee",0.0) or 0.0) if isinstance(result,dict) else 0.0
        entry_fee_usdt=entry_fee_raw if entry_fee_ccy in {"USDT"} else 0.0
        fee_data_complete=bool(not self.paper and isinstance(result,dict) and entry_fee_ccy in {"USDT"})
        actual_entry_price=float(result.get("_entry_avg_px") or payload["entry"]) if isinstance(result,dict) else float(payload["entry"])
        accounting_version="live_provisional" if not self.paper else "paper_v9"
        paper_fee=paper_slip=paper_funding=0.0
        if self.paper:
            paper_fee=float(os.getenv("PAPER_FEE_RATE","0.0006"))
            paper_slip=float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001"))
            paper_funding=float(os.getenv("PAPER_FUNDING_RATE_8H","0"))
            if not all(math.isfinite(v) for v in (paper_fee,paper_slip,paper_funding)) or not (0<=paper_fee<=0.01 and 0<=paper_slip<=0.01 and abs(paper_funding)<=0.01):
                raise ValueError("Invalid PAPER cost assumptions")
            actual_entry_price=payload["entry"]*(1+paper_slip if direction=="LONG" else 1-paper_slip)
            entry_fee_usdt=actual_entry_price*actual_size*paper_fee
            fee_data_complete=True
        initial_risk_usdt=(float(payload["net_risk_usdt"]) if payload.get("v92_profile") else abs(actual_entry_price-float(payload["sl"]))*max(actual_size,1e-12))
        self.position=Position(direction=direction,entry=payload["entry"],sl=payload["sl"],initial_sl=payload["sl"],tp=payload["tp2"],
                               tp1=payload["tp1"],tp2=payload["tp2"],size=actual_size,initial_size=actual_size,strategy=payload["strategy"],
                               trigger=payload["trigger"],opened_at=time.time(),style="SMC_MTF_V2",tss_bias=payload["tss_bias"],
                               structure=payload["structure"],amd_phase=payload["amd_phase"],ifvg_low=payload["ifvg_low"],ifvg_high=payload["ifvg_high"],
                               manipulation_low=payload["manipulation_low"],manipulation_high=payload["manipulation_high"],amd_cycle_id=payload["amd_cycle_id"],
                               quality_score=payload["quality_score"],sl_algo_id=(str(result.get("_sl_algo_id") or "") if isinstance(result,dict) else ""),
                               entry_fee_usdt=entry_fee_usdt,entry_fee_remaining_usdt=entry_fee_usdt,
                               fees_paid_usdt=entry_fee_usdt,fee_data_complete=fee_data_complete,
                               actual_entry_price=actual_entry_price,initial_risk_usdt=initial_risk_usdt,
                               accounting_version=accounting_version,paper_fee_rate=paper_fee,paper_slippage=paper_slip,
                               entry_build=str(payload.get("entry_build") or ""),v92_profile=str(payload.get("v92_profile") or ""),
                               paper_funding_rate=paper_funding,funding_cursor=time.time())
        self.counts["entries"]+=1; self.save_state(); self.last_signal=f"ENTRY {direction} Q={payload['quality_score']:.0f} · {trigger}"
        return {"event":"OPEN",**payload,"position_id":self._position_id(self.position),
                "entry_fee_usdt":entry_fee_usdt,"fee_data_complete":fee_data_complete,
                "gross_rr_tp1":abs(payload["tp1"]-payload["entry"])/abs(payload["sl"]-payload["entry"]),"gross_rr_tp2":abs(payload["tp2"]-payload["entry"])/abs(payload["sl"]-payload["entry"]),
                "actual_entry_price":actual_entry_price,"initial_risk_usdt":initial_risk_usdt,
                "accounting_version":accounting_version,"opened_at":self.position.opened_at}

