"""Frozen V9.3S PAPER routing and per-symbol gates, researched Dec 25 2026."""
from __future__ import annotations
import math,time
from .adaptive_simple_v93_bot import SimpleV93Bot,asset
from . import adaptive_v92 as v92
BUILD="adaptive-hybrid-v9.3s"
RULES={
    "BTC":dict(engine="V9.3_SIMPLE",scale=1.0,quality=0,cost_r=None),
    "XAU":dict(engine="V9.2_SMC",scale=.5,quality=75,cost_r=None),
    "SOL":dict(engine="V9.2_SMC",scale=.5,quality=95,cost_r=None),
    "CL":dict(engine="V9.2_SMC",scale=.5,quality=75,cost_r=.15),
}
def rule_for(symbol):
    return RULES.get(asset(symbol))
def smc_preflight(symbol,i,price,fee=.0006,slip=.0001,*,rules=RULES,profile=None):
    rule=rules.get(asset(symbol))
    if not rule or rule["engine"]!="V9.2_SMC":return None,"ROUTE_DISABLED",None
    if not i.get("long_signal") and not i.get("short_signal"):return None,"WAIT_SETUP",None
    if i.get("long_signal") and i.get("short_signal"):return None,"CONFLICT",None
    plan,why=v92.entry_plan(i,price,profile or v92.active_profile(),65.,fee=fee,slip=slip)
    if plan is None:return None,why,None
    cost_r=2*(fee+slip)*plan["entry"]/abs(plan["entry"]-plan["sl"])
    if plan["quality_score"]<rule["quality"]:return None,"QUALITY_GATE",cost_r
    if rule["cost_r"] is not None and cost_r>rule["cost_r"]:return None,"COST_R_GATE",cost_r
    return plan,"PASS",cost_r

def budgets(symbol,cash,equity,used,risk_cap,margin_cap):
    rule=rule_for(symbol);scale=rule["scale"] if rule else 0.
    return (scale*min(risk_cap,.005*max(0,min(cash,equity))),
            min(scale*margin_cap,.95*max(0,min(cash,equity)-used)))

class HybridV93SBot(SimpleV93Bot):
    entry_build=BUILD
    smc_rules=RULES
    def __init__(self,*args,**kwargs):
        self.smc_last=None;self.hybrid_build_seen=None
        super().__init__(*args,**kwargs)
        if self.hybrid_build_seen!=BUILD:
            # Discard unfilled pre-upgrade signals, not open positions.
            self.simple_pending=None;self.hybrid_build_seen=BUILD
            if not self.simple_gap:self.save_state()
    @property
    def simple_route(self):
        return self.is_simple or (not self.position_open and asset(self.symbol)=="BTC")
    def load_state(self):
        super().load_state()
        if self.state_file:
            import json,os
            if os.path.isfile(self.state_file):
                try:
                    with open(self.state_file,encoding="utf-8") as f:r=json.load(f)
                    self.smc_last=r.get("smc_last");self.hybrid_build_seen=r.get("hybrid_build_seen")
                except Exception:self.simple_gap=True
    def _open_simple(self,*args,**kwargs):
        if asset(self.symbol)!="BTC":return None,"ROUTE_DISABLED"
        return super()._open_simple(*args,**kwargs)
    def _close(self,price,reason):
        # New SMC runner exits use the observed mark, never a stale candle close.
        if self.position and self.position.entry_build==BUILD and not self.is_simple and reason.startswith("RUNNER_") and getattr(self,"_observed_price",None):
            price=self._observed_price
        return super()._close(price,reason)
    def on_bar(self,i,*args,**kwargs):
        # Legacy SMC, including any old BTC SMC position, is managed unchanged.
        if self.position:
            self._observed_price=kwargs.get("price")
            try:return super().on_bar(i,*args,**kwargs)
            finally:self._observed_price=None
        self.last_signal="WAIT V9.3S ROUTE / PORTFOLIO";return None
    def smc_bar(self,i,price,bar_id,allowed,cash,equity,used,risk_cap,margin_cap):
        if self.position:return self.on_bar(i,price=price)
        if self.simple_gap:
            self.last_signal="WAIT V9.3S STATE_REVIEW";return None
        if self.smc_last is not None and bar_id<=self.smc_last:return None
        self.smc_last=bar_id;self.save_state()
        rule=self.smc_rules.get(asset(self.symbol))
        if not rule or rule["engine"]!="V9.2_SMC" or self.simple_gap or not allowed or not math.isfinite(price) or price<=0:
            self.last_signal="WAIT V9.3S ROUTE / PORTFOLIO";return None
        import os
        fee=float(os.getenv("PAPER_FEE_RATE","0.0006"));slip=float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001"))
        if not all(math.isfinite(x) and 0<=x<=.01 for x in (fee,slip)):
            self.last_signal="WAIT INVALID_COST_MODEL";return None
        plan,why,cost_r=smc_preflight(self.symbol,i,price,fee,slip,rules=self.smc_rules)
        self.v92_risk_budget,self.v92_margin_budget=budgets(self.symbol,cash,equity,used,risk_cap,margin_cap)
        if min(self.v92_risk_budget,self.v92_margin_budget)<=0:
            self.last_signal="WAIT NO_AVAILABLE_EQUITY";return None
        # Preserve native no-signal cooldown countdown when a custom gate rejects.
        from .adaptive_trading_bot import TradingBot
        if plan is None:
            result=TradingBot.on_bar(self,dict(i,long_signal=False,short_signal=False),price=price)
            self.last_signal+=f" | V9.3S {why}"+(f" CostR={cost_r:.3f}" if cost_r is not None else "")
            return result
        result=TradingBot.on_bar(self,i,price=price)
        self.last_signal+=f" | V9.3S Q={plan['quality_score']:.0f}/{rule['quality']} CostR={cost_r:.3f}"
        return result
    def accrue_funding(self,mark,now):
        p=self.position
        if not p or self.is_simple or p.entry_build!=BUILD or not math.isfinite(mark) or mark<=0:return
        cursor=p.funding_cursor or p.opened_at
        periods=max(0,int(now//self.funding_period)-int(cursor//self.funding_period))
        if periods:
            # Same conservative adverse funding assumptions for either direction as research.
            p.funding_total-=periods*p.size*mark*self.simple_funding_rate
            p.funding_cursor=now;self.save_state()
    def _paper_costs(self,p,price,qty):
        if p.style!="SIMPLE_PULLBACK_V93" and p.entry_build==BUILD:
            self.accrue_funding(price,time.time())
            sg=1 if p.direction=="LONG" else -1
            fill=price*(1-sg*p.paper_slippage)
            funding=p.funding_total*min(1.,qty/max(p.size,1e-12))
            p.funding_total-=funding
            return fill,fill*qty*p.paper_fee_rate,funding
        return super()._paper_costs(p,price,qty)
