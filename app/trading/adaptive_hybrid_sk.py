"""Hybrid SK chosen by user: BTC Simple, SOL/XAU Special K Quality, CL V9.2 Strict."""
from __future__ import annotations
import math,time,os
from . import adaptive_hybrid_v93s as previous
from .adaptive_hybrid_v93s import HybridV93SBot
from .adaptive_simple_v93_bot import STYLE as SIMPLE_STYLE,asset
from .adaptive_trading_bot import Position
from .adaptive_sk_quality import STYLE as SK_STYLE, RULES as SK_RULES, TP1_R as SK_TP1_R, TP2_R as SK_TP2_R, TP1_FRACTION as SK_TP1_FRACTION
BUILD="adaptive-hybrid-sk-v9.3s"
RULES={
    "BTC":dict(previous.RULES["BTC"]),
    "SOL":dict(engine="SK_QUALITY",scale=.5,**SK_RULES["SOL"]),
    "XAU":dict(engine="SK_QUALITY",scale=.5,**SK_RULES["XAU"]),
    "CL":dict(previous.RULES["CL"],cost_r=.18)
}
def rule_for(symbol):return RULES.get(asset(symbol))
def smc_preflight(symbol,i,price,fee=.0006,slip=.0001):
    return previous.smc_preflight(symbol,i,price,fee,slip,rules=RULES)
class HybridSKBot(HybridV93SBot):
    entry_build=BUILD
    smc_rules=RULES
    def __init__(self,*args,**kwargs):
        self.sk_last=None
        super().__init__(*args,**kwargs)
        # The BTC logic is unchanged; don't discard newly armed pending signals on restart.
        # For the first new build parent already cleared old unfilled signals.
    def load_state(self):
        super().load_state()
        if self.state_file and os.path.isfile(self.state_file):
            import json
            try:
                with open(self.state_file,encoding="utf-8") as f:r=json.load(f)
                self.sk_last=r.get("sk_last")
            except (OSError,ValueError):self.simple_gap=True
    @property
    def is_sk(self):return bool(self.position and self.position.style==SK_STYLE)
    @property
    def sk_route(self):return self.is_sk or (not self.position_open and asset(self.symbol) in SK_RULES)
    def smc_bar(self,*args,**kwargs):
        if not self.position_open and asset(self.symbol)!="CL":
            self.last_signal="WAIT HYBRID SK ROUTE";return None
        return super().smc_bar(*args,**kwargs)
    def on_bar(self,i,*args,**kwargs):
        if self.is_sk:
            self.last_signal="MANAGE SK_QUALITY";return None
        return super().on_bar(i,*args,**kwargs)
    def sk_bar(self,d,price,bar_id,allowed,cash,equity,used,risk_cap,margin_cap):
        if self.position or self.simple_gap or asset(self.symbol) not in SK_RULES:return None
        if self.sk_last is not None and bar_id<=self.sk_last:return None
        # Only a definitive H1 evaluation consumes the bar; retry unavailable history inside freshness window.
        if d.get("reason") in {"SK_WARMUP","STALE_H1","SK_H1_DATA_GAP","HISTORY_UNAVAILABLE"}:
            self.last_signal=d.get("reason","WAIT");return None
        self.sk_last=bar_id;self.save_state()
        self.last_signal=d.get("reason","WAIT")
        if not allowed or d.get("status")!="CANDIDATE" or d.get("symbol")!=self.symbol or d.get("bar_id")!=bar_id or time.time()<self.symbol_pause_until:return None
        if not math.isfinite(price) or price<=0:return None
        side=d.get("side");sg=1 if side=="LONG" else -1 if side=="SHORT" else 0
        if not sg:return None
        atr=float(d.get("atr") or 0);risk=1.5*atr
        fee=float(os.getenv("PAPER_FEE_RATE","0.0006"));slip=float(os.getenv("PAPER_SLIPPAGE_RATE","0.0001"))
        if not all(math.isfinite(x) and 0<=x<=.01 for x in (fee,slip)) or risk<=0 or not math.isfinite(risk):return None
        if 2*(fee+slip)*price/risk>SK_RULES[asset(self.symbol)]["cost_r"]:self.last_signal="COST_R_GATE";return None
        sl=price-sg*risk;tp1=price+sg*SK_TP1_R*risk;tp2=price+sg*SK_TP2_R*risk
        if min(sl,tp1,tp2)<=0:return None
        actual=price*(1+sg*slip);stop=sl*(1-sg*slip)
        unitrisk=sg*(actual-stop)+fee*(actual+stop)
        budget=.5*min(risk_cap,.005*max(0,min(cash,equity)));margin=min(.5*margin_cap,.95*max(0,min(cash,equity)-used))
        if min(budget,margin,unitrisk)<=0:return None
        qty=min(budget/unitrisk,margin*self.leverage/price);entryfee=actual*qty*fee;now=time.time()
        payload=dict(symbol=self.symbol,direction=side,entry=price,sl=sl,tp=tp2,tp1=tp1,tp2=tp2,size=qty,risk_usdt=qty*unitrisk,initial_risk_usdt=qty*unitrisk,style=SK_STYLE,strategy=SK_STYLE,trigger="H1 SPECIAL K + QUALITY",entry_build=BUILD,tp1_r=SK_TP1_R,tp2_r=SK_TP2_R,sk=d.get("sk"),sk_signal=d.get("sk_signal"),adx=d.get("adx"),chop=d.get("chop"),rvol=d.get("rvol"),cost_r=2*(fee+slip)*price/risk,macro=d.get("macro"),atr=atr)
        if self.execution_callback:self.execution_callback("OPEN_"+side,payload)
        self.position=Position(direction=side,entry=price,sl=sl,initial_sl=sl,tp=tp2,tp1=tp1,tp2=tp2,size=qty,initial_size=qty,strategy=SK_STYLE,trigger=payload["trigger"],opened_at=now,style=SK_STYLE,tss_bias=side,structure="SK_H1",entry_fee_usdt=entryfee,entry_fee_remaining_usdt=entryfee,fees_paid_usdt=entryfee,fee_data_complete=True,actual_entry_price=actual,initial_risk_usdt=qty*unitrisk,accounting_version="paper_v9",paper_fee_rate=fee,paper_slippage=slip,paper_funding_rate=self.simple_funding_rate,funding_cursor=now,entry_build=BUILD)
        self.counts["entries"]+=1;self.save_state();self.last_signal="OPEN "+side+" SK_QUALITY"
        return dict(payload,event="OPEN",position_id=self._position_id(),opened_at=now,actual_entry_price=actual,entry_fee_usdt=entryfee,fee_data_complete=True,accounting_version="paper_v9")
    def check_price(self,price,i=None):
        if not self.is_sk:return super().check_price(price,i)
        p=self.position;sg=1 if p.direction=="LONG" else -1
        self._update_excursions(price)
        if sg*(price-p.sl)<=0:return self._close(price,"LOCKED_SL" if p.tp1_hit else "SL")
        if not p.tp1_hit and sg*(price-p.tp1)>=0:
            rr=abs(p.tp1-p.entry)/max(abs(p.entry-p.initial_sl),1e-12)
            ev=self._partial(p.tp1,p.initial_size*SK_TP1_FRACTION,"TP1",rr)
            p.size-=float(ev["size"]);p.tp1_hit=True;p.be_moved=True;p.runner_active=True;p.sl=p.entry
            self.save_state();return ev
        if p.tp1_hit and sg*(price-p.tp2)>=0:return self._close(p.tp2,"TP2")
        return None
    def _record_outcome(self,total_pnl):
        if self.is_sk:
            self.recent_outcomes=(self.recent_outcomes+["W" if total_pnl>0 else "L"])[-3:]
        else:super()._record_outcome(total_pnl)
    def _close(self,price,reason):
        sk=self.is_sk;simple=self.is_simple
        if self.position and self.position.entry_build==BUILD and not sk and not self.is_simple and reason.startswith("RUNNER_") and getattr(self,"_observed_price",None):
            price=self._observed_price
        ev=super()._close(price,reason)
        if sk:self.cooldown_remaining=0
        closed_at=float(self.simple_event_ts) if simple and self.simple_event_ts is not None else time.time()
        # Full exits only, symbol-local; do not shorten a stronger existing pause.
        self.symbol_pause_until=max(self.symbol_pause_until,closed_at+1800)
        self.save_state()
        return ev
    def aegis_exit(self,price):
        # AEGIS V2 exits are observation-only for every Hybrid engine, including legacy.
        return None
    def accrue_funding(self,mark,now):
        p=self.position
        if not p or self.is_simple or p.entry_build not in {BUILD,previous.BUILD} or not math.isfinite(mark) or mark<=0:return
        cursor=p.funding_cursor or p.opened_at
        periods=max(0,int(now//self.funding_period)-int(cursor//self.funding_period))
        if periods:p.funding_total-=periods*p.size*mark*self.simple_funding_rate;p.funding_cursor=now;self.save_state()
    def _paper_costs(self,p,price,qty):
        if p.style!=SIMPLE_STYLE and p.entry_build==BUILD:
            self.accrue_funding(price,time.time())
            sg=1 if p.direction=="LONG" else -1
            fill=price*(1-sg*p.paper_slippage)
            fund=p.funding_total*min(1.,qty/max(p.size,1e-12));p.funding_total-=fund
            return fill,fill*qty*p.paper_fee_rate,fund
        return super()._paper_costs(p,price,qty)
