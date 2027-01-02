"""Classic E1-E5 basket with one additional volatility squeeze entry."""
from . import basket_grid_multi as five
from . import basket_grid_eight as eight
from . import grid_report_six as report
from .basket_grid import SIX_MAX_LEGS
from .grid_engine_stats import ensure
from .smart_grid import BTC, Grid, positive

NAMES=dict(five.NAMES,E6="Volatility squeeze")
RULE=(five.RULE.replace("V3.2 MULTI","V3.2 SIX").replace(" | one signal"," · E6 Volatility squeeze | one signal")
      .replace("5 equal legs",f"{SIX_MAX_LEGS} equal legs").replace("3-5 net",f"3-{SIX_MAX_LEGS} net"))

RULE += " | E5 adds require closed M5 holding original breakout | E2 VWAP net >0.10R; adds 3–6 paused only on opposite M15"


def squeeze(rows):
    if len(rows)<141:
        return None
    close=rows[-1][4]
    prior=rows[-13:-1]
    if close>max(x[2] for x in prior):
        side="LONG"
    elif close<min(x[3] for x in prior):
        side="SHORT"
    else:
        return None
    if rows[-1][5]<=sum(x[5] for x in rows[-21:-1])/20:
        return None
    c=[r[4] for r in rows[:-1]]
    widths=sorted(eight.width(c[i-20:i]) for i in range(len(c)-120,len(c)))
    return side if eight.width(c[-20:])<=widths[23] else None


def evaluate(s,rows):
    five.evaluate(s,rows)
    s["m5_close"]=rows[-1][4]
    s.pop("breakout_level",None)
    if s["trigger"] in ("WAIT_H1","VOLATILITY_GUARD"):
        return
    side=squeeze(rows)
    if side and s["hour"] in (side,"RANGE"):
        five.choose(s,s["patterns"]+["E6_SQUEEZE_"+side])

    if s["trigger"].startswith("E5_"):
        direction=1 if s["trigger"].endswith("_LONG") else -1
        s["breakout_level"]=five.breakout_level(rows,direction,s["atr"])


def advance(b,s,p,now):
    b["six"]=True
    basket=b.get("basket")
    view=s
    if basket and basket.get("engine")=="E5" and basket.get("breakout_level") is not None:
        close=s.get("m5_close")
        if close is None or basket["d"]*(close-basket["breakout_level"])<=0:
            view=dict(s,detail="VOLATILITY_GUARD")  # Classic manager blocks adds only.
    if basket and basket.get("e2_deep_m15_veto") and len(basket["fills"])>=2:
        opposite="SHORT" if basket["d"]==1 else "LONG"
        if s.get("quarter")==opposite:
            view=dict(s,detail="VOLATILITY_GUARD")
    event=five.advance(b,view,p,now,NAMES,max_legs=SIX_MAX_LEGS,
                       vwap_min_r=basket.get("vwap_min_r",0.) if basket else 0.)
    if event.startswith("OPEN_E5_"):
        b["basket"]["breakout_level"]=s.get("breakout_level")
    if event.startswith("OPEN_E2_"):
        # New E2 rounds only; a basket already open during deploy keeps its exit plan.
        b["basket"].update(vwap_min_r=.1,e2_deep_m15_veto=True)
    return event


def analytics(b):
    return five.analytics(b,NAMES)


def drain(b,p,now,*,close_legacy=False):
    # No ATR or entry patterns: settle existing PAPER positions only.
    bar=(int(now)//300-1)*300000
    events=eight.advance(b,dict(bar=bar,patterns=[]),p,now,close_legacy=close_legacy)
    if not b["legs"]:
        b.pop("eight",None)
        b["used"]=bar
        b["cooldown"]=max([b.get("cooldown",0),*b.get("engine_pause",{}).values()])
    return events


class BasketGrid(five.BasketGrid):
    version="3.2 SIX"
    evaluate_signal=staticmethod(evaluate)
    process=staticmethod(advance)

    def init_book(self):
        if self.conn.paper is not True:
            raise RuntimeError("PAPER only")
        if self.book.get("eight") and self.book.get("legs"):
            Grid.init_book(self)
        else:
            self.book.pop("eight",None)
            super().init_book()
        self.book["six"]=True
        ensure(self.book,NAMES)
        self.save()

    def format_scan(self,b,s,p,event):
        # Keep the actual scan's signal for dashboard reporting, including DATA_WAIT.
        self.report_signal=s
        return report.scan_log(b,s,p,event)

    def format_trade(self,b,event):
        return report.trade_log(b,event)

    async def tick(self,now):
        if self.conn.paper is not True:
            raise RuntimeError("PAPER only")
        if self.book.get("eight"):
            p=positive((await self.ex.fetch_ticker(BTC))["last"])
            events=drain(self.book,p,now,close_legacy=True)
            self.summary=f"6E PAPER BTC {p:.1f} | legacy 8E PAPER settlement | remaining {len(self.book['legs'])} | Balance {self.book['cash']:.4f} USDT"
            self.book["entry_reason"]=self.summary
            self.save()
            for event in events:
                await self.notify(f"{event} | PAPER exit {p:.1f} | Balance {self.book['cash']:.4f} USDT")
            return
        await super().tick(now)
