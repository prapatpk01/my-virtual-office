"""Classic E1-E5 basket with one additional volatility squeeze entry."""
from . import basket_grid_multi as five
from . import basket_grid_eight as eight
from .smart_grid import BTC, Grid, positive

NAMES=dict(five.NAMES,E6="Volatility squeeze")
RULE=five.RULE.replace("V3.2 MULTI","V3.2 SIX").replace(" | one signal"," · E6 Volatility squeeze | one signal")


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
    if s["trigger"] in ("WAIT_H1","VOLATILITY_GUARD"):
        return
    side=squeeze(rows)
    if side and s["hour"] in (side,"RANGE"):
        five.choose(s,s["patterns"]+["E6_SQUEEZE_"+side])


def advance(b,s,p,now):
    b["six"]=True
    return five.advance(b,s,p,now,NAMES)


def analytics(b):
    return five.analytics(b,NAMES)


def drain(b,p,now):
    # No ATR or entry patterns: only the existing positions' TP/SL can execute.
    bar=(int(now)//300-1)*300000
    events=eight.advance(b,dict(bar=bar,patterns=[]),p,now)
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
        self.save()

    async def tick(self,now):
        if self.conn.paper is not True:
            raise RuntimeError("PAPER only")
        if self.book.get("eight"):
            p=positive((await self.ex.fetch_ticker(BTC))["last"])
            events=drain(self.book,p,now)
            self.summary=f"6E PAPER BTC {p:.1f} | legacy 8E exit-only | remaining {len(self.book['legs'])}"
            self.book["entry_reason"]=self.summary
            self.save()
            for event in events:
                await self.notify(event)
            return
        await super().tick(now)
