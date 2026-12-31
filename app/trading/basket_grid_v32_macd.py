"""Default PAPER basket: V3.2 lifecycle, MACD and Donchian entries only."""
from . import basket_grid as original
from .basket_grid_v35 import evaluate_entries as evaluate

RULE = ("V3.2 MACD PAPER | H1 + M5 MACD 12/26/9, EMA9/21, Donchian 20 volume retest, SMC | "
        "5 equal legs | 1-2 net >0.45R each | 3-5 net >0 together | risk 0.3% per basket")


def advance(b,s,p,now):
    b["macd_mode"]=True
    return original.advance(b,s,p,now)


class BasketGrid(original.BasketGrid):
    version="3.2 MACD"
    evaluate_signal=staticmethod(evaluate)
    process=staticmethod(advance)
