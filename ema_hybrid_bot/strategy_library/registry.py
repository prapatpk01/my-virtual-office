"""Strategy registry. Evaluation is observational and cannot submit orders."""
from .strategies import hull_trend, liquidity_sweep, cvd_divergence, vwap_reversion

class StrategyLibrary:
    def __init__(self):
        self.enabled={"HULL_TREND":True,"LIQUIDITY_SWEEP":True,"CVD_DIVERGENCE":True,"VWAP_REVERSION":True}
    def evaluate(self,symbol,df5,df15,df1h):
        checks=(("HULL_TREND",lambda:hull_trend(symbol,df5,df1h)),("LIQUIDITY_SWEEP",lambda:liquidity_sweep(symbol,df5,df15)),("CVD_DIVERGENCE",lambda:cvd_divergence(symbol,df5,df15)),("VWAP_REVERSION",lambda:vwap_reversion(symbol,df5,df15)))
        out=[]
        for key,fn in checks:
            if self.enabled.get(key,False):
                try:
                    sig=fn()
                    if sig is not None: out.append(sig)
                except (ValueError,TypeError,KeyError,IndexError,ZeroDivisionError):
                    continue
        return out
