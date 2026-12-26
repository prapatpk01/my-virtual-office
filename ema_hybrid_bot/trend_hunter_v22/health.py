"""Closed-bar, non-executing soft score and positions-health helpers."""
from dataclasses import dataclass
from .quality import Quality
@dataclass(frozen=True)
class HealthProfile(Quality):
    family:str='V2'
    rank_score:bool=False
    min_score:int=0
    health_action:str='warn' # warn, exit, reduce
    health_bars:int=2

def entry_score(d,dow,rsi,cost_r):
    """Base candidate 70 + same/neutral/opposed Dow 10/5/0; momentum 10/5/0; cost 10/5/0."""
    if d not in (1,-1) or rsi is None or not 0<=rsi<=100 or cost_r<0: return 0
    ds=10 if dow==d else 5 if dow==0 else 0
    momentum=d*(rsi-50)
    rs=10 if momentum>=5 else 5 if momentum>=0 else 0
    cs=10 if cost_r<=.15 else 5 if cost_r<=.20 else 0
    return 70+ds+rs+cs

def adverse_health(d,bos,age,rsi,close,ema30):
    """Two independent requirements: recent opposite confirmed BOS, and sustained RSI momentum loss + EMA30 loss."""
    return bool(d in (1,-1) and bos==-d and age is not None and age<=12 and rsi is not None
                and d*(rsi-50)<=-5 and d*(close-ema30)<0)
def next_health(streak,adverse):
    return streak+1 if adverse else 0
