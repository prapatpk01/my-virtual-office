import unittest
from itertools import product
from types import SimpleNamespace
import numpy as np
import pandas as pd
import engine_v52 as e
import five_vote as f
from council_policy import CHIEF,entry_required

def frame(minutes, direction=1):
    t=np.arange(300)
    c=100+direction*(t*.025+.2*np.sin(t/5))
    return pd.DataFrame(dict(open=c-direction*.03,high=c+.1,low=c-.1,close=c,volume=100+10*np.sin(t/3)),
                        index=pd.date_range(end='2026-12-31 00:00Z',periods=300,freq=f'{minutes}min'))

class EngineUpgrade(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(list(e.VERSIONS.values()),['EMA Momentum V3.2','Trend Hunter V2.3','Hybrid Regime V2.0','Fibonacci V5.3','SMC Reversal V1.3'])
        self.assertEqual(CHIEF,'EMA_V31B')
        self.assertEqual([entry_required(k) for k in e.VERSIONS],[3,4,4,4,4])

    def test_exact_stop_and_no_bias_only(self):
        for target in e.VERSIONS:
            for allow,same,held in product((False,True),repeat=3):
                legacy=dict.fromkeys(e.VERSIONS,1)
                legacy[target]=1 if same else -1
                p={target:98.1234}
                ev={k:e.Evidence(1,allow,'test',{}) for k in e.VERSIONS}
                votes=e.apply(legacy,p,ev,held=1 if held else 0)
                self.assertEqual(votes,dict.fromkeys(e.VERSIONS,1))
                self.assertEqual(p,{target:98.1234} if allow and same and not held else {})
                self.assertEqual(f.decide(votes,p).action,'ENTER' if p else 'WAIT')
                self.assertEqual(f.decide(votes,{},held=-1).action,'EXIT')
        ev={k:e.Evidence(1,True,'test',{}) for k in e.VERSIONS}
        p={}
        self.assertEqual(f.decide(e.apply(dict.fromkeys(e.VERSIONS,1),p,ev),p).action,'WAIT')

    def test_direction_shock_reversal_and_macro(self):
        for d in (-1,1):
            m5,m,h,k=[frame(n,d) for n in (5,15,60,240)]
            side='LONG' if d==1 else 'SHORT'
            kwargs=dict(regime_diag={'bias':d,'regime':'TREND'},
                fib_diag={'regime':side,'retest':True,'reclaim':True},
                smc_setup={'side':side,'quality':{'score':2}},legacy_votes={'SMC':d})
            ev,shock=e.evaluate(m5,m,h,k,**kwargs)
            self.assertFalse(shock)
            self.assertEqual(set(ev),set(e.VERSIONS))
            self.assertEqual(ev['TH_V22'].bias,d)
            self.assertEqual(ev['FIB'].bias,d)
            self.assertTrue(ev['SMC'].allow_candidate)
            opposite,_=e.evaluate(m5,m,h,frame(240,-d),**kwargs)
            self.assertFalse(opposite['SMC'].allow_candidate)
            # Severe closed M15 range+volume triggers entry veto; no
            # special exit quorum from a single shock.
            m=m.copy()
            m.loc[m.index[-1],'high']+=3
            m.loc[m.index[-1],'volume']=1000
            ev,shock=e.evaluate(m5,m,h,k,**kwargs)
            self.assertTrue(shock)
            self.assertEqual(ev['REGIME'].bias,0)
            self.assertFalse(ev['REGIME'].allow_candidate)
            self.assertEqual(f.decide(dict.fromkeys(e.VERSIONS,d),{'EMA_V31B':90},veto='SHOCK_VETO').action,'WAIT')

if __name__=='__main__':unittest.main()
