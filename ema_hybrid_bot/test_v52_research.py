import unittest
import numpy as np
import pandas as pd
from v52_research import features,council,health_vote,protection,NAMES
from v52_replay import replay,STEP

class Research(unittest.TestCase):
    def test_weights(self):
        def side(scores):
            return council(pd.Series(dict(zip(NAMES,scores),regime='TREND')))
        self.assertEqual(side([1,.5,.25,0,0]),0)
        self.assertEqual(side([.75,.75,.75,0,0]),0)
        self.assertEqual(side([1,.75,.5,0,-.5]),1)
        self.assertEqual(side([-1,-.75,-.5,0,.5]),-1)
        self.assertEqual(side([1,1,0,0,0]),0)

    def test_health(self):
        for d in (-1,1):
            self.assertFalse(health_vote([-d,-d,0,0,0],d))
            self.assertTrue(health_vote([-d,-d,0,-d,0],d))
        self.assertEqual(protection(1,.85,False,.2),-1)
        self.assertEqual(protection(.85,.84,True,.2),-.35)
        self.assertEqual(protection(1,.85,True,.2),.2)

    def test_future_invariance(self):
        rng=np.random.default_rng(52)
        c=100+rng.normal(0,.2,1300).cumsum()
        x=pd.DataFrame(dict(open=c,high=c+.3,low=c-.3,close=c+.1,volume=rng.uniform(10,20,len(c))),
                       index=pd.date_range('2026-01-01',periods=len(c),freq='5min',tz='UTC'))
        for s in ('BTC','CL'):
            a,b=features(x.iloc[:1201],s)
            y,z=features(x,s)
            self.assertGreater(len(a),0)
            pd.testing.assert_frame_equal(a,y.loc[a.index])
            pd.testing.assert_frame_equal(b,z.loc[b.index])
        with self.assertRaises(ValueError):features(pd.concat([x,x]),'BTC')

    def test_portfolio(self):
        start=pd.Timestamp('2026-12-01',tz='UTC')
        def run(low,confirm):
            bar=dict(open=100.,low=low,high=103.,close=100.)
            row=pd.Series(dict(zip(NAMES,[1,.75,.5,0,0]),regime='TREND',low_stop=99.,high_stop=101.))
            ts=[start+i*STEP for i in range(3)]
            data=({t:bar for t in ts},{start:row},{t+STEP:dict(zip(NAMES,[-1,-1,-1,0,0])) for t in ts},{})
            return replay(dict(BTC=data,SOL=data),start,start+3*STEP,confirm=confirm)
        df=run(98.,2)
        self.assertEqual(len(df),1)
        self.assertEqual(df.reason.iloc[0],'STOP')
        self.assertLess(df.net.iloc[0],0)
        self.assertEqual(run(99.9,2).end.iloc[0],start+2*STEP)
        self.assertEqual(run(99.9,1).end.iloc[0],start+STEP)
