import unittest
import pandas as pd
import numpy as np
import hybrid_regime_v1_1 as r
import ema_fibonacci_v5_2 as f

class SessionGap(unittest.TestCase):
    def test_session(self):
        for mins in (15,60):
            idx=pd.DatetimeIndex(['2026-12-25 22:00','2026-12-27 18:00'],tz='UTC')
            idx=idx[:1].append(idx[1:]+pd.Timedelta(minutes=mins))
            for sym in ('XAUUSDT','CLUSDT'):
                self.assertEqual(r.missing_bars(idx,mins,sym),44*60//mins)
                self.assertEqual(r.missing_bars(idx-pd.Timedelta(minutes=mins),mins,sym),-1)
                self.assertEqual(r.missing_bars(idx+pd.Timedelta(minutes=mins),mins,sym),-1)
            self.assertEqual(r.missing_bars(idx,mins,'BTCUSDT'),-1)

    def test_engines(self):
        def frame(n):
            t=pd.date_range(end='2026-12-28 12:00',freq=f'{n}min',periods=700,tz='UTC')
            t=t[[r.allowed_session('XAUUSDT',x-pd.Timedelta(minutes=n)) for x in t]][-240:]
            c=100+np.sin(np.arange(len(t))*.2)
            return pd.DataFrame(dict(open=c-.1,high=c+.5,low=c-.6,close=c,volume=120.),index=t)
        def bars(x,n):
            return [f.Bar(int(t.timestamp()-n*60)*1000,*row) for t,*row in x.itertuples(name=None)]
        m,h=frame(15),frame(60)
        for sym in ('XAUUSDT','CLUSDT'):
            for missing in (False,True):
                z=h.drop(h.index[-4]) if missing else h
                self.assertEqual(r.evaluate(m,z,sym,m.index[-1])[0]['reason']=='WAIT_GAP',missing)
                self.assertEqual(f.evaluate(bars(m,15),bars(z,60),symbol=sym)[0]['reason']=='DATA_GAP',missing)
