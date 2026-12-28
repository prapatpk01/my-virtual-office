import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from bitget_live import DemoTransport, Ledger, armed

ENV=dict(PAPER_TRADING='false',EXCHANGE_ID='bitget',EMA_BITGET_DEMO_VALIDATION='true',
         BITGET_API_KEY='REAL',BITGET_DEMO_API_KEY='DEMO',BITGET_DEMO_API_SECRET='DS',
         BITGET_DEMO_API_PASSPHRASE='DP')

class DemoGuard(unittest.TestCase):
    def test_demo_isolation(self):
        def factory(cfg):return SimpleNamespace(**cfg)
        t=DemoTransport.connect(None,ENV,factory)
        self.assertEqual(t.ex.apiKey,'DEMO')
        self.assertEqual(t.ex.headers,{'paptrading':'1'})
        self.assertTrue(t.can_mutate())
        self.assertFalse(armed(ENV))
        t.ex.headers={}
        self.assertFalse(t.can_mutate())
    def test_conflicting_live_flag(self):
        with self.assertRaises(ValueError):DemoTransport.connect(None,dict(ENV,BITGET_LIVE_ARMED='true'))
    def test_missing_or_reused_demo_key(self):
        for key in ('','REAL'):
            with self.assertRaises(ValueError):DemoTransport.connect(None,dict(ENV,BITGET_DEMO_API_KEY=key))
    def test_separate_state(self):
        with tempfile.TemporaryDirectory() as path:
            a=Ledger(path);b=Ledger(path,demo=True)
            try:
                self.assertNotEqual(a.path,b.path)
                a.data['pending']={'kind':'real'};a.save()
                self.assertIsNone(b.data['pending'])
            finally:a.close();b.close()

if __name__=='__main__':unittest.main()
