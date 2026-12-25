import tempfile
import unittest
from trading.adaptive_simple_v93_bot import SimpleV93Bot, STYLE
from trading.adaptive_simple_v93 import profile_for, build_plan
from trading.adaptive_trading_bot import TradingBot

KW=dict(equity=1000,cash=1000,margin=20,allowed=True)
def diag(symbol,bar=900):
    return dict(status="CANDIDATE",symbol=symbol,profile=profile_for(symbol)["name"],side="LONG",
                reference=100,bar_id=bar,bias_4h=1,rvol=2,atr_1h=1,ema9=101,ema21=99)

class SimpleTests(unittest.TestCase):
    def test_all_symbols_restart_and_no_double_fill(self):
        for base in ("BTC","XAU","SOL","CL"):
            with self.subTest(base=base), tempfile.TemporaryDirectory() as td:
                symbol=base+"/USDT:USDT"
                b=SimpleV93Bot(symbol,state_file=td+"/state.json")
                self.assertEqual(b.simple_bar((600,100,100.1,99.9,100,1),diag(symbol),**KW),[])
                b=SimpleV93Bot(symbol,state_file=td+"/state.json")
                ev=b.simple_bar((900,100,100.1,99.9,100,1),**KW)
                self.assertEqual(len(ev),1);self.assertEqual(ev[0]["event"],"OPEN")
                self.assertEqual(b.position.style,STYLE)
                self.assertEqual(b.simple_bar((900,100,100.1,99.9,100,1),**KW),[])
                self.assertEqual(b.simple_bar((1200,100,100.2,99.8,100,1),**KW),[])
                self.assertTrue(b.position_open)
                ev=b.simple_bar((1500,100,104,97,100,1),**KW)
                self.assertEqual(len(ev),1);self.assertEqual(ev[0]["reason"],"SL")
                self.assertFalse(b.position_open)
                self.assertAlmostEqual(ev[0]["pnl"],-ev[0]["initial_risk_usdt"])
                self.assertEqual(b.symbol_pause_until,3599)
    def test_no_live_or_legacy_entry(self):
        with self.assertRaises(RuntimeError):SimpleV93Bot("BTC/USDT:USDT",paper=False)
        b=SimpleV93Bot("BTC/USDT:USDT")
        self.assertIsNone(b.on_bar(dict(long_signal=True),price=100))
        self.assertFalse(b.position_open)
        self.assertIsNone(build_plan(diag(b.symbol),100,1000,1000,paper=False)[0])
    def test_closed_gate_and_tp(self):
        b=SimpleV93Bot("BTC/USDT:USDT")
        b.simple_bar((600,100,100.1,99.9,100,1),diag(b.symbol),**dict(KW,allowed=False))
        self.assertIsNone(b.simple_pending)
        b.simple_bar((900,100,100.1,99.9,100,1),diag(b.symbol,1200),**KW)
        ev=b.simple_bar((1200,100,103,99.9,102,1),**KW)
        self.assertEqual([e["event"] for e in ev],["OPEN","CLOSE"])
        self.assertEqual(ev[1]["reason"],"TP")
        self.assertGreater(ev[1]["pnl"],0)
    def test_crypto_gap_no_fake_exit(self):
        b=SimpleV93Bot("BTC/USDT:USDT")
        b.simple_bar((600,100,100.1,99.9,100,1),diag(b.symbol),**KW)
        b.simple_bar((900,100,100.1,99.9,100,1),**KW)
        self.assertEqual(b.simple_bar((1800,95,96,94,95,1),**KW),[])
        self.assertTrue(b.simple_gap and b.position_open)

if __name__=="__main__":unittest.main()
