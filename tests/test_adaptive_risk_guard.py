import json, math, os, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
from trading.adaptive_risk_guard import evaluate, COOLDOWN
from trading.adaptive_council_live import CouncilLiveBot
from test_adaptive_council_bot import plan, vote

class RiskGuard(unittest.TestCase):
    def test_boundaries(self):
        for equity,mode,risk,count in [(100,"NORMAL",3,2),(95.01,"NORMAL",3,2),(95,"CAUTION",2.5,1),(90.01,"CAUTION",2.5,1),(90,"DEFENSIVE",1.5,1),(85.01,"DEFENSIVE",1.5,1),(85,"PROTECT",0,0)]:
            d=evaluate(equity,100,1000,{})
            self.assertEqual((d.mode,d.risk,d.max_positions),(mode,risk,count))
    def test_persisted_minimum_and_renewal(self):
        start=1000
        d=evaluate(84,100,start,{})
        until=start+COOLDOWN
        self.assertEqual(d.state["protect_until"],until)
        for now in [start+1,until-1]:
            # even if DD improved, minimum duration survives persistence/restart
            d=evaluate(100,100,now,json.loads(json.dumps(d.state)))
            self.assertEqual(d.mode,"PROTECT")
            self.assertEqual(d.state["protect_until"],until)
        d=evaluate(85,100,until,d.state)
        self.assertEqual(d.mode,"PROTECT")
        self.assertEqual(d.state["protect_until"],until+COOLDOWN)
        d=evaluate(99,100,until+COOLDOWN,d.state)
        self.assertEqual((d.mode,d.risk,d.max_positions),("DEFENSIVE",1.5,1))
        self.assertEqual(d.state["recovery_until"],until+2*COOLDOWN)
        self.assertEqual(evaluate(99,100,until+2*COOLDOWN,d.state).mode,"NORMAL")
    def test_new_breach_during_recovery(self):
        d=evaluate(80,100,1000,{})
        d=evaluate(99,100,1000+COOLDOWN,d.state)
        d=evaluate(84,100,1001+COOLDOWN,d.state)
        self.assertEqual(d.mode,"PROTECT")
        self.assertEqual(d.state["protect_until"],1001+2*COOLDOWN)
    def test_invalid(self):
        for eq,peak,state in [(math.nan,100,{}),(0,100,{}),(100,math.inf,{}),(100,100,{"protect_until":-1})]:
            with self.assertRaises(ValueError):evaluate(eq,peak,1000,state)
    def test_live_order_estimated_cap(self):
        for cap in (3.,2.5,1.5,0.):
            with tempfile.TemporaryDirectory() as root, patch.dict(os.environ,COUNCIL_LIVE_SIZING="adaptive",COUNCIL_LIVE_MAX_LOSS_USDT="3"):
                calls=[]
                def callback(kind,p):
                    calls.append((kind,p.copy()))
                    return dict(_filled_coins=p["size"],_entry_avg_px=100.,_entry_fee=.01,_entry_fee_ccy="USDT",_confirmed_sl=p["sl"],_confirmed_tp=p["tp2"],_sl_algo_id="oid")
                bot=CouncilLiveBot("SOL/USDT:USDT",20,20,False,str(Path(root)/"state.json"),callback,5)
                result=bot.council_open("V8.4",plan(),vote(),100.,int(time.time()),50,50,0,5,20,True,live_risk_cap=cap)
                if not cap:
                    self.assertIsNone(result);self.assertFalse(calls);continue
                self.assertIsNotNone(result)
                self.assertLessEqual(calls[0][1]["risk_usdt"],cap+1e-8)
                self.assertEqual(calls[0][1]["sl"],plan()["sl"])
                self.assertAlmostEqual(calls[0][1]["tp2"],101.12)
