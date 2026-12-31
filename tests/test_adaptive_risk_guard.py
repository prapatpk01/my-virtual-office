import json, math, os, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
from trading.adaptive_risk_guard import evaluate, COOLDOWN
from trading.adaptive_council_live import CouncilLiveBot
from test_adaptive_council_bot import plan, vote

class RiskGuard(unittest.TestCase):
    def test_boundaries(self):
        for equity,mode,risk,count in [(100,"NORMAL",2,2),(95.01,"NORMAL",2,2),(95,"CAUTION",1.5,1),(90.01,"CAUTION",1.5,1),(90,"DEFENSIVE",1.,1),(85.01,"DEFENSIVE",1.,1),(85,"PROTECT",0,0)]:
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
        self.assertEqual((d.mode,d.risk,d.max_positions),("DEFENSIVE",1.,1))
        d=evaluate(81,100,until+1,json.loads(json.dumps(d.state)))
        self.assertEqual(d.mode,"DEFENSIVE")
        d=evaluate(80,100,until+2,d.state)
        until+=2
        self.assertEqual(d.mode,"PROTECT")
        self.assertEqual(d.state["protect_until"],until+COOLDOWN)
        d=evaluate(99,100,until+COOLDOWN,d.state)
        self.assertEqual((d.mode,d.risk,d.max_positions),("DEFENSIVE",1.,1))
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
    def test_hard_execution_ceiling(self):
        from trading.adaptive_risk_guard import effective_live_cap, order_risk_allowed
        self.assertEqual(effective_live_cap(3),2)
        self.assertEqual(effective_live_cap(.75),.75)
        for cap in (2.,1.5,1.):
            self.assertTrue(order_risk_allowed(cap,cap,3))
            self.assertFalse(order_risk_allowed(cap+.01,cap,3))
        for invalid in (0,-1,float("nan"),float("inf"),None):
            self.assertFalse(order_risk_allowed(invalid,2,3))
        self.assertFalse(order_risk_allowed(1,0,3))
        self.assertFalse(order_risk_allowed(2.01,3,3))
        self.assertFalse(order_risk_allowed(1,2,.75))
    def test_live_order_estimated_cap(self):
        for cap in (2.,1.5,1.,0.):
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

class OneEntryAuthorization(unittest.TestCase):
    def test_only_once_and_expiry(self):
        from trading.adaptive_risk_guard import (ONE_ENTRY_EXPIRES, one_entry_available,
            one_entry_decision, reserve_one_entry)
        now=ONE_ENTRY_EXPIRES-600
        guard=evaluate(43.06,52.59,now,{})
        self.assertTrue(one_entry_available({},now))
        d,manual=one_entry_decision(guard,{},now,0,3.)
        self.assertTrue(manual)
        self.assertEqual((d.mode,d.risk,d.max_positions,d.reason),("ONE_ENTRY_OVERRIDE",1.,1,"PASS"))
        self.assertEqual(d.state,guard.state)
        # Reservation happens before an actual exchange submission and survives restart.
        account=json.loads(json.dumps(reserve_one_entry({},now,"SOL")))
        self.assertFalse(one_entry_available(account,now+1))
        self.assertEqual(one_entry_decision(guard,account,now+1,0,3.),(guard,False))
        with self.assertRaises(ValueError): reserve_one_entry(account,now+1,"BTC")
        self.assertFalse(one_entry_available({},ONE_ENTRY_EXPIRES))
    def test_existing_positions_and_no_increase_in_cap(self):
        from trading.adaptive_risk_guard import ONE_ENTRY_EXPIRES,one_entry_decision
        now=ONE_ENTRY_EXPIRES-10
        guard=evaluate(43.06,52.59,now,{})
        self.assertEqual(one_entry_decision(guard,{},now,1,3.),(guard,False))
        self.assertEqual(one_entry_decision(guard,{},now,0,2.)[0].risk,1.)
        self.assertEqual(one_entry_decision(guard,{},now,0,0.),(guard,False))
        self.assertEqual(one_entry_decision(guard,{},ONE_ENTRY_EXPIRES,0,3.),(guard,False))
        normal=evaluate(52,52.59,now,{})
        self.assertEqual(one_entry_decision(normal,{},now,0,3.),(normal,False))
