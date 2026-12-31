import os,tempfile,time,unittest
from unittest.mock import patch
from trading.adaptive_v11 import extend,profile
from trading.adaptive_council import *
from trading.adaptive_council_live import CouncilLiveBot
from trading import aegis_v22 as ae
from trading.adaptive_v10_live import Gate

def opinions(side="LONG",n=3):
    return [Opinion(v,v,side if i<n else "NEUTRAL",i==0) for i,v in enumerate(LIVE_VERSIONS)]
class V11(unittest.TestCase):
    def test_votes(self):
        self.assertEqual(entry(opinions()).action,"PASS")
        self.assertEqual(entry(opinions(n=2)).action,"WATCH")
        x=opinions();x[1]=Opinion(VERSIONS[1],VERSIONS[0],"LONG")
        self.assertEqual(entry(x,require_independent=False).action,"WATCH")
        x=opinions()
        for i in (1,2):x[i]=Opinion(VERSIONS[i],VERSIONS[i],"LONG",strong=False)
        self.assertEqual(entry(x).action,"WATCH")
        self.assertEqual(ae.entry(opinions(),ae.Emergency("CRITICAL"),{}).action,"VETO")
    def test_review(self):
        self.assertEqual(review(opinions("SHORT",4),"LONG",ReviewState("b"),300,structure_exit=True).action,"EXIT")
        s=ReviewState("a")
        for bar,result in [(300,"HOLD"),(300,"HOLD"),(900,"HOLD"),(1200,"EXIT")]:
            self.assertEqual(review(opinions("SHORT"),"LONG",s,bar).action,result)
    def test_profile_and_trigger(self):
        rows=[[1700000100+i*300,100,101,99,100,10] for i in range(100)]
        for r in rows[-13:-1]:r[1:5]=[101,102,100,101]
        rows[-1][1:]=[100,101.2,98.8,101,20]
        vp=profile(rows[:-1]);self.assertTrue(vp["val"]<=vp["poc"]<=vp["vah"])
        plans={};inds={};bar=rows[-1][0]+300
        ops=extend("SOL/USDT:USDT",opinions()[:3],plans,inds,rows,bar,101,.0006,.0001)
        self.assertTrue(ops[-1].candidate,inds)
        self.assertEqual(inds["E5"]["poc"],vp["poc"])
        self.assertFalse(extend("SOL",opinions()[:3],{}, {},rows,bar+300,101,.0006,.0001)[-1].fresh)
    def test_breakout(self):
        rows=[[1700000100+i*300,100,101,99,100,10] for i in range(100)]
        rows[-1][1:]=[100,102,99.5,101.5,20]
        plans={}
        ops=extend("BTC/USDT:USDT",opinions()[:3],plans,{},rows,rows[-1][0]+300,101.5,.0006,.0001)
        self.assertTrue(ops[3].candidate)
        self.assertEqual(ops[1].family,"SMC92")
    def test_mock_execution(self):
        for name,style in [("E4","BREAKOUT"),("E5","AUCTION")]:
            for side in SIDES:
                with tempfile.TemporaryDirectory() as root,patch.dict(os.environ,COUNCIL_LIVE_SIZING="adaptive"):
                    def cb(k,p):
                        self.assertLessEqual(p["risk_usdt"],1.00001)
                        return dict(_filled_coins=p["size"],_entry_avg_px=100.,_entry_fee=.01,_entry_fee_ccy="USDT",_confirmed_sl=p["sl"],_confirmed_tp=p["tp2"],_sl_algo_id="oid")
                    b=CouncilLiveBot("SOL/USDT:USDT",20,20,False,root+"/s",cb,5)
                    ops=[Opinion(v,v,side,v==name) for v in LIVE_VERSIONS]
                    p=dict(entry=100,side=side,style=style,sl=99 if side=="LONG" else 101)
                    e=b.council_open(name,p,entry(ops),100,int(time.time()),50,50,0,5,20,True,live_risk_cap=1)
                    self.assertTrue(e["single_tp"]);self.assertEqual(e["council_origin"],name)
