import asyncio,tempfile,time,json,unittest
from pathlib import Path
from unittest.mock import patch
from trading.adaptive_hybrid_sk import HybridSKBot,BUILD,rule_for
from trading.adaptive_hybrid_v93s import HybridV93SBot,BUILD as OLD
from trading.adaptive_sk_history import SKHistory
from trading.adaptive_sk_quality import diagnose,MIN_H1,STYLE
from test_adaptive_v92 import fixture
from test_adaptive_simple_v93 import diag,KW
def candidate(sym,t,price=100,atr=1):
    return dict(symbol=sym,bar_id=t,status="CANDIDATE",reason="PASS",side="LONG",atr=atr,macro=1,sk=2,sk_signal=1,adx=25,chop=45,rvol=1.2)
class TestHybridSK(unittest.TestCase):
    def test_routes(self):
        for x in ('BTC','SOL','XAU','CL','ETH'):
            b=HybridSKBot(x+'/USDT:USDT')
            self.assertEqual(b.simple_route,x=='BTC')
            self.assertEqual(b.sk_route,x in ('SOL','XAU'))
            self.assertIsNone(b.smc_bar(dict(long_signal=True),100,1,True,1000,1000,0,5,20)) if x!='CL' else None
        with self.assertRaises(RuntimeError):HybridSKBot("SOL/USDT:USDT",paper=False)
    def test_sk_position_partial_close_recovery(self):
        with tempfile.TemporaryDirectory() as d,patch('trading.adaptive_hybrid_sk.time.time',return_value=100000):
            s="SOL/USDT:USDT";path=d+'/state.json'
            b=HybridSKBot(s,state_file=path);t=100000
            self.assertIsNone(b.sk_bar(candidate(s,t),100,t,False,1000,1000,0,5,20))
            self.assertIsNone(b.sk_bar(candidate(s,t),100,t,True,1000,1000,0,5,20))
            t+=3600;e=b.sk_bar(candidate(s,t),100,t,True,1000,1000,0,5,20)
            self.assertEqual(e["event"],"OPEN");self.assertEqual(e["entry_build"],BUILD)
            p=b.position;self.assertEqual(p.style,STYLE);self.assertLessEqual(p.initial_risk_usdt,2.5000001)
            self.assertLessEqual(p.size*100,200.000001)
            self.assertAlmostEqual(p.sl,98.5);self.assertAlmostEqual(p.tp1,102.25);self.assertAlmostEqual(p.tp2,103.75)
            original=p.size
            b=HybridSKBot(s,state_file=path);self.assertEqual(b.sk_last,t);self.assertEqual(b.position.entry_build,BUILD)
            self.assertIsNone(b.aegis_exit(100))
            self.assertIsNone(b.check_price(101.5));part=b.check_price(102.4);self.assertEqual(part["reason"],"TP1");self.assertEqual(part["entry_build"],BUILD)
            self.assertAlmostEqual(b.position.sl,100);self.assertAlmostEqual(b.position.size,original*.5)
            b=HybridSKBot(s,state_file=path)
            self.assertIsNone(b.check_price(103.1));e=b.check_price(103.8);self.assertEqual(e["reason"],"TP2");self.assertEqual(e["entry_build"],BUILD)
            self.assertFalse(b.position_open);self.assertEqual(b.symbol_pause_until,101800)
    def test_old_sk_targets_survive_upgrade(self):
        with tempfile.TemporaryDirectory() as d:
            s="XAU/USDT:USDT";path=d+'/state.json';b=HybridSKBot(s,state_file=path)
            e=b.sk_bar(candidate(s,1000),100,1000,True,1000,1000,0,5,20)
            self.assertEqual(e["tp1_r"],1.5);self.assertEqual(e["tp2_r"],2.5)
            # Model an existing pre-change SK trade from persisted state.
            b.position.tp1=101.5;b.position.tp2=103;b.position.tp=103;b.save_state()
            newer=HybridSKBot(s,state_file=path)
            self.assertAlmostEqual(newer.position.tp1,101.5);self.assertAlmostEqual(newer.position.tp2,103)
            part=newer.check_price(101.6);self.assertEqual(part["reason"],"TP1")
            self.assertAlmostEqual(newer.position.sl,100)
            self.assertEqual(newer.check_price(103.2)["reason"],"TP2")
    def test_old_smc_drain_without_repricing(self):
        with tempfile.TemporaryDirectory() as d:
            s="SOL/USDT:USDT";path=d+'/state.json'
            b=HybridV93SBot(s,state_file=path)
            e=b.smc_bar(fixture(),100,1000,True,1000,1000,0,5,20)
            self.assertEqual(e["event"],"OPEN");old=(b.position.sl,b.position.tp1,b.position.tp2)
            new=HybridSKBot(s,state_file=path)
            self.assertEqual(new.position.entry_build,OLD);self.assertEqual((new.position.sl,new.position.tp1,new.position.tp2),old)
            self.assertFalse(new.sk_route)
            close=new.check_price(old[0]);self.assertEqual(close["entry_build"],OLD);self.assertTrue(new.sk_route)
    def test_cost_and_warmup(self):
        b=HybridSKBot("XAU/USDT:USDT")
        self.assertIsNone(b.sk_bar(candidate(b.symbol,1000,atr=.1),100,1000,True,1000,1000,0,5,20))
        self.assertEqual(diagnose(b.symbol,[],3600,100)["reason"],"SK_WARMUP")
    def test_quality_tune_xau_and_sol_diagnostic_and_fill(self):
        import pandas as pd
        from trading.adaptive_sk_quality import RULES
        self.assertEqual(RULES["XAU"]["cost_r"],.22)
        self.assertEqual(RULES["SOL"]["cost_r"],.20)
        closed_at=3600*(MIN_H1+1)
        frame=pd.DataFrame(index=pd.date_range(end=pd.Timestamp(closed_at-3600,unit="s",tz="UTC"),periods=MIN_H1,freq="1h"))
        for asset,expect in [('XAU','PASS'),('SOL','COST_R_GATE')]:
            sym=asset+'/USDT:USDT'
            atr=.14/(.21*1.5)
            features=pd.DataFrame([dict(sk=2.,sk_signal=1.,atr=atr,adx=25.,chop=45.,rvol=1.2,macro=1,long_entry=True,short_entry=False)])
            with patch('trading.adaptive_sk_quality.normalized_frame',return_value=frame),patch('trading.adaptive_sk_quality.features',return_value=features):
                self.assertEqual(diagnose(sym,[],closed_at,100)['reason'],expect)
            b=HybridSKBot(sym)
            e=b.sk_bar(candidate(sym,closed_at,atr=atr),100,closed_at,True,1000,1000,0,5,20)
            if asset=='XAU':
                self.assertEqual(e['event'],'OPEN');self.assertAlmostEqual(e['cost_r'],.21)
                self.assertAlmostEqual(e['tp1_r'],1.5);self.assertAlmostEqual(e['tp2_r'],2.5)
                self.assertLessEqual(b.position.initial_risk_usdt,2.500001)
            else:self.assertIsNone(e)
        b=HybridSKBot("XAU/USDT:USDT")
        self.assertIsNone(b.sk_bar(candidate(b.symbol,closed_at,atr=.14/(.23*1.5)),100,closed_at,True,1000,1000,0,5,20))
    def test_cl_quality_tune_preflight_and_execution(self):
        from trading.adaptive_hybrid_sk import smc_preflight
        from trading.adaptive_hybrid_v93s import smc_preflight as previous_preflight
        sym='CL/USDT:USDT'
        i=fixture(sl=99.2)
        self.assertEqual(previous_preflight(sym,i,100)[1],'COST_R_GATE')
        self.assertEqual(smc_preflight(sym,i,100)[1],'PASS')
        self.assertEqual(smc_preflight(sym,fixture(sl=99.26),100)[1],'COST_R_GATE')
        b=HybridSKBot(sym)
        e=b.smc_bar(i,100,1000,True,1000,1000,0,5,20)
        self.assertEqual(e['event'],'OPEN')
        self.assertAlmostEqual(b.position.tp1,101.08)
        self.assertAlmostEqual(b.position.tp2,101.68)
        self.assertLessEqual(b.position.initial_risk_usdt,2.500001)
        self.assertLessEqual(b.position.size*100,200.000001)
        self.assertIsNone(HybridSKBot(sym).smc_bar(fixture(sl=99.26),100,1000,True,1000,1000,0,5,20))
    def test_history_pagination_restart_incremental(self):
        class Fake:
            calls=0
            async def fetch_ohlcv(self,symbol,tf,limit,since):
                self.calls+=1;return [[since+(j+1)*3600000,100,101,99,100,1] for j in range(limit)]
        async def test():
            with tempfile.TemporaryDirectory() as d:
                e=Fake();h=SKHistory(e,d);t=1700000000//3600*3600
                rows=await h.refresh("SOL/USDT:USDT",t)
                self.assertEqual(len(rows),1600);self.assertEqual(rows[-1][0]//1000+3600,t)
                self.assertLessEqual(e.calls,9)
                e=Fake();h=SKHistory(e,d);rows=await h.refresh("SOL/USDT:USDT",t+3600)
                self.assertEqual(len(rows),1600);self.assertEqual(e.calls,1)
                self.assertEqual(rows[-1][0]//1000,t)
        asyncio.run(test())
if __name__=="__main__":unittest.main()
