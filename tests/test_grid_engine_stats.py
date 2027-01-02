import copy,json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import grid_engine_stats as es,grid_report_six as report,basket_grid_six as six
from trading.basket_grid import leg_values

T=es.CAP6_START+7200

def row(k,net,opened=T):
    return dict(key="basket1",engine=k,side="long",entry=50000.,exit=50100.,qty=.0002,opened=opened,
                closed=opened+120,reason="TP" if net>0 else "SL",net=net,fee=.015,setup=k+"_TEST_LONG",count=1)

def book():
    return dict(cash=300.,legs={},closed=0,cooldown=0,six=True,v2=True)

def sig(side="LONG",tag="E2_PULLBACK",quarter=None,vwap=None):
    trig=tag+"_"+side
    return dict(hour=side,quarter=quarter or side,bar=1,atr=100,trigger=trig,patterns=[trig],vwap=vwap)

class EngineJournalTests(unittest.TestCase):
    def test_migration_separates_8e_and_cap6(self):
        b=book()
        rows=[row("E2",.2),row("E2",.1,T+100),row("E5",-.25),row("E2",-.4,es.CAP6_START-7200)]
        rows.append(dict(row("E2",-.1),key="E2-1",reason="MIGRATION"))
        b.update(history=rows,closed=5,results=dict(w=2,l=3,flat=0,gains=.3,losses=.75),
                 engines={"E2":dict(n=3,w=2,gain=.3,loss=.4),"E5":dict(n=1,w=0,gain=0.,loss=.25)},
                 eight_stats={"E2":dict(n=1,w=0,gain=0.,loss=.1)})
        es.ensure(b,six.NAMES)
        self.assertEqual(es.counts(b["engines"]["E2"]),(3,2,1,0,0))
        self.assertAlmostEqual(es.averages(b["engines"]["E2"])[0],.15)
        self.assertAlmostEqual(es.averages(b["engines"]["E2"])[1],-.4)
        self.assertEqual(b["cap6_stats"]["E2"]["n"],2)
        self.assertEqual(b["cap6_stats"]["E5"]["n"],1)
        self.assertEqual(len(b["engine_history"]["E2"]),3)
        self.assertNotIn("E2-1",[r["key"] for r in b["engine_history"]["E2"]])
        state=copy.deepcopy(b)
        es.ensure(b,six.NAMES)
        self.assertEqual(b,state)
        self.assertIn("Avg Win +0.1500 · Avg Loss -0.4000",report.engines(b))
        self.assertIn("N 2 · WR 100.0%",report.engines(b,cap6_only=True))
        self.assertIn("HISTORY · E2 · 3/10",report.engine_detail(b,"E2"))
        self.assertNotIn("E5_TEST_LONG",report.engine_detail(b,"E2"))

    def test_unknown_legacy_nonwinners_not_assumed_losses(self):
        b=book()
        b.update(closed=8,engines={"E2":dict(n=5,w=2,gain=.3,loss=.5)},
                 results=dict(w=3,l=3,flat=2),history=[row("E2",-.2)])
        es.ensure(b,six.NAMES)
        r=b["engines"]["E2"]
        self.assertEqual(es.counts(r),(5,2,1,0,2))
        self.assertIsNone(es.averages(r)[1])
        self.assertIn("Avg Loss —",report.engines(b))
        self.assertIn("ไม่ทราบ 2",report.engines(b))
        es.record_engine(b,"E2",dict(row("E2",-.3),max_legs=6))
        self.assertEqual(es.counts(r),(6,2,2,0,2))
        self.assertIsNone(es.averages(r)[1])

    def test_per_engine_journal_and_exact_flat_loss_counts(self):
        b=book();es.ensure(b,six.NAMES)
        for i in range(12):
            es.record_engine(b,"E2",dict(row("E2",.2 if i%3==0 else -.1 if i%3==1 else 0.,T+i*300),max_legs=6))
        es.record_engine(b,"E5",dict(row("E5",-.3),max_legs=6))
        b=json.loads(json.dumps(b))
        self.assertEqual(es.counts(b["engines"]["E2"]),(12,4,4,4,0))
        self.assertEqual(es.averages(b["engines"]["E2"]),(.2,-.1))
        self.assertEqual(len(b["engine_history"]["E2"]),10)
        self.assertEqual(len(b["engine_history"]["E5"]),1)
        self.assertEqual(b["cap6_stats"]["E2"]["n"],12)
        self.assertIn("HISTORY · E2 · 10/10",report.engine_detail(b,"E2"))
        self.assertIn("avg_win=+0.2000 avg_loss=-0.1000",report.engine_log(b))
        for part in report.chunks(report.engine_detail(b,"E2")):
            self.assertLessEqual(len(part.encode("utf-16-le"))//2,3900)

    def test_e2_vwap_floor_and_existing_basket_unchanged(self):
        b=book();s=sig(vwap=50100.)
        six.advance(b,s,50000.,T)
        a=b["basket"]
        self.assertEqual(a["vwap_min_r"],.1)
        self.assertEqual(six.advance(b,s,50100.,T+60),"HOLD")
        self.assertEqual(six.advance(b,s,50200.,T+120),"CLOSE_TP")
        self.assertEqual(b["history"][0]["exit_detail"],"VWAP_RETURN")
        self.assertIn("avg_win=",report.trade_log(b,"CLOSE_TP"))
        self.assertEqual(b["cap6_stats"]["E2"]["n"],1)
        b=book()
        six.five.advance(b,s,50000.,T,max_legs=6)
        self.assertNotIn("vwap_min_r",b["basket"])
        self.assertEqual(six.advance(b,s,50100.,T+60),"CLOSE_TP")
        b=book();other=sig(tag="E1_WT_HAMMER",vwap=50100.)
        six.advance(b,other,50000.,T)
        self.assertNotIn("vwap_min_r",b["basket"])
        self.assertEqual(six.advance(b,other,50100.,T+60),"CLOSE_TP")

    def test_e2_m15_blocks_third_only_then_resumes_and_keeps_sl(self):
        for side,d,opposite in (("LONG",1,"SHORT"),("SHORT",-1,"LONG")):
            b=book();s=sig(side)
            six.advance(b,s,50000.,T)
            step=b["step"];s["quarter"]=opposite
            self.assertEqual(six.advance(b,s,50000-d*step,T+60),"ADD")
            self.assertEqual(six.advance(b,s,50000-2*d*step,T+120),"ADD_PAUSED")
            self.assertIn("M15 สวนทาง",report.scan_log(b,s,b["last"],"ADD_PAUSED"))
            s["quarter"]="RANGE"
            self.assertEqual(six.advance(b,s,50000-2*d*step,T+180),"ADD")
            s["quarter"]=opposite
            self.assertEqual(six.advance(b,s,b["basket"]["stop"],T+240),"CLOSE_SL")
            self.assertEqual(b["engines"]["E2"]["l"],1)
            self.assertEqual(b["cap6_stats"]["E2"]["l"],1)
