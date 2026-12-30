import unittest,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.grid_stats import stats,history,record

class StatsTests(unittest.TestCase):
    def setUp(self):
        self.b=dict(legs={},cash=300,closed=0,cooldown=0)
        self.v=dict(side="long",qty="0.002",entry=48000,tp=48300,sl=47600)

    def test_empty(self):
        self.assertIn("WR —",stats(self.b,None,True,0))

    def test_restart(self):
        b=self.b
        for i in range(12):
            record(b,"long1",self.v,100+i,"TP" if i else "SL",48000+i,1 if i else -2,.05)
            b["closed"]+=1
        b=json.loads(json.dumps(b))
        self.assertEqual([r["exit"] for r in b["history"]],list(range(48011,48001,-1)))
        b.update(legs={f"long{i}":self.v for i in range(1,6)},last=48100,anchor=48200,step=192)
        msg=stats(b,None,True,120)
        for x in ("WR 91.7%","PF 5.50","+9.000","0.600","301.00","10/10","5/5"):
            self.assertIn(x,msg)
        self.assertLess(len(msg.encode("utf-16-le"))//2,3900)

    def test_live(self):
        record(self.b,"long1",self.v,100,"CLOSED")
        self.assertIn("รอยืนยัน",history(self.b))
        self.assertNotIn("300.00",stats(self.b,None,False,120))
