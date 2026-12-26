import tempfile,unittest,time,os
from pathlib import Path
from unittest.mock import patch
from trading.adaptive_council import Decision,Opinion,VERSIONS
from trading.adaptive_council_bot import CouncilPaperBot
from trading.adaptive_trading_bot import Position
from trading.adaptive_simple_v93_bot import STYLE as SIMPLE
from trading.adaptive_sk_quality import STYLE as SK

def vote(origin='V8.4',side='LONG',action='PASS'):
 return Decision(action,'TEST',side,2,0,origin,2)
def plan(origin='V8.4',side='LONG',style='SMC_MTF_V2'):
 sg=1 if side=='LONG' else -1
 t1,t2=(1.8,1.8) if style==SIMPLE else (1.5,2.5) if style==SK else (1.22,1.68) if origin=='V8.4' else (1.35,2.10)
 return dict(side=side,entry=100.,sl=100-sg*1.,tp1=100+sg*t1,tp2=100+sg*t2,style=style,profile='strict_wider_reward' if origin=='V9.3S' else '',quality=95,cycle='a',trigger='test',rvol=1.5,atr_1h=1)
def opposing(side='SHORT'):
 return [Opinion(v,f,s) for v,f,s in zip(VERSIONS,('SK','SMC92','SMC84'),(side,side,'LONG'))]
class CouncilBotTest(unittest.TestCase):
 def setUp(self):self.d=tempfile.TemporaryDirectory();self.path=str(Path(self.d.name)/'state.json');self.events=[]
 def tearDown(self):self.d.cleanup()
 def make(self,paper=True):
  def cb(kind,payload):
   self.events.append((kind,dict(payload)));return {'paper':True}
  return CouncilPaperBot('SOL/USDT:USDT',20,20,paper,self.path,cb,5)
 def open(self,b,origin='V8.4',style='SMC_MTF_V2',side='LONG',allowed=True,action='PASS'):
  return b.council_open(origin,plan(origin,side,style),vote(origin,side,action),100.,int(time.time()//300*300),1000,1000,0,5,20,allowed)
 def test_each_origin_and_original_targets(self):
  for origin,style,targets in [('V8.4','SMC_MTF_V2',(101.22,101.68)),('V9.3S','SMC_MTF_V2',(101.35,102.10)),('V9.3H-SK',SK,(101.5,102.5)),('V9.3H-SK',SIMPLE,(101.8,101.8))]:
   b=self.make();b.position=None;b.symbol_pause_until=0;b.council_entry_bar=-1
   e=self.open(b,origin,style)
   self.assertEqual(e['council_origin'],origin);self.assertEqual((b.position.tp1,b.position.tp2),targets)
   self.assertEqual(b.position.sl,99.);self.assertLessEqual(b.position.initial_risk_usdt,5)
   self.assertEqual(len([x for x in self.events if x[0]=='OPEN_LONG']),1)
   self.events.clear()
 def test_gates(self):
  b=self.make();self.assertIsNone(self.open(b,allowed=False));self.assertIsNone(self.open(b,action='VETO'))
  self.assertFalse(self.events);b.symbol_pause_until=time.time()+1800;self.assertIsNone(self.open(b))
 def test_reduce_restart_and_tp1_preserves_runner(self):
  b=self.make();self.open(b);qty=b.position.size;initial=b.position.initial_size
  a=opposing();self.assertEqual(b.apply_council_review(a,300,100.2)[0].action,'HOLD')
  dec,ev=b.apply_council_review(a,600,100.2);self.assertEqual(dec.action,'REDUCE');self.assertEqual(ev['reason'],'COUNCIL_REDUCE');self.assertAlmostEqual(b.position.size,qty*.5)
  self.assertEqual(b.position.initial_size,initial);self.assertEqual(b.position.sl,99.)
  b=self.make();self.assertTrue(b.position.council_reduced);self.assertAlmostEqual(b.position.size,qty*.5)
  self.assertIsNone(b.apply_council_review(a,600,100.2)[1])
  ev=b.check_price(101.22);self.assertEqual(ev['reason'],'TP1');self.assertAlmostEqual(b.position.size,qty*.25)
  self.assertEqual(b.position.tp2,101.68)
  ev=b.check_price(101.68);self.assertEqual(ev['event'],'CLOSE');self.assertIsNone(b.position)
  self.assertGreater(b.symbol_pause_until,time.time()+1700)
 def test_critical_exit_requires_votes(self):
  b=self.make();self.open(b)
  self.assertIsNone(b.apply_council_review([Opinion(v,v,'NEUTRAL') for v in VERSIONS],300,100.2,True)[1])
  d,e=b.apply_council_review(opposing(),600,100.2,True)
  self.assertEqual(d.action,'EXIT');self.assertEqual(e['reason'],'COUNCIL_EXIT');self.assertFalse(b.position)
 def test_simple_partial_cost_allocation(self):
  b=self.make();self.open(b,'V9.3H-SK',SIMPLE);p=b.position
  qty=p.size;entry_fee=p.entry_fee_usdt;p.funding_total=-.4
  b.apply_council_review(opposing(),300,100.2)
  _,partial=b.apply_council_review(opposing(),600,100.2)
  self.assertAlmostEqual(partial['funding_usdt'],-.2);self.assertAlmostEqual(p.funding_total,-.2)
  ev=b.check_price(101.8)
  self.assertAlmostEqual(ev['funding_usdt'],-.2);self.assertAlmostEqual(partial['entry_fee_usdt']+ev['entry_fee_usdt'],entry_fee)
  self.assertAlmostEqual(partial['size']+ev['size'],qty)
 def test_legacy_not_changed(self):
  b=self.make();b.position=Position('LONG',100,99,99,102,101,102,1,1,'legacy','legacy',time.time());b.save_state()
  self.assertEqual(b.apply_council_review(opposing(),300,100,True),(None,None));self.assertEqual(b.position.size,1)
if __name__=='__main__':unittest.main()
