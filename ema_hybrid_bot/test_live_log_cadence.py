import ast,logging,unittest
from pathlib import Path
tree=ast.parse(Path('live_runtime.py').read_text())
cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='RoutineLogCadence')
ns={'logging':logging};exec(compile(ast.Module(body=[cl],type_ignores=[]),'test','exec'),ns)
class T(unittest.TestCase):
 def setUp(self):self.f=ns['RoutineLogCadence']()
 def call(self,msg,at=900,level=logging.INFO):
  r=logging.LogRecord('test',level,'',0,msg,(),None);r.created=at;return self.f.filter(r)
 def test_interval(self):
  m='[EMA BITGET] PILOT GET OK | funded=True | positions=0'
  self.assertTrue(self.call(m));self.assertFalse(self.call(m,920));self.assertFalse(self.call(m,1799));self.assertTrue(self.call(m,1800))
 def test_transition(self):
  m='[EMA BITGET] PILOT GET OK | funded=True | positions='
  self.assertTrue(self.call(m+'0'));self.assertTrue(self.call(m+'1',920))
 def test_lock(self):
  m='[LIVE PILOT] no remaining eligible attempts; new entries locked; manual review required'
  self.assertTrue(self.call(m));self.assertFalse(self.call(m,920));self.assertFalse(self.call(m,1799));self.assertTrue(self.call(m,1800))
 def test_scan_and_error(self):
  for level in (logging.INFO,logging.WARNING,logging.ERROR):
   self.assertTrue(self.call('[LIVE SCAN] XAU WAIT',920,level))
   self.assertTrue(self.call('[LIVE SCAN] XAU WAIT',921,level))
  m='[LIVE PILOT] no remaining eligible attempts; new entries locked; manual review required'
  self.assertTrue(self.call(m,920,logging.ERROR));self.assertTrue(self.call(m,921,logging.ERROR))
 def test_readiness(self):
  a='[EMA LIVE READINESS] BTC/USDT | margin=crossed'; b='[EMA LIVE READINESS] SOL/USDT | margin=crossed'
  self.assertTrue(self.call(a));self.assertTrue(self.call(b));self.assertFalse(self.call(a,920));self.assertFalse(self.call(b,920))
 def test_metadata(self):
  m='[EMA XAU CONTRACT GET] min_base=0.01';self.assertTrue(self.call(m));self.assertFalse(self.call(m,920));self.assertTrue(self.call(m+' changed',940))
if __name__=='__main__':unittest.main()
