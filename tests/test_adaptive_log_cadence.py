import ast,logging,unittest
from pathlib import Path
path = Path(__file__).resolve().parent/'run_bot.py'
if not path.exists(): path=Path(__file__).resolve().parents[1]/'app'/'run_bot.py'
tree=ast.parse(path.read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='LegacyPositionLogCadence')
ns={'logging':logging};exec(compile(ast.Module(body=[cls],type_ignores=[]),'test','exec'),ns)
class CadenceTests(unittest.TestCase):
 def setUp(self):self.f=ns['LegacyPositionLogCadence']()
 def emit(self,at=1000,symbol='SOL',mode='isolated',lev=50,level=logging.WARNING,msg='[LIVE LEGACY POSITION] %s margin=%s leverage=%s; unchanged until flat'):
  r=logging.LogRecord('adaptive',level,'',0,msg,(symbol,mode,lev),None);r.created=at;return self.f.filter(r)
 def test_same_warning_suppressed(self):
  self.assertTrue(self.emit());self.assertFalse(self.emit(at=1040));self.assertFalse(self.emit(at=1799));self.assertTrue(self.emit(at=1800))
 def test_symbol_and_state_change(self):
  self.assertTrue(self.emit());self.assertTrue(self.emit(symbol='BTC'));self.assertTrue(self.emit(lev=25));self.assertFalse(self.emit(lev=25,at=1050))
 def test_other_warnings_errors(self):
  for level in (logging.WARNING,logging.ERROR):
   self.assertTrue(self.emit(level=level,msg='[RECOVERY] %s %s %s'));self.assertTrue(self.emit(level=level,msg='[RECOVERY] %s %s %s'))
 def test_error_not_suppressed(self):
  self.assertTrue(self.emit(level=logging.ERROR));self.assertTrue(self.emit(level=logging.ERROR))
if __name__=='__main__':unittest.main()
