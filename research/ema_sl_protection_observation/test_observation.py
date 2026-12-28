import ast,copy,unittest
from pathlib import Path
from observation import replay,positive
from decimal import Decimal
source=ast.parse(Path('live_protection_baseline.py').read_text())
source.body=[n for n in source.body if not isinstance(n,ast.ImportFrom) or n.module!='bitget_live']
def strict_positive(v):
    x=positive(v)
    if x is None:raise ValueError('nonpositive')
    return x
ns={'positive':strict_positive};exec(compile(source,'baseline','exec'),ns);validator=ns['stop_for']
P={'market':'XAUUSDT','side':'short','sl':'3630.11','qty':'0.09'}
ROW={'symbol':'XAUUSDT','posSide':'short','planType':'loss_plan','orderId':'fixture','planStatus':'not_trigger','marginCoin':'USDT','triggerType':'mark_price','executePrice':'','orderType':'market','triggerPrice':'3630.11','size':'0.09'}
LEG={'symbol':'XAUUSDT','holdSide':'short','total':'0.09'}
def snap(plans=(),legs=(LEG,)):return {'positions':list(legs),'protection':list(plans)}
class T(unittest.TestCase):
 def test_immediate(self):self.assertEqual(replay(P,[snap([ROW])],validator).state,'VERIFIED')
 def test_delayed(self):
  r=replay(P,[snap(),snap(),snap(),snap([ROW])],validator);self.assertEqual((r.state,r.samples),('VERIFIED',4))
 def test_unavailable_then_present(self):self.assertEqual(replay(P,[None,snap([ROW])],validator).state,'VERIFIED')
 def test_all_missing(self):self.assertEqual(replay(P,[None,snap(),snap()],validator).state,'UNVERIFIED')
 def test_wrong_price(self):self.assertEqual(replay(P,[snap([dict(ROW,triggerPrice='3630.12')]),snap([ROW])],validator).state,'CONTRADICTORY')
 def test_wrong_quantity(self):self.assertEqual(replay(P,[snap([dict(ROW,size='.08')])],validator).state,'CONTRADICTORY')
 def test_cancelled(self):self.assertEqual(replay(P,[snap([dict(ROW,planStatus='cancelled')])],validator).state,'CONTRADICTORY')
 def test_duplicate(self):self.assertEqual(replay(P,[snap([ROW,ROW])],validator).state,'CONTRADICTORY')
 def test_missing_owned_position(self):self.assertEqual(replay(P,[snap([ROW],[])],validator).state,'CONTRADICTORY')
 def test_wrong_owned_quantity(self):self.assertEqual(replay(P,[snap([ROW],[dict(LEG,total='.08')])],validator).state,'CONTRADICTORY')
 def test_no_mutation(self):
  ss=[snap(),snap([ROW])];old=copy.deepcopy((P,ss));replay(P,ss,validator);self.assertEqual((P,ss),old)
if __name__=='__main__':unittest.main()
