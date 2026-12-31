import tempfile, unittest, time
from unittest.mock import patch
from pathlib import Path
from trading.adaptive_council_live import CouncilLiveBot
from test_adaptive_council_bot import vote,plan,opposing

class CouncilLiveTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=str(Path(self.temp.name)/"live.json");self.calls=[]
    def tearDown(self):self.temp.cleanup()
    def callback(self,kind,p):
        self.calls.append(kind)
        if kind.startswith("OPEN"):
            return dict(_filled_coins=p["size"],_entry_avg_px=100.01,_entry_fee=.01,_entry_fee_ccy="USDT",_confirmed_sl=p["sl"],_confirmed_tp=p["tp2"],_sl_algo_id="abc")
        if kind=="AMEND_SL":return dict(_amended=True,_confirmed_sl=p["new_sl"])
        return dict(_exit_fill_sz=p["size"],_exit_avg_px=p["price"],_exit_fee=.01,_exit_fee_ccy="USDT",_remaining_protected=True)
    def make(self,cb=None):return CouncilLiveBot("SOL/USDT:USDT",20,20,False,self.path,cb or self.callback,5)
    def enter(self,b):return b.council_open("V8.4",plan(),vote(),100.,int(time.time()//300*300),50,50,0,5,20,True)
    def test_legacy_partial_stop_close_restart(self):
        b=self.make();e=self.enter(b);self.assertEqual(e["accounting_version"],"live_provisional");self.assertEqual(b.position.actual_entry_price,100.01);self.assertEqual(b.position.entry,100.01);self.assertAlmostEqual(b.position.size*100.,400.)
        # Mimic a legacy position written before the rollout.
        b.position.single_tp=False
        b.position.tp1=101.22;b.position.tp2=b.position.tp=101.68
        b.save_state()
        self.assertFalse(b.live_pending);b=self.make();q=b.position.size
        e=b.check_price(101.22);self.assertEqual(e["event"],"PARTIAL");self.assertEqual(b.position.size,q/2);self.assertIn("AMEND_SL",self.calls)
        b=self.make();self.assertTrue(b.position.tp1_hit);e=b.check_price(101.68);self.assertEqual(e["event"],"CLOSE");self.assertIsNone(b.position)
    def test_adaptive_size_preserves_stop_and_targets(self):
        with patch.dict("os.environ",{"COUNCIL_LIVE_SIZING":"adaptive","COUNCIL_LIVE_MAX_LOSS_USDT":"3"}):
            b=self.make();e=self.enter(b)
            self.assertIsNotNone(e);self.assertLess(e["size"]*100,400)
            self.assertEqual(b.position.sl,plan()["sl"])
            self.assertAlmostEqual(b.position.tp1,101.12)
            self.assertAlmostEqual(b.position.tp2,101.12)
    def test_uncertain_open_blocks_restart(self):
        def fail(*a):raise TimeoutError()
        with self.assertRaises(TimeoutError):self.enter(self.make(fail))
        b=self.make();self.assertTrue(b.live_pending)
        with self.assertRaises(RuntimeError):self.enter(b)
        self.assertEqual(self.calls,[])
    def test_review_reduces_live(self):
        b=self.make();self.enter(b);b.apply_council_review(opposing(),300,100.2)
        d,e=b.apply_council_review(opposing(),600,100.2);self.assertEqual(e["reason"],"COUNCIL_REDUCE")
if __name__=="__main__":unittest.main()
