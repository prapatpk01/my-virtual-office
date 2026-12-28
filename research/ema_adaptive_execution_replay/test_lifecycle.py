import os,tempfile,unittest
from dataclasses import replace
from lifecycle import Plan,Replay,Blocked,choose

P=Plan("TH_V22","BTC","LONG","fixture-1","2","95","106.75","100")
Q=Plan("EMA_V31B","SOL","SHORT","fixture-2","3","105","93.25","100")
X=Plan("XAU_V11","XAU","LONG","fixture-3","1","95","106.75","100")

class TestReplay(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.path=os.path.join(self.tmp.name,"fixture.sqlite")
        self.r=Replay(self.path,max_slots=2)
    def tearDown(self):
        self.r.close()
        self.tmp.cleanup()
    def opened(self,p=P,tag="p"):
        k=self.r.reserve(p)
        self.r.apply(k,tag+"-ack","ACK")
        self.r.apply(k,tag+"-fill","ENTRY_FILL",qty=p.qty)
        self.r.apply(k,tag+"-sl","PROTECTION",qty=p.qty,sl=p.sl)
        return k
    def test_priority(self):
        self.assertEqual(choose([replace(P,engine="EMA_V31B"),P]),P)
    def test_independent(self):
        self.assertEqual(choose([Q]),Q)
    def test_mixed_scan_blocked(self):
        with self.assertRaises(Blocked):choose([P,Q])
    def test_ack_is_not_fill(self):
        k=self.r.reserve(P);self.r.apply(k,"a","ACK")
        self.assertEqual(self.r.get(k)["filled"],"0")
        with self.assertRaises(Blocked):self.r.reserve(Q)
    def test_restart_intent_and_dedup(self):
        k=self.r.reserve(P)
        self.r.apply(k,"a","ACK")
        self.r.close();self.r=Replay(self.path,max_slots=2)
        self.assertEqual(self.r.get(k)["state"],"ACK")
        self.assertFalse(self.r.apply(k,"a","ACK"))
        with self.assertRaises(Blocked):self.r.apply(k,"a","ENTRY_FILL",qty="1")
    def test_partial_fill_unprotected(self):
        k=self.r.reserve(P);self.r.apply(k,"f1","ENTRY_FILL",qty="1")
        with self.assertRaises(Blocked):self.r.apply(k,"bad","PROTECTION",qty="2",sl="95")
        self.r.apply(k,"sl1","PROTECTION",qty="1",sl="95")
        self.r.apply(k,"f2","ENTRY_FILL",qty="1")
        self.assertEqual(self.r.get(k)["state"],"UNPROTECTED")
        self.r.apply(k,"sl2","PROTECTION",qty="2",sl="95")
        self.assertEqual(self.r.get(k)["protected"],"2")
    def test_wrong_stop_blocked(self):
        k=self.r.reserve(P);self.r.apply(k,"f","ENTRY_FILL",qty="2")
        with self.assertRaises(Blocked):self.r.apply(k,"bad","PROTECTION",qty="2",sl="90")
    def test_excess_fill_blocked(self):
        k=self.r.reserve(P)
        with self.assertRaises(Blocked):self.r.apply(k,"bad","ENTRY_FILL",qty="3")
    def test_one_symbol(self):
        self.opened()
        with self.assertRaises(Blocked):self.r.reserve(replace(P,bar="next"))
    def test_slots(self):
        self.opened();self.opened(Q,"q")
        with self.assertRaises(Blocked):self.r.reserve(X)
    def test_partial_tp_not_close(self):
        k=self.opened();self.r.apply(k,"tp1","EXIT_FILL",qty="1")
        self.assertEqual(self.r.summary()["closed"],0)
        self.r.apply(k,"sl-rem","PROTECTION",qty="1",sl="95")
        self.r.apply(k,"tp2","EXIT_FILL",qty="1")
        with self.assertRaises(Blocked):self.r.apply(k,"flat-bad","FLAT",positions=0,orders=0,plans=1,net="1.45")
        self.r.apply(k,"flat-ok","FLAT",positions=0,orders=0,plans=0,net="1.45")
        self.assertEqual(self.r.summary(),{"closed":1,"net":"1.45"})
    def test_lock_evidence_tightens_and_recovers_after_restart(self):
        k=self.opened();self.r.apply(k,"tp1","EXIT_FILL",qty="1")
        self.r.close();self.r=Replay(self.path,max_slots=2)
        with self.assertRaises(Blocked):self.r.apply(k,"bad-lock","LOCK_EVIDENCE",qty="1",sl="90")
        self.r.apply(k,"lock","LOCK_EVIDENCE",qty="1",sl="100")
        self.assertEqual(self.r.get(k)["stop"],"100")
        self.assertEqual(self.r.get(k)["state"],"PROTECTED")
    def test_short_lock_direction(self):
        k=self.opened(Q);self.r.apply(k,"tp1","EXIT_FILL",qty="1")
        with self.assertRaises(Blocked):self.r.apply(k,"bad-lock","LOCK_EVIDENCE",qty="2",sl="108")
        self.r.apply(k,"lock","LOCK_EVIDENCE",qty="2",sl="99")
        self.assertEqual(self.r.get(k)["stop"],"99")
    def test_xau_single_target(self):
        k=self.opened(X)
        with self.assertRaises(Blocked):self.r.apply(k,"partial","EXIT_FILL",qty=".5")
        self.r.apply(k,"target","EXIT_FILL",qty="1")
        self.r.apply(k,"flat","FLAT",positions=0,orders=0,plans=0,net="0.5")
        self.assertEqual(self.r.summary()["closed"],1)
    def test_xau_wrong_engine(self):
        with self.assertRaises(Blocked):replace(P,asset="XAU").validate()
    def test_invalid_numbers(self):
        with self.assertRaises(Blocked):replace(P,qty="NaN").validate()
    def test_negative_balance_net_accepted(self):
        k=self.opened(Q);self.r.apply(k,"stopped","EXIT_FILL",qty="3")
        self.r.apply(k,"flat","FLAT",positions=0,orders=0,plans=0,net="-2.01")
        self.assertEqual(self.r.summary()["net"],"-2.01")
    def test_close_replay_not_double_counted(self):
        k=self.opened();self.r.apply(k,"exit","EXIT_FILL",qty="2")
        f=dict(positions=0,orders=0,plans=0,net="1")
        self.r.apply(k,"close","FLAT",**f);self.assertFalse(self.r.apply(k,"close","FLAT",**f))
        self.assertEqual(self.r.summary()["closed"],1)

if __name__=="__main__":unittest.main(verbosity=2)
