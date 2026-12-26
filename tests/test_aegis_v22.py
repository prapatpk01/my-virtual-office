import unittest
from dataclasses import replace
from trading import aegis_v22 as e, adaptive_council as c
from trading import aegis_v21

def bars(n=420):
    start=1800000000-420*300
    return [(start+i*300,100+i*.01,100+i*.01+.1,100+i*.01-.1,100+i*.01+.02,100.) for i in range(n)]

def ops():
    return [c.Opinion(c.VERSIONS[0],"SIMPLE","LONG",True),c.Opinion(c.VERSIONS[1],"SIMPLE","LONG"),c.Opinion(c.VERSIONS[2],"SMC84","LONG",strong=False)]

class EmergencyTests(unittest.TestCase):
    def test_normal_parity(self):
        self.assertEqual(e.entry(ops(),e.Emergency(),{}),c.entry(ops(),require_independent=False))
        self.assertEqual(e.review_opinions(ops(),e.Emergency(),{}),ops())
    def test_independent_and_origin(self):
        mode=e.Emergency("ELEVATED")
        self.assertEqual(e.entry(ops(),mode,{"LONG":{"SIMPLE":True}}).reason,"EMERGENCY_WAIT_CONFIRMATION")
        q=e.entry(ops(),mode,{"LONG":{"SIMPLE":True,"SMC84":True}})
        self.assertEqual((q.action,q.independent),("PASS",2))
        self.assertEqual(e.entry(ops(),e.Emergency("CRITICAL"),{"LONG":{"SIMPLE":True,"SMC84":True}}).action,"VETO")
    def test_original_conflict_not_hidden(self):
        o=ops();o[-1]=replace(o[-1],side="SHORT",strong=True)
        self.assertEqual(e.entry(o,e.Emergency("ELEVATED"),{"LONG":{"SIMPLE":True}}).reason,"CLEAR_DIRECTION_CONFLICT")
        self.assertEqual(e.entry(ops(),e.Emergency("ELEVATED"),{},aegis_block=True).reason,"AEGIS_V2")
    def test_review_extra_confirmations_no_duplicate(self):
        o=ops();m=e.Emergency("ELEVATED")
        checks={"LONG":{"SIMPLE":True,"SMC84":False}}
        state=c.ReviewState("p")
        self.assertEqual(c.review(e.review_opinions(o,m,checks),"SHORT",state,300,aegis_adverse_critical=True).action,"HOLD")
        checks["LONG"]["SMC84"]=True
        self.assertEqual(c.review(e.review_opinions(o,m,checks),"SHORT",state,600,aegis_adverse_critical=True).action,"EXIT")
        self.assertEqual(c.review(e.review_opinions(o,m,checks),"SHORT",state,600,aegis_adverse_critical=True).action,"HOLD")
    def test_stale_opinion_never_counts(self):
        o=ops();o[-1]=replace(o[-1],fresh=False)
        self.assertEqual(e.entry(o,e.Emergency("ELEVATED"),{"LONG":{"SIMPLE":True,"SMC84":True}}).action,"WATCH")
    def test_missing_extra_evidence_keeps_baseline_review(self):
        self.assertEqual(e.review_opinions(ops(),e.Emergency("ELEVATED"),{}),ops())
    def test_wick_and_recovery(self):
        r=bars();t,o,h,l,cl,v=r[-1];prev=r[-2][4]
        r[-1]=(t,prev,prev+1,prev-1,prev,300.)
        end=t+300
        self.assertTrue(aegis_v21.inspect_adaptive(r,end).wick_watch)
        self.assertEqual(e.detect(r,end).reason,"WICK_SPIKE")
        for n in (1,2):
            r.append((t+n*300,prev,prev+.1,prev-.1,prev,100))
        self.assertEqual(e.detect(r,end+600).mode,"NORMAL")
    def test_critical_and_cooldown(self):
        r=bars();t,o,h,l,cl,v=r[-1];prev=r[-2][4]
        r[-1]=(t,prev,prev+2,prev-.05,prev+1.95,500.)
        end=t+300
        self.assertEqual(e.detect(r,end).mode,"CRITICAL")
        for n in range(1,6):
            r.append((t+n*300,prev+1.95,prev+2.05,prev+1.85,prev+1.95,100))
            expected="CRITICAL" if n<3 else "ELEVATED" if n<5 else "NORMAL"
            self.assertEqual(e.detect(r,end+n*300).mode,expected)
    def test_evidence_causal_and_missing_data(self):
        r=bars();end=r[-1][0]+300
        a=e.evidence(r,end)
        self.assertTrue(a)
        self.assertEqual(e.evidence(r+[(-1,1,2,1,1,0)],end),{})
        self.assertEqual(e.evidence(r[:-2]+r[-1:],end),{})
        self.assertEqual(e.detect(r,end+300).mode,"ELEVATED")
    def test_aggregate_never_partial(self):
        r=bars();end=r[-1][0]+300
        self.assertTrue(all(x[0]+900<=end-300 for x in e.aggregate(r,900,end-300)))
