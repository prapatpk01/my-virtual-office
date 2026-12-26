import json, tempfile, unittest,time,os
from pathlib import Path
from unittest.mock import patch
from trading.adaptive_council import Opinion,VERSIONS,entry
from trading.adaptive_council_shadow import valid_window
from trading.adaptive_council_bot import CouncilPaperBot
from test_adaptive_council_bot import plan,vote,opposing
from run_bot import apply_council_account_event,_trade_analytics,trade_text,reporting_trades,reset_stats_metadata

class AuditTest(unittest.TestCase):
    def setUp(self):
        self.d=tempfile.TemporaryDirectory();self.root=Path(self.d.name);self.path=str(self.root/'state.json')
    def tearDown(self):self.d.cleanup()
    def bot(self):return CouncilPaperBot('SOL/USDT:USDT',20,20,True,self.path,lambda *a:{'paper':True},5)
    def open(self,b,bar=900):
        return b.council_open('V8.4',plan(),vote(),100.,bar,1000,1000,0,5,20,True)
    def test_atomic_outbox_and_restart(self):
        b=self.bot();opened=self.open(b);restarted=self.bot()
        self.assertEqual(restarted.council_outbox,[opened]);restarted.acknowledge_event(opened)
        restarted.apply_council_review(opposing(),1200,100.2)
        _,partial=restarted.apply_council_review(opposing(),1500,100.2)
        restart=self.bot()
        self.assertEqual(restart.council_outbox,[partial]);self.assertTrue(restart.position.council_reduced)
        self.assertIsNone(restart.apply_council_review(opposing(),1500,100.2)[1])
        account={'realized_pnl':0.};account_path=str(self.root/'account.json');event_id='p:PARTIAL:COUNCIL_REDUCE'
        apply_council_account_event(account,account_path,partial,event_id)
        recovered=json.loads(Path(account_path).read_text())
        apply_council_account_event(recovered,account_path,partial,event_id)
        self.assertAlmostEqual(recovered['realized_pnl'],partial['pnl'])
        restart.acknowledge_event(partial)
        close=restart.check_price(98.9);self.assertEqual(self.bot().council_outbox,[close])
        self.assertFalse(self.bot().position)
        rows=_trade_analytics([dict(e,timestamp=e['paper_event_ts']) for e in (opened,partial,close)])
        self.assertEqual(len(rows),1);self.assertAlmostEqual(rows[0]['net_pnl'],partial['pnl']+close['pnl'])
        self.assertEqual(rows[0]['close']['council_origin'],'V8.4')
        self.assertIn("V8.4",trade_text("CLOSE_FULL",close,True))
    def test_failed_state_write_rolls_back(self):
        b=self.bot()
        with patch('trading.adaptive_simple_v93_bot.os.replace',side_effect=OSError('simulated disk error')):
            with self.assertRaises(OSError):self.open(b)
        self.assertIsNone(b.position);self.assertEqual(b.council_outbox,[])
        self.assertTrue(self.open(b))
    def test_same_bar_does_not_reopen_after_restart(self):
        b=self.bot();e=self.open(b);b.acknowledge_event(e)
        e=b.check_price(98.9);b.acknowledge_event(e)
        b=self.bot();b.symbol_pause_until=0;b.blocked_amd_cycle_id=""
        self.assertIsNone(self.open(b));self.assertIsNotNone(self.open(b,1200))
    def test_stale_duplicate_missing_ohlcv(self):
        rows=[[i*300,100,101,99,100,10] for i in range(5)]
        self.assertTrue(valid_window(rows,300,1500,True))
        self.assertFalse(valid_window(rows,300,1800,True))
        self.assertFalse(valid_window(rows[:2]+rows[3:],300,1500,True))
        self.assertFalse(valid_window(rows+[rows[-1]],300,1500,False))
        self.assertFalse(valid_window(rows[:-1]+[[1200,100,90,99,100,10]],300,1500,True))
        self.assertTrue(valid_window(rows[:2]+rows[3:],300,1500,False))
    def test_loss_quality_candidate_abstains_before_vote(self):
        b=self.bot();b.recent_outcomes=['L','W','L']
        ops=[Opinion('V9.3H-SK','SK','LONG',False),Opinion('V9.3S','SMC92','NEUTRAL',False),Opinion('V8.4','SMC84','LONG',True)]
        p=plan();p['quality']=70
        self.assertEqual(entry(ops,require_independent=False).action,'PASS')
        revised=b.eligible_opinions(ops,{'V8.4':p},{'V8.4':{'tss_bias':'LONG','structure_bias':'NEUTRAL'}})
        self.assertEqual(entry(revised,require_independent=False).reason,'NO_CANDIDATE')
    def test_paper_guard_rejects_real_mode(self):
        with self.assertRaises(RuntimeError):CouncilPaperBot('SOL/USDT:USDT',20,20,False,self.path,None,5)
    def test_stats_reset_retains_risk_ledger_and_is_once_only(self):
        path=str(self.root/'stats.json');meta={'started_at':1}
        events=[{'position_id':'old','event':'CLOSE','timestamp':10,'pnl':-2},{'position_id':'open','event':'OPEN','timestamp':11},{'position_id':'open','event':'PARTIAL','timestamp':12,'pnl':1}]
        self.assertTrue(reset_stats_metadata(meta,path,20,'request'))
        self.assertFalse(reset_stats_metadata(meta,path,30,'request'))
        self.assertEqual(meta['started_at'],20);self.assertEqual(reporting_trades(events,20),[])
        self.assertEqual(len(events),3)
        events.append({'position_id':'open','event':'CLOSE','timestamp':21,'pnl':2})
        self.assertEqual(len(reporting_trades(events,20)),3)
        reset_stats_metadata(meta,path,40)
        self.assertFalse(reset_stats_metadata(meta,path,50,'request'))
        self.assertEqual(json.loads(Path(path).read_text())['started_at'],40)
    def test_account_write_failure_is_retryable(self):
        account={'realized_pnl':0.};e={'pnl':1.5}
        with patch('run_bot.save_json',side_effect=OSError):
            with self.assertRaises(OSError):apply_council_account_event(account,str(self.root/'a.json'),e,'p')
        self.assertEqual(account['realized_pnl'],0)
        apply_council_account_event(account,str(self.root/'a.json'),e,'p')
        self.assertEqual(account['realized_pnl'],1.5)

if __name__=='__main__':unittest.main()
