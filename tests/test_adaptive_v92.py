import sys,time,tempfile,unittest,os
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from trading import adaptive_v92 as v
from trading.adaptive_trading_bot import TradingBot,Position

def fixture(side='LONG',sl=98.8,price=100.):
    s=1 if side=='LONG' else -1; suffix=side.lower()
    return dict(schema='adaptive-smc-mtf-v2',long_signal=side=='LONG',short_signal=side=='SHORT',
        tss_bias=side,structure_bias=side,structure='HH/HL' if s==1 else 'LH/LL',amd_phase='DISTRIBUTION_'+side,
        close=price,sl=sl,atr5=1.,**{'quality_'+suffix:dict(score=95.,veto=False),'zone_'+suffix:dict(type='FVG',valid=True,zone_high=price-.2 if s==1 else price+.3,zone_low=price-.3 if s==1 else price+.2,age=4,v92_fresh=True),
        'mss_'+suffix:dict(valid=True,displacement=True,age=2,armed=True),'v92_event_'+suffix:"test-event",'v92_micro_'+suffix:True})

class TestV92(unittest.TestCase):
    def test_net_rr_floor_not_fake_widening(self):
        p=v.by_name('economic');i=fixture(sl=99.75)
        plan,reason=v.entry_plan(i,100.,p)
        self.assertIsNone(plan);self.assertEqual(reason,'NET_RR')
        plan,reason=v.entry_plan(fixture(),100.,p)
        self.assertEqual(reason,'PASS');self.assertLessEqual(plan['net_risk_usdt'],5.00001);self.assertLessEqual(plan['size']*100,400.)
    def test_no_chase_amd_fresh_structure(self):
        p=v.by_name('balanced');i=fixture()
        self.assertEqual(v.entry_plan(i,102.,p)[1],'NO_CHASE')
        i['amd_phase']='DISTRIBUTION_SHORT'
        self.assertEqual(v.entry_plan(i,100.,p)[1],'AMD_OPPOSED')
        i=fixture();i['mss_long']={'valid':True,'displacement':True,'armed':False,'age':9}
        self.assertEqual(v.entry_plan(i,100.,p)[1],'WAIT_FRESH_MICRO_BOS')
        i=fixture();i['structure_bias']='NEUTRAL'
        self.assertEqual(v.entry_plan(i,100.,v.by_name('strict'))[1],'STRUCTURE_ALIGNMENT')
        i=fixture();i['zone_long']['v92_fresh']=False
        self.assertEqual(v.entry_plan(i,100.,v.by_name('strict'))[1],'ZONE_STALE')
    def test_stop_cost_lock_never_wrong_side(self):
        for side,s in [('LONG',1),('SHORT',-1)]:
            lock=v.runner_lock(100,100-s,side)
            self.assertGreater(s*(lock-100),.1-1e-10)
            e=100*(1+s*.0001);x=lock*(1-s*.0001)
            self.assertGreaterEqual(s*(x-e)-.0006*(e+x),-1e-9)
    def test_early_only_two_distinct_closed15_and_time(self):
        p=v.by_name('balanced_time');row=dict(tss_bias='SHORT',structure_bias='SHORT',v92_m15_ts='1')
        why,st,n=v.early_decision(p,'LONG',100,99,1000,.1,1500,row,99.7,'',0)
        self.assertIsNone(why);self.assertEqual(n,1)
        why,st,n=v.early_decision(p,'LONG',100,99,1000,.1,1800,row,99.7,st,n)
        self.assertIsNone(why);self.assertEqual(n,1)
        why,st,n=v.early_decision(p,'LONG',100,99,1000,.1,2000,dict(row,v92_m15_ts='2'),99.7,st,n)
        self.assertEqual(why,'V92_STRUCTURE_INVALIDATION')
        self.assertEqual(v.early_decision(p,'LONG',100,99,1000,.59,8200,{},100.,None,0)[0],'V92_NO_FOLLOW_THROUGH')
        self.assertIsNone(v.early_decision(p,'LONG',100,99,1000,.60,8200,{},100.,None,0)[0])
    def test_entry_partial_close_and_restart(self):
        with tempfile.TemporaryDirectory() as d,patch.object(v,'active_profile',return_value=v.by_name('balanced')):
            orders=[];path=d+'/state.json'
            cb=lambda kind,payload:orders.append((kind,payload)) or {'paper':True}
            bot=TradingBot('BTC/USDT:USDT',margin_usdt=20,leverage=20,paper=True,state_file=path,execution_callback=cb)
            i=fixture();event=bot.on_bar(i,price=100.)
            self.assertEqual(event['event'],'OPEN');p=bot.position
            self.assertEqual(p.v92_profile,'balanced');self.assertAlmostEqual(p.tp1,101.464);self.assertLessEqual(p.initial_risk_usdt,5.000001)
            event=bot.check_price(p.tp1)
            self.assertEqual(event['reason'],'TP1');self.assertTrue(bot.position.tp1_hit)
            stored=bot.position.sl
            restored=TradingBot('BTC/USDT:USDT',paper=True,state_file=path,execution_callback=cb)
            self.assertTrue(restored.position.tp1_hit);self.assertEqual(restored.position.sl,stored)
            self.assertEqual(restored.position.v92_profile,'balanced')
            closed=restored.check_price(restored.position.tp2)
            self.assertEqual(closed['reason'],'TP2')
            self.assertEqual(len(orders),3);self.assertGreater(restored.symbol_pause_until,time.time()+1700)
            self.assertIsNone(restored.on_bar(i,price=100.))
    def test_selected_profile_both_sides_and_aegis_shadow(self):
        profile=v.active_profile()
        self.assertEqual(profile.name,'strict_wider_reward')
        for side,sl in [('LONG',98.8),('SHORT',101.2)]:
            with tempfile.TemporaryDirectory() as d:
                bot=TradingBot('SOL/USDT',paper=True,state_file=d+'/state.json')
                event=bot.on_bar(fixture(side,sl),price=100.)
                self.assertEqual(event['event'],'OPEN')
                p=bot.position;sg=1 if side=='LONG' else -1
                self.assertAlmostEqual(p.tp1,100+sg*1.2*1.35)
                self.assertAlmostEqual(p.tp2,100+sg*1.2*2.10)
                self.assertIsNone(bot.aegis_exit(100.))
                self.assertIsNotNone(bot.position)
    def test_legacy_open_position_keeps_original_tp_sl(self):
        with tempfile.TemporaryDirectory() as d:
            path=d+'/state.json';bot=TradingBot('SOL/USDT',paper=True,state_file=path)
            bot.position=Position('LONG',100,99,99,101.68,101.22,101.68,1,1,'legacy','old',time.time()-100)
            bot.save_state()
            newer=TradingBot('SOL/USDT',paper=True,state_file=path)
            self.assertEqual(newer.position.v92_profile,'');self.assertEqual(newer.position.tp2,101.68);self.assertEqual(newer.position.sl,99)
            self.assertIsNone(newer.on_bar(dict(schema='adaptive-smc-mtf-v2',close=100,tss_bias='SHORT',structure_bias='SHORT',v92_m15_ts='new'),price=100))
if __name__=='__main__':unittest.main()
