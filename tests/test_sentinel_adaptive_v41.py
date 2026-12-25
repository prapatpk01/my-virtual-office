import unittest
from dataclasses import replace
from trading.strategies.sentinel_adaptive_v41 import DEFAULT,MODULES,context,entry_features,decide,risk_plan,HOUR,FOUR
from trading.strategies.sentinel_quant_strategy import Bar,TF
from scripts.sentinel_v4_backtest import simulate,STEP,SYMS
import datetime

def fixture(state='trend'):
    x=Bar(100*TF,100,101,99.8,100.9,300)
    f=dict(reason='OK',entry_bar=x,entry_atr=.4,atr=1.,atr4=2.,slope=.40,h4_close=110.,ema4=105.,
           structure=1,er=.4,compression=.6,triggers={'long':dict(micro=True,momentum=True,follow=True),'short':dict(micro=True,momentum=True,follow=True)},
           trend={'long':dict(side='long',impulse=3.,fib=.5,ob=False,mean=True,tl=False,stop=99.,level=102.,objective=107.,key=1)},breakout={},reversal={})
    if state=='breakout':f.update(breakout={'long':dict(side='long',level=100.,stop=99.,rv=1.8,compression=.2,objective=107.,key=2)})
    if state=='range':f.update(slope=.05,h4_close=105.,structure=0,reversal={'short':dict(side='short',level=101.,stop=102.5,objective=95.,key=3)})
    return f

class SwingTests(unittest.TestCase):
    def test_one_module_by_regime(self):
        for state,module in zip(('trend','breakout','range'),MODULES):
            d,p=decide(fixture(state));self.assertEqual(d['active_module'],module)
            self.assertIsNotNone(p,(d,p));self.assertEqual(p['module'],module)
            self.assertEqual(sum(v!='INACTIVE' for v in d['modules'].values()),1)
            self.assertGreaterEqual(p['net_rr'],1.15);self.assertGreaterEqual(p['target_r'],2.)
    def test_m15_watch_and_conflict(self):
        f=fixture();f['triggers']['long']=dict(micro=False,momentum=False,follow=False)
        d,p=decide(f);self.assertIsNone(p);self.assertEqual(d['reason'],'WATCH_15M_CONFIRM')
        f=fixture('range');f['breakout']={s:dict(side=s,level=100.,stop=99.,rv=2.,compression=.1,objective=110.,key=i) for i,s in enumerate(('long','short'))}
        d,p=decide(f);self.assertIsNone(p);self.assertEqual(d['reason'],'CONFLICT_VETO')
    def test_room_and_direction_block(self):
        f=fixture();f['trend']['long']['objective']=101
        d,p=decide(f);self.assertIsNone(p);self.assertEqual(d['reason'],'TARGET_ROOM')
        f=fixture();f['breakout']={'short':dict(side='short',level=102,stop=103,rv=2,compression=.1,objective=95,key=4)}
        d,p=decide(f);self.assertEqual(p['side'],'long')
    def test_router_disabled_no_fallback(self):
        d,p=decide(fixture('range'),replace(DEFAULT,modules=(MODULES[0],)))
        self.assertEqual(d['reason'],'MODULE_DISABLED');self.assertIsNone(p)
    def test_stale_h4_m15(self):
        h=[Bar(i*HOUR,100,101,99,100,100) for i in range(220)]
        f=[Bar(i*FOUR,100,101,99,100,100) for i in range(52)]
        self.assertEqual(context(h,f)['reason'],'STALE_4H')
        m=[Bar(i*TF,100,101,99,100,100) for i in range(40)]
        self.assertEqual(entry_features(m,dict(reason='OK',hour_open=0))['reason'],'STALE_1H')
        self.assertIsNone(decide(dict(reason='VOLATILITY_SHOCK'))[1])
    def test_context_prefix_no_future_change(self):
        h=[Bar(i*HOUR,100+i*.02,101+i*.02,99+i*.02,100.3+i*.02,100) for i in range(244)]
        four=[Bar(i*FOUR,100+i*.08,101+i*.08,99+i*.08,100.3+i*.08,400) for i in range(61)]
        a=context(h[:240],four[:60]);self.assertEqual(a['reason'],'OK')
        h[240].close*=3;four[60].high*=3
        self.assertEqual(a,context(h[:240],four[:60]))
    def test_crypto_weekend_and_funding(self):
        t=int(datetime.datetime(2026,12,19,tzinfo=datetime.timezone.utc).timestamp()*1000) # Saturday
        data={};pre={}
        plan=dict(side='long',entry=100,sl=90,tp1=115,tp=120,stop=90,ts=t-TF,module='TEST',setup_key=('TEST','long',1))
        for sym in SYMS:
            bars=[Bar(t,101,102,99,101,1),Bar(t+STEP,101,102,99,101,1)]
            data[sym]=(bars,[],[]);pre[sym]=({}, {t:({'reason':'SETUP','regime':'long'},plan if sym in ('BTCUSDT','XAUUSDT') else None)}, {})
        result=simulate(data,pre,t,t+2*STEP,market_sessions=True,funding={'BTCUSDT':{t+STEP:.001}},swing=True)
        self.assertEqual(result['fills'],1);self.assertEqual(result['counts']['session_block'],1)
        self.assertEqual(result['counts']['funding_events'],1);self.assertLess(result['funding_net'],0)
    def test_expired_plan_is_not_rearmed(self):
        t=int(datetime.datetime(2026,12,21,tzinfo=datetime.timezone.utc).timestamp()*1000)
        data={};pre={}
        for sym in SYMS:
            bars=[Bar(t+i*STEP,105,106,104 if i<12 else 99,105,1) for i in range(15)]
            data[sym]=(bars,[],[])
            fd={t+i*TF:dict(ts=t+i*TF-TF) for i in range(5)}
            pre[sym]=(fd,{}, {})
        def decision(f,profile):
            if 'ts' not in f:return dict(reason='WAIT_DATA',regime='WARMUP'),None
            plan=dict(side='long',entry=100,sl=90,tp1=115,tp=120,stop=90,ts=f['ts'],module='TEST',setup_key=('TEST','long',1))
            return dict(reason='LIMIT_ARMED',regime='LONG',active_module='TEST'),plan
        result=simulate(data,pre,t,t+15*STEP,DEFAULT,decision_fn=decision,market_sessions=True,swing=True)
        self.assertEqual(result['fills'],0)
        self.assertGreater(result['counts']['duplicate_setup_block'],0)
if __name__=='__main__':unittest.main()
