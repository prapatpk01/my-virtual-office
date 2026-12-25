import unittest
from dataclasses import replace
from trading.strategies.sentinel_quant_strategy import Bar,TF
from trading.strategies import sentinel_momentum_runner_v5 as v
from scripts.sentinel_v5_backtest import simulate,STEP,SYMS,utc,portfolio_blocked

class MomentumTests(unittest.TestCase):
    def candidate(self,side='long'):
        s=1 if side=='long' else -1
        return dict(module=v.MODULE,side=side,sign=s,signal_close=100.,level=99.8 if s==1 else 100.2,atr=.8,structural_stop=100-s*1.0,ts=0)
    def position(self,side='long',trimmed=False):
        p,reason=v.entry_at_open(self.candidate(side),100.)
        self.assertEqual(reason,'PASS')
        return dict(p,stop=(100+p['sign']*v.LOCK_R*p['risk']) if trimmed else p['sl'],trimmed=trimmed)
    def test_cost_and_open_gap(self):
        p,r=v.entry_at_open(self.candidate(),100.1);self.assertTrue(p);self.assertGreaterEqual(p['net_rr_reference'],1.15)
        p,r=v.entry_at_open(self.candidate(),101.);self.assertIsNone(p);self.assertEqual(r,'ENTRY_GAP')
        c=self.candidate();c['structural_stop']=96
        self.assertEqual(v.entry_at_open(c,100.)[1],'SL_DISTANCE')
    def test_channel_excludes_current_bar_and_light_context(self):
        h=[Bar(i*v.HOUR,100,100.7,99.4,100,500) for i in range(132)]
        h[-1]=Bar(131*v.HOUR,100,101.4,99.9,101.0,600)
        f=[Bar(i*v.FOUR,100,101,99,100,2000) for i in range(33)]
        d,p=v.evaluate(h,f);self.assertIsNotNone(p,d);self.assertEqual(p['side'],'long')
        self.assertEqual(d['channel_high'],100.7)
        self.assertTrue(d['reason']=='CANDIDATE')
        # Removing high of future bar cannot alter output.
        h2=h+[Bar(132*v.HOUR,101,150,90,120,500)]
        self.assertEqual(v.evaluate(h2[:-1],f),(d,p))
    def test_strong_opposite_context(self):
        h=[Bar(i*v.HOUR,100,100.7,99.4,100,500) for i in range(132)]
        h[-1]=Bar(131*v.HOUR,100,101.4,99.9,101.0,600)
        f=[Bar(i*v.FOUR,120-i*.6,121-i*.6,119-i*.6,120-i*.6,2000) for i in range(33)]
        d,p=v.evaluate(h,f);self.assertIsNone(p);self.assertEqual(d['reason'],'OPPOSITE_4H')
    def test_tp1_and_stop_first(self):
        p=self.position();b=Bar(0,100,105,98,103,1)
        self.assertEqual(v.exit_events(p,b,v.PROFILES[0],0),[('SL',p['sl'],1.)])
        b=Bar(0,100,103,99.9,102,1)
        e=v.exit_events(p,b,v.PROFILES[0],0)
        self.assertEqual(e[0][0],'TP1');self.assertEqual(e[1],('LOCK',100+v.LOCK_R*p['risk'],1.))
    def test_fixed_vs_runner_after_tp1(self):
        p=self.position(trimmed=True);b=Bar(0,101,105,100.8,103,1)
        self.assertEqual(v.exit_events(p,b,v.PROFILES[0],0),[('TP2',p['tp2'],1.)])
        for q in v.PROFILES[1:]:self.assertEqual(v.exit_events(p,b,q,0),[])
    def test_ratchets_only_after_trim_and_never_loosen(self):
        levels={'chandelier':{'long':102.,'short':98.},'donchian':{'long':101.,'short':99.}}
        p=self.position()
        self.assertEqual(v.ratchet(p,levels,v.PROFILES[1]),p['stop'])
        p=self.position(trimmed=True);self.assertEqual(v.ratchet(p,levels,v.PROFILES[1]),102.)
        p['stop']=103;self.assertEqual(v.ratchet(p,levels,v.PROFILES[1]),103.)
        p=self.position('short',True);self.assertEqual(v.ratchet(p,levels,v.PROFILES[2]),99.)
    def test_short_mirrored_lock_and_gap(self):
        p=self.position('short')
        b=Bar(0,100,100.1,96,97,1);e=v.exit_events(p,b,v.PROFILES[1],0)
        self.assertEqual(e[1],('LOCK',100-v.LOCK_R*p['risk'],1.))
        p=self.position('short',True);b=Bar(STEP,100.2,100.3,97,98,1)
        self.assertEqual(v.exit_events(p,b,v.PROFILES[1],STEP),[('GAP_SL',100.2,1.)])
    def test_portfolio_funding_and_same_bar_slot(self):
        t=utc('2026-10-12');data={};pre={}
        for sym in SYMS:
            data[sym]=[Bar(t,100,100.2,99.5,100,1),Bar(t+STEP,100,101,99.5,100.8,1),Bar(t+2*STEP,100.8,104,100.7,103,1)]
            c=self.candidate();c['ts']=t
            pre[sym]={t:({'reason':'CANDIDATE'},c,None)}
        f={s:{t+STEP:.001} for s in SYMS};m={s:{'first':t,'cadence':8*v.HOUR} for s in SYMS}
        r=simulate(data,pre,f,m,t,t+3*STEP,v.PROFILES[0])
        self.assertEqual(r['fills'],2);self.assertLess(r['funding_actual_net'],0);self.assertEqual(r['counts']['funding_actual'],2)
        self.assertTrue(portfolio_blocked('SOLUSDT','long',{'BTCUSDT':'long'}))
        self.assertFalse(portfolio_blocked('SOLUSDT','short',{'BTCUSDT':'long'}))
if __name__=='__main__':unittest.main()
