import unittest
from scripts.sentinel_v4_backtest import position_bar_events,portfolio_slot_blocked,simulate,Bar,SYMS,STEP
import datetime
class ReplayOrdering(unittest.TestCase):
    def trade(self,side='long',trim=0,stop=None):
        sg=1 if side=='long' else -1
        p=dict(side=side,entry=100,sl=100-10*sg,tp1=100+15*sg,tp=100+20*sg)
        return dict(p=p,ts=0,trim=trim,stop=p['sl'] if stop is None else stop)
    def test_tp1_no_retroactive_gap(self):
        self.assertEqual(position_bar_events(self.trade(),Bar(0,100,116,99,112,1),0),[('TP1',115),('TP1_THEN_LOCK',101.5)])
    def test_tp1_only(self):
        self.assertEqual(position_bar_events(self.trade(),Bar(0,105,116,102,112,1),0),[('TP1',115)])
    def test_prior_stop_gap(self):
        self.assertEqual(position_bar_events(self.trade(trim=.5,stop=101.5),Bar(0,100,116,99,112,1),0),[('GAP_SL',100)])
    def test_short_mirror(self):
        self.assertEqual(position_bar_events(self.trade('short'),Bar(0,100,101,84,88,1),0),[('TP1',85),('TP1_THEN_LOCK',98.5)])
    def test_stop_first(self):
        self.assertEqual(position_bar_events(self.trade(),Bar(0,100,121,89,112,1),0),[('SL',90)])
    def test_reserve_capacity_until_next_bar(self):
        reserved={'BTCUSDT':'long','XAUUSDT':'short'}
        self.assertTrue(portfolio_slot_blocked('CLUSDT','long',reserved))
        self.assertTrue(portfolio_slot_blocked('SOLUSDT','long',{'BTCUSDT':'long'}))
        self.assertFalse(portfolio_slot_blocked('SOLUSDT','short',{'BTCUSDT':'long'}))
    def test_simultaneous_exit_does_not_release_slot_before_next_bar(self):
        t=int(datetime.datetime(2026,12,21,tzinfo=datetime.timezone.utc).timestamp()*1000)
        data={};pre={}
        for sym in SYMS:
            candles=[Bar(t,101,102,99,101,1),Bar(t+STEP,101,102,89 if sym=='BTCUSDT' else 99,101,1),Bar(t+2*STEP,101,102,99,101,1)]
            data[sym]=(candles,[],[])
            p=dict(self.trade()['p'],ts=t-3*STEP,module='TEST')
            pre[sym]=({}, {t:({'reason':'SETUP','regime':'long'},p if sym!='SOLUSDT' else None)}, {})
        two=simulate(data,pre,t,t+2*STEP)
        self.assertEqual(two['fills'],2)
        self.assertEqual(two['counts']['portfolio_block'],2)
        three=simulate(data,pre,t,t+3*STEP)
        self.assertEqual(three['fills'],3)
if __name__=='__main__':unittest.main()
