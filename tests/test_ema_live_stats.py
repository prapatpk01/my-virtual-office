"""Offline reporting tests; no order API."""
import sys,time,unittest,tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock,patch
from decimal import Decimal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from live_stats import LiveStats,render,metrics,identity,normalized,KEY
from bitget_live import Ledger

def trade(key='o1',market='BTCUSDT',side='long',net='1.7'):
    return dict(entry_order=key,market=market,side=side,initial_qty='0.01',entry='100',risk='5',
                opened_at=int(time.time())-120,closed_at=int(time.time())-10,reason='TP2',
                trimmed=True,engine='EMA_V31B',strategy_version='DUAL_FIRST_VALID_LIVE')
def history(t,ident='p1'):
    return dict(positionId=ident,marginCoin='USDT',symbol=t['market'],holdSide=t['side'],openTotalPos='0.01',
                closeTotalPos='0.01',openAvgPrice='100',closeAvgPrice='105',pnl='2',netProfit='1.7',
                openFee='-.1',closeFee='-.1',totalFunding='-.1',ctime=t['opened_at']*1000,utime=t['closed_at']*1000)
def snap():
    return dict(balance={'equity':'123.50','unrealized':'0','cross_available':'123.50','margin_used':'0'},positions=[],orders=[])

class StatsTests(unittest.IsolatedAsyncioTestCase):
    async def test_baseline_survives_restart_and_no_fake_paper(self):
        with tempfile.TemporaryDirectory() as d:
            l=Ledger(d);s=LiveStats(l);s.update(snap());first=s.report.copy();l.close()
            l=Ledger(d);s2=LiveStats(l);s2.update(dict(snap(),balance={'equity':'120','unrealized':'0'}))
            self.assertEqual(first,s2.report);self.assertEqual(s2.report['starting_wallet'],'123.50');l.close()
    def test_unknown_closed_net_and_groups(self):
        t=trade();st={'closed':[t],'positions':{}}
        r=render(snap(),st,{'since':t['opened_at'],'matches':{}},'LIVE PILOT ARMED',3)
        self.assertIn('Trades: 1 (0W / 0L / 0BE / 1 pending)',r)
        self.assertIn('Net: N/A',r);self.assertIn('BY ENGINE',r)
    def test_zero_empty_and_stale(self):
        r=render(snap(),{'closed':[]},{'since':time.time(),'starting_wallet':'123.50','matches':{}},'LIVE PILOT ARMED',200)
        for s in ('Starting Balance: $123.50','Trades: 0 (0W / 0L / 0BE)','Net: $+0.00','Details: /statsdetail','STALE'):self.assertIn(s,r)
    def test_exchange_math(self):
        t=trade();h=history(t);self.assertTrue(identity(t,h))
        m=normalized(h);self.assertEqual(m['net'],'1.7')
        k=metrics([t],{'o1':m});self.assertEqual(k['fees'],Decimal('.2'));self.assertEqual(k['funding'],Decimal('.1'));self.assertEqual(k['wr'],'100.0%')
        self.assertIsNone(normalized(dict(h,netProfit='9')))
        for changes in ({'symbol':'SOLUSDT'},{'holdSide':'short'},{'openTotalPos':'0.02'},{'ctime':1},{'openAvgPrice':'101'}):self.assertFalse(identity(t,dict(h,**changes)))
    async def test_entry_history_reconciliation_and_report(self):
        t=trade();t['entry_fill_metadata']={'entry_source':'ORDER_DETAIL_PENDING_HISTORY','order_detail_avg':'100'}
        state={'closed':[],'positions':{'BTC/USDT:USDT':t}}
        l=SimpleNamespace(data=state,save=lambda:None);s=LiveStats(l,object())
        sample=dict(snap(),positions=[dict(symbol='BTCUSDT',holdSide='long',openPriceAvg='100',total='.01',markPrice='101')])
        self.assertIn('fill history pending',render(sample,state,{},'LIVE',1))
        with patch('live_stats.try_entry_fills',new=AsyncMock(return_value=({'entry_source':'BITGET_FILL_HISTORY','fill_vwap':'100.8','fill_qty':'.01','fill_count':2},None))):
            await s.refresh_entry_fills()
        result=render(sample,state,{},'LIVE',1)
        self.assertIn('Entry: 100.8',result)
        self.assertIn('Entry source: Bitget Fill History',result)
        self.assertEqual(t['entry'],'100');self.assertEqual(t['risk'],'5')
        t['entry']='100.8';self.assertTrue(identity(t,history(t)))
    async def test_history_unique_persist_and_duplicate_safe(self):
        t=trade();l=SimpleNamespace(data={'closed':[t]},save=lambda:None);s=LiveStats(l,object());s.report={'since':t['opened_at'],'matches':{}}
        h=history(t)
        for rows,status in (([h,dict(h,positionId='p2')],'ok'),([h],'incomplete')):
            with patch('live_stats._section',new=AsyncMock(return_value={'status':status,'rows':rows})):await s.refresh()
            self.assertEqual(s.report['matches'],{})
        with patch('live_stats._section',new=AsyncMock(return_value={'status':'ok','rows':[h]})):await s.refresh()
        self.assertEqual(l.data[KEY]['matches']['o1']['net'],'1.7')
        r=render(snap(),l.data,s.report,'LIVE',2,True)
        self.assertIn('LAST 20 CLOSES',r);self.assertIn('Net $+1.70',r)

if __name__=='__main__':unittest.main()
