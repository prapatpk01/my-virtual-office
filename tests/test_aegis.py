import sys
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"app"))
from trading import aegis
from trading.adaptive_trading_bot import TradingBot, Position

NOW = 1800000300
START = NOW-300

def rows(candidate):
    return [[(START-(24-i)*300)*1000,100,100.5,99.5,100,10] for i in range(24)] + [[START*1000,*candidate]]

def position(direction="LONG", **kwargs):
    data=dict(direction=direction,opened_at=START-300,entry=100,initial_sl=95 if direction=="LONG" else 105,sl=95 if direction=="LONG" else 105,tp1=106 if direction=="LONG" else 94,tp2=108 if direction=="LONG" else 92,tp1_hit=False)
    data.update(kwargs)
    return SimpleNamespace(**data)

class TestAegis(unittest.TestCase):
    def bearish(self):
        return aegis.inspect_m5(rows([100,100.2,96.8,97,30]),NOW)
    def test_bearish_shock(self):
        shock=self.bearish()
        self.assertEqual(shock.score,100)
        self.assertTrue(shock.critical)
        self.assertTrue(aegis.should_exit(shock,position(),97))
        self.assertFalse(aegis.should_exit(shock,position("SHORT"),97))
    def test_bullish_shock(self):
        shock=aegis.inspect_m5(rows([100,103.2,99.8,103,30]),NOW)
        self.assertTrue(shock.critical)
        self.assertTrue(aegis.should_exit(shock,position("SHORT"),103))
        self.assertFalse(aegis.should_exit(shock,position(),103))
    def test_wick_not_reversal(self):
        shock=aegis.inspect_m5(rows([100,100.1,95,99.9,30]),NOW)
        self.assertFalse(shock.critical)
    def test_normal_pullback(self):
        shock=aegis.inspect_m5(rows([100,100.2,99.1,99.3,11]),NOW)
        self.assertFalse(shock.block)
        self.assertFalse(shock.critical)
    def test_unclosed_stale_gap_and_invalid(self):
        data=rows([100,100.2,96.8,97,30])
        for now in (NOW-1,NOW+300):
            self.assertFalse(aegis.inspect_m5(data,now).fresh)
        data[-3][0]-=300000
        self.assertEqual(aegis.inspect_m5(data,NOW).reason,"BAR_GAP")
        self.assertFalse(aegis.inspect_m5(rows([100,99,96.8,97,30]),NOW).fresh)
    def test_no_exit_on_recovery_stop_touched_or_pre_entry(self):
        shock=self.bearish()
        self.assertFalse(aegis.should_exit(shock,position(),99.5))
        self.assertFalse(aegis.should_exit(shock,position(sl=97),97.2))
        self.assertFalse(aegis.should_exit(shock,position(),94))
        self.assertFalse(aegis.should_exit(shock,position(opened_at=START+10),97))
    def test_runner(self):
        self.assertTrue(aegis.should_exit(self.bearish(),position(entry=94,initial_sl=90,sl=94.4,tp1=98.9,tp2=100.7,tp1_hit=True),97))
    def test_calendar_window_scope_timezone(self):
        events=aegis.parse_events('[{"title":"EIA","at":"2027-01-01T15:30:00Z","scope":"OIL"}]')
        at=events[0].at
        self.assertFalse(aegis.active_events(events,"BTC/USDT",at))
        self.assertTrue(aegis.active_events(events,"CL/USDT",at-600))
        self.assertFalse(aegis.active_events(events,"CL/USDT",at-601))
        self.assertFalse(aegis.active_events(events,"CL/USDT",at+1801))
        with self.assertRaises(ValueError):
            aegis.parse_events('[{"title":"X","at":"2027-01-01T15:30:00"}]')
    def test_bls_ics(self):
        data="BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nSUMMARY:Consumer Price Index\r\nDTSTART;TZID=America/New_York:20270113T083000\r\nEND:VEVENT\r\nEND:VCALENDAR"
        event=aegis.parse_bls_ics(data)[0]
        self.assertEqual(datetime.fromtimestamp(event.at,timezone.utc).hour,13)
    def test_news_requires_market_confirmation(self):
        news=aegis.parse_news('<rss><channel><item><title>FOMC monetary policy</title><pubDate>Fri, 01 Jan 2027 15:30:00 GMT</pubDate></item></channel></rss>',datetime(2027,1,1,15,35,tzinfo=timezone.utc).timestamp())
        self.assertEqual(len(news),1)
        self.assertFalse(aegis.entry_block(aegis.Shock(fresh=True),news))
        self.assertTrue(aegis.entry_block(aegis.Shock(score=45,fresh=True),news))
    def test_official_snapshot_and_eia_holiday(self):
        bls,macro=aegis.official_snapshot()
        self.assertEqual(len(bls),9)
        oil=[e for e in macro if e.scope=="OIL"]
        self.assertTrue(any(datetime.fromtimestamp(e.at,timezone.utc).isoformat()=="2027-01-21T17:00:00+00:00" for e in oil))
        self.assertFalse(any(datetime.fromtimestamp(e.at,timezone.utc).day==20 and datetime.fromtimestamp(e.at,timezone.utc).month==1 for e in oil))
        self.assertTrue(any("FOMC" in e.title for e in macro))
        self.assertTrue(any("PCE" in e.title for e in macro))
    def test_mode_live_lock(self):
        self.assertEqual(aegis.effective_mode("paper_active",False),"shadow")
        self.assertEqual(aegis.effective_mode("paper_active",True),"paper_active")
        self.assertEqual(aegis.effective_mode("bad",True),"shadow")
        self.assertEqual(aegis.effective_mode("off",False),"off")
    def test_paper_close_accounting_and_live_guard(self):
        p=Position("LONG",100,95,95,108,106,108,1,1,"SMC","test",time.time()-600,accounting_version="paper_v9",paper_fee_rate=.001,paper_slippage=.001,entry_fee_usdt=.1,entry_fee_remaining_usdt=.1,fee_data_complete=True)
        orders=[]
        bot=TradingBot("BTC/USDT",paper=True,execution_callback=lambda kind,payload: orders.append(kind) or {"paper":True})
        bot.position=p
        event=bot.aegis_exit(97)
        self.assertEqual(event["reason"],"AEGIS_M5_SHOCK")
        self.assertEqual(orders,["CLOSE_LONG"])
        self.assertFalse(bot.position_open)
        self.assertLess(event["pnl"],-3)
        self.assertGreater(bot.symbol_pause_until,time.time()+890)
        self.assertIsNone(bot.aegis_exit(97))
        live=TradingBot("BTC/USDT",paper=False,execution_callback=lambda *args:self.fail("LIVE execution forbidden"))
        live.position=p
        self.assertIsNone(live.aegis_exit(97))
        self.assertTrue(live.position_open)

if __name__=="__main__":
    unittest.main()
