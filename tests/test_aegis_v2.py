import unittest,tempfile,time
from datetime import datetime,timezone
from unittest.mock import patch
from trading import aegis
from trading.adaptive_hybrid_sk import HybridSKBot
from trading.adaptive_trading_bot import Position
from test_aegis import rows,NOW
from test_adaptive_hybrid_sk import candidate
class TestShield(unittest.TestCase):
    def test_directional_and_hard(self):
        q=aegis.Shock(score=70,direction="LONG",fresh=True)
        self.assertFalse(aegis.directional_shield(q,[],"LONG",NOW).blocked)
        self.assertEqual(aegis.directional_shield(q,[],"SHORT",NOW).reason,"OPPOSING_SHOCK")
        self.assertFalse(aegis.directional_shield(q,[],None,NOW).blocked)
        q=aegis.Shock(score=80,direction="LONG",fresh=True)
        self.assertTrue(aegis.directional_shield(q,[],"LONG",NOW).blocked)
        self.assertTrue(aegis.directional_shield(q,[],"SHORT",NOW).blocked)
        self.assertEqual(aegis.directional_shield(aegis.Shock(),[],"LONG",NOW).reason,"DATA_NOT_FRESH")
    def test_critical_cooldown_exact_boundaries_and_restart(self):
        seq=rows([100,100.2,96.8,97,30]);end=NOW
        self.assertTrue(aegis.inspect_m5(seq,end).critical)
        for offset in (0,300,600,900):
            if offset:seq.append([(end+offset-300)*1000,97,97.2,96.8,97,10])
            until=aegis.shock_cooldown(seq,end+offset)
            if offset<900:
                self.assertEqual(until,end+900)
                self.assertTrue(aegis.directional_shield(aegis.Shock(fresh=True),[],"LONG",end+offset,until).blocked)
            else:
                self.assertEqual(until,0)
                self.assertFalse(aegis.directional_shield(aegis.Shock(fresh=True),[],"LONG",end+offset,until).blocked)
    def test_news_and_calendar(self):
        news=[aegis.Event("CPI",NOW,"ALL","NEWS")]
        self.assertFalse(aegis.directional_shield(aegis.Shock(score=39,fresh=True),news,"LONG",NOW).blocked)
        self.assertEqual(aegis.directional_shield(aegis.Shock(score=40,fresh=True),news,"LONG",NOW).reason,"NEWS_PLUS_SHOCK")
        cal=[aegis.Event("FOMC",NOW)]
        self.assertEqual(aegis.directional_shield(aegis.Shock(fresh=True),cal,"LONG",NOW).reason,"CALENDAR")
    def test_bls_fallback_and_coverage(self):
        now=datetime(2026,12,25,tzinfo=timezone.utc).timestamp()
        text='<table><tr><th>Reference Month</th><th>Release Date</th><th>Release Time</th></tr><tr><td>December 2026</td><td>Jan. 13, 2027</td><td>08:30 AM</td></tr></table>'
        def fake(url):
            if url.endswith(".ics"):raise OSError("403")
            return text
        events,src=aegis.load_bls_calendar(aegis.CALENDAR_URL,now,fake)
        self.assertEqual(src,"HTML FALLBACK");self.assertEqual(len(events),3);self.assertTrue(aegis.calendar_has_coverage(events,now))
        self.assertEqual(datetime.fromtimestamp(events[0].at,timezone.utc).hour,13)
        self.assertEqual(len(aegis.verified_bls_snapshot_v2()),36)
    def test_scoped_sources(self):
        now=datetime(2027,1,1,15,35,tzinfo=timezone.utc).timestamp()
        def rss(t):return f'<rss><channel><item><title>{t}</title><pubDate>Fri, 01 Jan 2027 15:30:00 GMT</pubDate></item></channel></rss>'
        self.assertEqual(aegis.parse_scoped_news(rss("Crude oil inventory update"),now,"EIA")[0].scope,"OIL")
        self.assertEqual(aegis.parse_scoped_news(rss("SEC approves Bitcoin exchange rule"),now,"SEC")[0].scope,"CRYPTO")
        self.assertEqual(aegis.parse_scoped_news(rss("SEC announces staff promotion"),now,"SEC"),[])
    def test_full_close_whipsaw_and_symbol_scope(self):
        with tempfile.TemporaryDirectory() as d,patch("trading.adaptive_hybrid_sk.time.time",return_value=NOW):
            s="SOL/USDT:USDT";b=HybridSKBot(s,state_file=d+"/sol.json")
            other=HybridSKBot("XAU/USDT:USDT",state_file=d+"/xau.json")
            e=b.sk_bar(candidate(s,NOW),100,NOW,True,1000,1000,0,5,20)
            self.assertEqual(e["event"],"OPEN")
            p=b.position;self.assertIsNone(b.aegis_exit(99))
            self.assertEqual(b.check_price(p.tp1)["event"],"PARTIAL")
            self.assertEqual(b.symbol_pause_until,0)
            self.assertEqual(b.check_price(p.tp2)["event"],"CLOSE")
            self.assertEqual(b.symbol_pause_until,NOW+1800)
            restored=HybridSKBot(s,state_file=d+"/sol.json")
            self.assertEqual(restored.symbol_pause_until,NOW+1800)
            self.assertEqual(other.symbol_pause_until,0)
            self.assertIsNone(restored.sk_bar(candidate(s,NOW+300),100,NOW+300,True,1000,1000,0,5,20))
            # Old SMC positions still close, and get minimum post-close cooldown.
            other.position=Position("LONG",100,99,99,102,101,102,1,1,"legacy","old",NOW-3600)
            self.assertIsNone(other.aegis_exit(99.5))
            self.assertEqual(other.check_price(99)["event"],"CLOSE")
            self.assertGreaterEqual(other.symbol_pause_until,NOW+1800)
if __name__=="__main__":unittest.main()
