import asyncio, unittest, threading
from types import SimpleNamespace
from urllib.error import HTTPError
from datetime import datetime,timezone
from trading import aegis as a,aegis_v21 as v
NOW=1800000300
SYMBOL="BTC/USDT"
def bars(candidate,day_range=1.0,short=.2,n=290):
    b=[]
    for i in range(n-1):
        span=short if i>=n-25 else day_range
        b.append((NOW-(n-i)*300,100,100+span/2,100-span/2,100,10))
    return b+[(NOW-300,*candidate)]
class ShockTests(unittest.TestCase):
    def test_floor_causal_and_reduces_noise(self):
        x=bars([100,100.6,99.99,100.5,30],day_range=2,short=.2)
        old=a.inspect_m5(x,NOW);new=v.inspect_adaptive(x,NOW)
        self.assertTrue(new.available);self.assertGreaterEqual(old.score,80);self.assertLess(new.shock.score,80)
        self.assertAlmostEqual(new.floor_tr,1.0)
        self.assertEqual(a.inspect_m5(x,NOW),old) # V2 unchanged
    def test_wick_watch_no_exit_or_default_veto(self):
        x=bars([100,105,95,100,200])
        self.assertEqual(a.inspect_m5(x,NOW).score,0)
        new=v.inspect_adaptive(x,NOW)
        self.assertTrue(new.available);self.assertTrue(new.wick_watch)
        self.assertFalse(v.adaptive_shield(new,[],"LONG",NOW,0).blocked)
        self.assertTrue(v.adaptive_shield(new,[],"LONG",NOW,0,wick_block=True).blocked)
        self.assertFalse(new.shock.critical)
    def test_warmup_gap_and_staleness(self):
        x=bars([100,101,99.9,100.8,20])
        self.assertEqual(v.inspect_adaptive(x[-179:],NOW).reason,"WARMUP_24H")
        x[10]=(x[10][0]+60,*x[10][1:])
        self.assertEqual(v.inspect_adaptive(x,NOW).reason,"GAP_24H")
        self.assertEqual(v.inspect_adaptive(x,NOW+300).reason,"STALE_OR_UNCLOSED")
    def test_floor_cooldown_critical_from_prior_close(self):
        x=bars([100,100.1,95,95.2,30],short=1)
        self.assertTrue(v.inspect_adaptive(x,NOW).shock.critical)
        self.assertEqual(v.adaptive_cooldown(x,NOW),NOW+900)
        for k in (1,2,3):
            x.append((NOW+(k-1)*300,95.2,95.4,95,95.2,10))
            self.assertEqual(v.adaptive_cooldown(x,NOW+k*300),NOW+900 if k<3 else 0)
    def test_confirmed_adverse_still_requires_later_review_votes(self):
        x=bars([100,100.1,95,95.2,30],short=1)
        new=v.inspect_adaptive(x,NOW)
        p=SimpleNamespace(direction="LONG",entry=100,initial_sl=94,sl=94,opened_at=NOW-600)
        self.assertTrue(v.confirmed_adverse(new,p,95.2))
        self.assertFalse(v.confirmed_adverse(new,p,99))
        p.sl=95.1
        self.assertFalse(v.confirmed_adverse(new,p,95.2))
        p.sl=94;p.opened_at=NOW-10
        self.assertFalse(v.confirmed_adverse(new,p,95.2))
class Feeds(unittest.TestCase):
    def test_atom_rdf_rss_and_scope(self):
        now=datetime(2027,1,1,15,35,tzinfo=timezone.utc).timestamp()
        atom='<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>SEC approves Bitcoin rule</title><published>2027-01-01T15:30:00Z</published></entry></feed>'
        out=a.parse_scoped_news(atom,now,"SEC")
        self.assertEqual(len(out),1);self.assertEqual(out[0].scope,"CRYPTO")
        self.assertEqual(a.parse_scoped_news(atom,now+1800,"SEC"),[])
        rdf='<rdf:RDF xmlns:rdf="urn:rdf" xmlns:dc="urn:dc"><item><title>Crude oil supply</title><dc:date>2027-01-01T15:30:00Z</dc:date></item></rdf:RDF>'
        self.assertEqual(a.parse_scoped_news(rdf,now,"EIA")[0].scope,"OIL")
        self.assertFalse(a.active_events(out,"XAU/USDT",now))
    def test_empty_vs_invalid(self):
        self.assertEqual(a.parse_news("<rss><channel/></rss>",NOW),[])
        for raw in ("<rss/>","<html/>","<feed><entry><title>FOMC</title></entry></feed>"):
            with self.assertRaises(ValueError):a.parse_news(raw,NOW)
    def test_cache_and_retry_status(self):
        events=a.verified_bls_snapshot_v2()
        now=datetime(2026,12,26,tzinfo=timezone.utc).timestamp()
        st=v.FeedState("BLS","https://example.test",21600,events,"VERIFIED SNAPSHOT")
        exc=HTTPError(st.url,403,"Forbidden",{},None)
        st.failure(exc,now)
        self.assertEqual(st.next_attempt-now,1800)
        self.assertIn("HTTP 403",st.status(now));self.assertIn("45d OK",st.status(now))
        st.failure(exc,now+1800)
        self.assertEqual(st.next_attempt-now,5400)
        st.success(events,"HTML FALLBACK",now+2000)
        self.assertIn("LIVE FEED",st.status(now+2001));self.assertEqual(st.failures,0)
        self.assertIn("STALE",st.status(now+50000))
    def test_news_expiry_not_healthy_on_error(self):
        st=v.FeedState("NEWS","https://example.test",300)
        st.success([a.Event("FOMC",NOW,"ALL","NEWS")],"RSS",NOW)
        self.assertEqual(st.active_count(NOW+1801),0)
        st.failure(OSError(),NOW+1801)
        self.assertFalse(st.events);self.assertIn("DEGRADED",st.status(NOW+1801))
class Independent(unittest.IsolatedAsyncioTestCase):
    async def test_slow_calendar_does_not_block_news(self):
        gate=threading.Event();seen=asyncio.Event()
        st1=v.FeedState("BLS","https://test",21600);st2=v.FeedState("NEWS","https://test",300)
        def fetch(st,now):
            if st.name=="BLS":gate.wait(2)
            return [],"MOCK"
        def notify(st,ok):
            if st.name=="NEWS" and ok:seen.set()
        tasks=[asyncio.create_task(v.feed_worker(st,notify,fetch=fetch)) for st in (st1,st2)]
        try:
            await asyncio.wait_for(seen.wait(),1)
            self.assertFalse(st1.last_success)
            self.assertTrue(st2.last_success)
        finally:
            gate.set()
            for t in tasks:t.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
if __name__=="__main__":unittest.main()
