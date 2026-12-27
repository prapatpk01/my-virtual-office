import asyncio, copy, json, os, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import AsyncMock,patch
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"ema_hybrid_bot"))
import xau_challenge_signal as x

NOW=pd.Timestamp("2026-12-28T08:00:10Z")
def payload():
    bars=[]
    for i,t in enumerate(pd.date_range(end=NOW.floor("15min")-pd.Timedelta("15min"),periods=1000,freq="15min")):
        p=3600+(i%11)*.2
        bars.append(dict(time=t.isoformat(),complete=True,open=p,high=p+1,low=p-1,close=p+.1,volume=100+i%20))
    return dict(instrument="XAUUSD",venue="MT5 Demo",price_basis="mid",volume_kind="tick",market_open=True,
                quote=dict(time=NOW.isoformat(),bid=3600.1,ask=3600.4),m15=bars,
                calendar=dict(checked_at=(NOW-pd.Timedelta("10min")).isoformat(),valid_from=(NOW-pd.Timedelta("1h")).isoformat(),
                    valid_until=(NOW+pd.Timedelta("2h")).isoformat(),events=[]))

class Schema(unittest.TestCase):
    def test_valid(self):
        f=x.decode_feed(payload(),NOW);self.assertEqual(f.bars.index[-1],NOW.floor("15min"))
    def test_proxy(self):
        p=payload();p["instrument"]="XAUUSDT"
        with self.assertRaisesRegex(x.FeedError,"NOT_SPOT"):x.decode_feed(p,NOW)
    def test_missing_volume(self):
        p=payload();p["m15"][-1]["volume"]=0
        with self.assertRaisesRegex(x.FeedError,"INVALID_OHLCV"):x.decode_feed(p,NOW)
    def test_missing_news(self):
        p=payload();p.pop("calendar")
        with self.assertRaisesRegex(x.FeedError,"NEWS_CALENDAR"):x.decode_feed(p,NOW)
    def test_bad_quote(self):
        p=payload();p["quote"]["time"]="2026-12-28T07:00:00Z"
        with self.assertRaisesRegex(x.FeedError,"STALE_QUOTE"):x.decode_feed(p,NOW)
    def test_incomplete(self):
        p=payload();p["m15"][-1]["complete"]=False
        with self.assertRaisesRegex(x.FeedError,"UNCONFIRMED"):x.decode_feed(p,NOW)
    def test_stale_candle(self):
        p=payload();p["m15"].pop()
        with self.assertRaisesRegex(x.FeedError,"STALE_CLOSED"):x.decode_feed(p,NOW)
    def test_duplicate(self):
        p=payload();p["m15"].append(p["m15"][-1])
        with self.assertRaisesRegex(x.FeedError,"UNSORTED_OR_DUPLICATE"):x.decode_feed(p,NOW)
    def test_news(self):
        p=payload();p["calendar"]["events"]=[dict(currency="USD",impact="high",time=(NOW+pd.Timedelta("10min")).isoformat())]
        self.assertEqual(x.evaluate(x.decode_feed(p,NOW))[0],"USD_NEWS_BLACKOUT")
    def test_http_rejected(self):
        with self.assertRaisesRegex(x.FeedError,"HTTPS"):x.fetch_feed("http://example.com")
    def test_pure_setup_no_forced_signal(self):
        f=x.decode_feed(payload(),NOW);reason,p,d=x.evaluate(f)
        self.assertIsNone(p);self.assertIn(reason,["DOW_SUPERTREND_WAIT","ADX_CHOP_WAIT","FIB_WAIT","EMA_VWAP_WAIT","REJECTION_WAIT","DUPLICATE_SETUP"])

class Worker(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.text=AsyncMock(return_value=True);self.photo=AsyncMock(return_value=True)
    async def test_no_feed_no_calls(self):
        def blocked(*a):raise AssertionError("network not expected")
        s=x.Scanner(self.tmp.name,self.text,self.photo,url="",token="",enabled=True,fetcher=blocked)
        await s.run_once(NOW);self.assertEqual(s.latest,"WAIT_XAUUSD_FEED")
        self.text.assert_not_called();self.photo.assert_not_called()
        self.assertEqual(list(Path(self.tmp.name).iterdir()),[])
    async def test_verified_payload_signal_only_dedup(self):
        f=x.decode_feed(payload(),NOW)
        proposal=dict(side=1,entry=3600.5,sl=3590.5,tp=3614.,cost_r=.067,bid=3600.1,ask=3600.4,
                      venue="MT5 Demo",volume_kind="tick",fib=(3599.,3601.),dow="HH/HL",supertrend="LONG",
                      adx=25.,chop=45.,ema=True,vwap=True,close=NOW.floor("15min"),expires=NOW.floor("15min")+pd.Timedelta("15min"))
        args=dict(url="https://example.com",token="",enabled=True,fetcher=lambda *a:payload())
        s=x.Scanner(self.tmp.name,self.text,self.photo,**args)
        with patch.object(x,"evaluate",return_value=("SIGNAL",proposal,f.bars)),patch.object(x,"chart",return_value=None):
            await s.run_once(NOW);await s.run_once(NOW)
            ss=x.Scanner(self.tmp.name,self.text,self.photo,**args)
            await ss.run_once(NOW)
        self.text.assert_awaited_once();self.photo.assert_not_called()
        msg=self.text.await_args.args[0]
        self.assertIn("SIGNAL ONLY",msg);self.assertIn("1.35R",msg);self.assertIn("No order",msg)
        self.assertEqual([p.name for p in Path(self.tmp.name).iterdir()],["xau_challenge_alert_state.json"])
    async def test_invalid_feed_no_alert(self):
        p=payload();p["volume_kind"]="none"
        s=x.Scanner(self.tmp.name,self.text,self.photo,url="https://example.com",token="",enabled=True,fetcher=lambda *a:p)
        await s.run_once(NOW);self.assertEqual(s.latest,"MISSING_VALID_VOLUME")
        self.text.assert_not_called();self.photo.assert_not_called()

if __name__=="__main__":unittest.main()
