import copy,sys,unittest,json,tempfile
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch,AsyncMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_e2 as e2,grid_report_e2 as report,basket_grid_six as old

def book():return dict(cash=300.,legs={},closed=0,cooldown=0)
def sig(side="LONG",**kw):
    s=dict(hour=side,quarter=side,bar=300000,atr=100,trigger="E2_PULLBACK_"+side,patterns=["E2_PULLBACK_"+side])
    s.update(kw);return s

def advance_v3(*args,**kwargs):
    return e2.advance(*args,entry_model=e2.V3_VERSION,target_schedule=e2.V31_TARGET_SCHEDULE,**kwargs)

class SingleGrid(unittest.TestCase):
    def test_five_fixed_levels_and_averaging_long_short(self):
        for side,d in (("LONG",1),("SHORT",-1)):
            b=book();s=sig(side)
            self.assertEqual(advance_v3(b,s,60000,1),"OPEN_E2_PULLBACK_"+side)
            a=b["basket"];levels=list(a["levels"]);stop=a["stop"];qs=e2.qtys(a)
            self.assertEqual(len(levels),5)
            self.assertAlmostEqual(a["risk"],sum(a["risk_levels"]))
            self.assertEqual(a["amounts"],[1.,1.,1.,2.,2.])
            self.assertGreater(qs[3],qs[0]);self.assertGreater(qs[4],qs[1])
            self.assertEqual(levels,[60000-d*i*300 for i in range(5)])
            self.assertAlmostEqual(stop,60000-d*1500)
            self.assertEqual(advance_v3(b,s,levels[2],2),"ADD")
            self.assertEqual(a["fills"],levels[:3])
            self.assertEqual(advance_v3(b,s,levels[2],3),"HOLD")
            self.assertEqual(advance_v3(b,dict(s,atr=1000,hour="UNKNOWN",trigger="DATA_WAIT"),levels[4],4),"ADD")
            self.assertEqual(a["fills"],levels)
            self.assertEqual(a["levels"],levels)
            self.assertEqual(a["stop"],stop)
            v=e2.values(a,stop)
            self.assertLessEqual(-v["net"],a["risk"]+1e-10)
            self.assertEqual(advance_v3(b,s,levels[4],5),"HOLD")
            self.assertEqual(advance_v3(b,s,stop,6),"CLOSE_SL")
            self.assertEqual(b["history"][0]["count"],5)

    def test_exact_threshold_no_partial_and_round_restart(self):
        for n in (1,2,3,4,5):
            for side,d in (("LONG",1),("SHORT",-1)):
                b=book();s=sig(side);advance_v3(b,s,60000,1)
                a=b["basket"]
                if n>1:self.assertEqual(advance_v3(b,s,a["levels"][n-1],2),"ADD")
                v=e2.values(a,60000)
                self.assertEqual(advance_v3(b,s,v["tp"]-d*.01,3),"HOLD")
                self.assertEqual(advance_v3(b,s,v["tp"],3),"HOLD")
                self.assertEqual(len(a["fills"]),n)
                self.assertEqual(b["closed"],0)
                self.assertEqual(advance_v3(b,s,v["tp"]+d*.01,4),"CLOSE_TP")
                self.assertFalse(b["legs"])
                r=b["history"][0];self.assertGreater(r["net_r"],e2.V31_TARGET_SCHEDULE[n-1])
                self.assertEqual(r["target_r"],e2.V31_TARGET_SCHEDULE[n-1])
                self.assertEqual(r["count"],n);self.assertEqual(r["partials"],0)
                self.assertAlmostEqual(b["cash"]-300,r["net"])
                self.assertEqual(advance_v3(b,s,60000,5),"WAIT_NEW_BAR")
                self.assertEqual(advance_v3(b,dict(s,bar=600000),60000,6),"OPEN_E2_PULLBACK_"+side)

    def test_weighted_average_and_profit_at_all_fills(self):
        for mode in ("margin","risk"):
            for side,d in (("LONG",1),("SHORT",-1)):
                b=book();s=sig(side);advance_v3(b,s,60000,1,sizing_mode=mode)
                a=b["basket"];qs=e2.qtys(a)
                advance_v3(b,s,a["levels"][-1],2)
                p=a["levels"][-1];v=e2.values(a,p)
                expected=sum(e*q for e,q in zip(a["levels"],qs))/sum(qs)
                self.assertAlmostEqual(v["avg"],expected)
                self.assertNotAlmostEqual(v["avg"],sum(a["levels"])/5)
                self.assertAlmostEqual(v["risk"],a["risk"])
                self.assertAlmostEqual(v["net"],sum(q*(d*(p-e)-e2.COST*(e+p)) for e,q in zip(a["levels"],qs)))
                self.assertEqual(advance_v3(b,s,v["tp"]-d*.001,3),"HOLD")
                self.assertEqual(advance_v3(b,s,v["tp"]+d*.001,4),"CLOSE_TP")
                self.assertEqual(b["history"][0]["fill_quantities"],qs)
                self.assertEqual(b["history"][0]["target_r"],.4)

    def test_explicit_sizing_round_down(self):
        for mode in ("margin","risk"):
            b=book();s=sig();advance_v3(b,s,60000,1,sizing_mode=mode)
            a=b["basket"]
            actual=a["margin_levels"] if mode=="margin" else a["risk_levels"]
            self.assertTrue(all(v<=t+1e-9 for v,t in zip(actual,a["amounts"])))
            self.assertLessEqual(sum(actual),7.)
        self.assertIsNone(e2.weighted.plan([60000,59700,59400,59100,58800],58500,"margin",1.,300.))
        self.assertIsNone(e2.weighted.plan([60000,59700,59400,59100,58800],58500,"risk",20.,.1))

    def test_v1_basket_preserves_065_and_no_new_legs(self):
        b=book();s=sig()
        b["basket"]=dict(d=1,unit=.0003,levels=[60000-i*300 for i in range(5)],fills=[60000],times=[1],opened=1,setup=s["trigger"],stop=58500,risk=.9,max_legs=5,entry_model=e2.LEGACY_VERSION)
        self.assertEqual(advance_v3(b,s,59700,2),"LEGACY_HOLD")
        a=b["basket"];v=e2.values(a,59700)
        self.assertEqual(e2.target(a),.65)
        self.assertEqual(len(a["fills"]),1)
        self.assertEqual(advance_v3(b,s,v["tp"]+.001,3),"CLOSE_TP")
        self.assertEqual(b["history"][0]["target_r"],.65)

    def test_gap_stop_before_any_grid_fill(self):
        b=book();s=sig();advance_v3(b,s,60000,1)
        self.assertEqual(advance_v3(b,s,58000,2),"CLOSE_SL")
        self.assertEqual(b["history"][0]["count"],1)

    def test_wrong_engine_no_entry(self):
        b=book()
        self.assertEqual(advance_v3(b,sig(trigger="E6_SQUEEZE_LONG"),60000,1),"E6_SQUEEZE_LONG")
        self.assertFalse(b.get("basket"))

    def test_legacy_no_add(self):
        b=book();s=sig(trigger="E6_SQUEEZE_LONG",patterns=["E6_SQUEEZE_LONG"])
        old.advance(b,s,60000,1)
        a=b["basket"];self.assertTrue(e2.old_round(b))
        event=e2.settle_legacy(b,s,60000-b["step"],2)
        self.assertEqual(event,["ADD_PAUSED"])
        self.assertEqual(len(a["fills"]),1)

    def test_report_fixed_pending_levels_and_read_only(self):
        b=book();s=sig();advance_v3(b,s,60000,1)
        oldbook=copy.deepcopy(b);msg=report.positions(b,2)
        self.assertIn("1/5",msg);self.assertEqual(msg.count("WAITING"),4)
        self.assertIn("Net R",msg);self.assertIn("1.20R",msg)
        self.assertEqual(oldbook,b)
        self.assertIn("E2 DYNAMIC AVG",report.scan_log(b,s,60000,"HOLD"))

    def test_signal_macd_vwap_and_htf(self):
        rows=[[i*300000,100,101,99,100,10] for i in range(60)]
        rows[-1]=[59*300000,100,102,99.9,101,10]
        s=sig(ema=(100.,99.,98.),atr=1,detail="READY")
        with patch.object(e2,"macd",return_value=iter([(0,0,0),(1,0,1)])),patch.object(e2,"session_vwap",return_value=100):
            e2.evaluate(s,rows,vwap_mode="direction")
        self.assertEqual(s["trigger"],"E2_PULLBACK_LONG")
        s=sig(ema=(100.,99.,98.),quarter="SHORT",atr=1,detail="READY")
        with patch.object(e2,"macd",return_value=iter([(0,0,0),(1,0,1)])),patch.object(e2,"session_vwap",return_value=100):
            e2.evaluate(s,rows,vwap_mode="direction")
        self.assertEqual(s["trigger"],"WAIT_HTF")

    def test_schedule_is_persisted_and_changes_on_add(self):
        b=book();s=sig()
        advance_v3(b,s,60000,1)
        a=b["basket"]
        self.assertEqual(a["target_schedule"],[1.2,.8,.8,.6,.4])
        for i,r in enumerate(a["target_schedule"]):
            if i:advance_v3(b,s,a["levels"][i],i+2)
            self.assertEqual(e2.target(a),r)
            v=e2.values(a,b["last"])
            self.assertAlmostEqual(e2.values(a,v["tp"])["r"],r,places=10)
        restored=copy.deepcopy(b)
        self.assertEqual(e2.target(restored["basket"]),.4)

    def test_legacy_weighted_preserves_fixed_tp_and_plan(self):
        b=book();s=sig();advance_v3(b,s,60000,1)
        a=b["basket"];a["entry_model"]=e2.WEIGHTED_LEGACY_VERSION
        del a["target_schedule"];a["target_r"]=.85
        self.assertFalse(e2.old_round(b))
        self.assertEqual(advance_v3(b,s,a["levels"][3],2),"ADD")
        self.assertEqual(e2.target(a),.85)
        self.assertEqual(len(a["fills"]),4)
        self.assertEqual(advance_v3(b,s,e2.values(a,60000)["tp"]+.01,3),"CLOSE_TP")
        self.assertEqual(b["history"][0]["target_r"],.85)

class EntryTimeframe(unittest.IsolatedAsyncioTestCase):
    async def test_pipeline_uses_closed_m15_h1_m30_and_cached_signal(self):
        bot=object.__new__(e2.BasketGrid)
        bot.book=book();bot.signal=None
        period=e2.ENTRY_BAR_MS
        now=300*period/1000+1
        rows=[[i*period,60000+i,60010+i,59990+i,60001+i,10] for i in range(8,301)]
        bot.ex=type("Exchange",(),{})()
        bot.ex.fetch_ohlcv=AsyncMock(return_value=rows)
        bot.bias=AsyncMock(return_value="LONG")
        await bot.refresh(now)
        bot.ex.fetch_ohlcv.assert_awaited_once_with(e2.BTC,"15m",limit=293)
        self.assertEqual([c.args[:2] for c in bot.bias.await_args_list],[("30m",1800000),("1h",3600000)])
        self.assertEqual(bot.signal["bar_ms"],period)
        self.assertEqual(bot.signal["bar"],299*period)
        self.assertEqual(bot.candles[-1][0],299*period)
        self.assertEqual(len(bot.candles),288)
        await bot.refresh(now+15)
        self.assertEqual(bot.ex.fetch_ohlcv.await_count,1)

class RecoveryGrid(unittest.TestCase):
    def test_no_vwap_gate_but_htf_and_macd_required(self):
        rows=[[i*900000,100,101,99,100,10] for i in range(60)]
        rows[-1]=[59*900000,100,102,99.9,101,10]
        s=sig(ema=(100.,99.,98.),atr=1,detail="READY",bar_ms=900000)
        with patch.object(e2,"macd",return_value=iter([(0,0,0),(1,0,1)])),patch.object(e2,"session_vwap",side_effect=AssertionError("VWAP must not be read")):
            e2.evaluate(s,rows,vwap_mode="off")
        self.assertEqual(s["trigger"],"E2_PULLBACK_LONG")
        self.assertIsNone(s["vwap_confirm"])
        with patch.object(e2,"macd",return_value=iter([(0,0,1),(1,0,0)])):
            e2.evaluate(s,rows,vwap_mode="off")
        self.assertEqual(s["trigger"],"WAIT_MACD")
        s["quarter"]="SHORT"
        with patch.object(e2,"macd",return_value=iter([(0,0,0),(1,0,1)])):
            e2.evaluate(s,rows,vwap_mode="off")
        self.assertEqual(s["trigger"],"WAIT_HTF")
        s["quarter"]="LONG"
        with patch.object(e2,"macd",return_value=iter([(0,0,0),(1,0,1)])),patch.object(e2,"session_vwap",return_value=999):
            e2.evaluate(s,rows,vwap_mode="direction")
        self.assertEqual(s["trigger"],"WAIT_VWAP")

    def test_loss_gate_delay_actual_fill_and_fixed_risk_long_short(self):
        for side,d in (("LONG",1),("SHORT",-1)):
            b=book();s=sig(side,bar_ms=900000);e2.advance(b,s,50000,100.)
            a=b["basket"];levels=list(a["levels"]);stop=a["stop"];budget=a["risk"]
            self.assertEqual(a["entry_model"],e2.VERSION)
            self.assertEqual(a["add_gates"],list(e2.ADD_GATES))
            self.assertEqual(a["add_delays"],list(e2.ADD_DELAYS))
            self.assertEqual(e2.advance(b,s,levels[1],401),"WAIT_LOSS_GATE")
            now=100.
            for n in range(1,5):
                info=e2.next_add(a,b["last"],now)
                px=info["threshold"]-d*.01
                self.assertEqual(e2.advance(b,s,px,now+info["delay"]-1),"WAIT_ADD_TIME")
                now+=info["delay"]
                self.assertEqual(e2.advance(b,s,px,now),"ADD")
                self.assertAlmostEqual(a["fills"][-1],px)
                self.assertEqual(len(a["fills"]),n+1)
                self.assertEqual(a["levels"],levels)
                self.assertEqual(a["stop"],stop)
                self.assertEqual(a["risk"],budget)
                q=a["qty_levels"][n]
                self.assertLessEqual(e2.weighted.leg_risk(px,stop,q),a["risk_levels"][n]+1e-9)
                self.assertLessEqual(q*px/a["leverage"],a["amounts"][n]+1e-9)
                self.assertEqual(e2.target(a),e2.TARGET_SCHEDULE[n])
            self.assertLessEqual(e2.values(a,stop)["risk"],budget+1e-9)
            tp=e2.values(a,b["last"])["tp"]
            self.assertEqual(e2.advance(b,s,tp,now+1),"HOLD")
            self.assertEqual(e2.advance(b,s,tp+d*.01,now+2),"CLOSE_TP")
            self.assertEqual(b["history"][0]["count"],5)

    def test_gap_only_one_add_and_stop_priority(self):
        b=book();s=sig();e2.advance(b,s,50000,100)
        a=b["basket"];deep=a["levels"][4]
        self.assertEqual(e2.advance(b,s,deep,400),"ADD")
        self.assertEqual(len(a["fills"]),2)
        self.assertNotEqual(e2.advance(b,s,deep,415),"ADD")
        self.assertEqual(len(a["fills"]),2)
        self.assertEqual(e2.advance(b,s,a["stop"],416),"CLOSE_SL")

    def test_reporting_and_persistence(self):
        b=book();s=sig(vwap_mode="off");e2.advance(b,s,50000,100)
        a=b["basket"];p=e2.next_add(a,50000,100)["threshold"]-.01
        self.assertEqual(e2.advance(b,s,p,200),"WAIT_ADD_TIME")
        cb=copy.deepcopy(b)
        message=report.positions(b,200)
        self.assertIn("WAIT_ADD_TIME",message);self.assertIn("-0.30R",message)
        self.assertIn("5m",message);self.assertEqual(b,cb)
        self.assertIn("add_status=WAIT_ADD_TIME",report.scan_log(b,s,p,"WAIT_ADD_TIME"))
        self.assertEqual(e2.advance(cb,s,p,400),"ADD")
        self.assertEqual(len(cb["basket"]["fills"]),2)

class VersionReset(unittest.IsolatedAsyncioTestCase):
    async def test_v32_market_migration_archive_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot=object.__new__(e2.BasketGrid);bot.path=Path(tmp)/"book.json"
            bot.conn=SimpleNamespace(paper=True);bot.ex=SimpleNamespace(fetch_ticker=AsyncMock(return_value={"last":49975.}))
            bot.book=book();e2.advance(bot.book,sig(),50000.,100.,entry_model=e2.V31_VERSION,target_schedule=e2.V31_TARGET_SCHEDULE)
            bot.book["restats_pending"]=e2.RESET_EPOCH;bot.save=lambda:bot.path.write_text(json.dumps(bot.book))
            bot.notify=AsyncMock()
            self.assertTrue(await bot.settle_version_reset(1000.))
            self.assertEqual(bot.book["cash"],300.);self.assertEqual(bot.book["closed"],0)
            self.assertTrue(e2.restats.flat(bot.book));self.assertEqual(bot.book["auto_reset_epoch"],e2.RESET_EPOCH)
            archive=json.loads((bot.path.parent/bot.book["previous_archive"]).read_text())
            self.assertEqual(archive["closed"],1)
            self.assertEqual(archive["history"][0]["reason"],"MIGRATION")
            self.assertEqual(archive["history"][0]["exit"],49975.)
            self.assertEqual(archive["history"][0]["entry_model"],e2.V31_VERSION)
            self.assertEqual(archive["history"][0]["exit_detail"],"RESTATS_V32_PAPER_MARKET")
            self.assertFalse(await bot.settle_version_reset(1001.))
            self.assertEqual(bot.ex.fetch_ticker.await_count,1)

    async def test_reset_requires_paper_and_valid_quote(self):
        bot=object.__new__(e2.BasketGrid)
        bot.conn=SimpleNamespace(paper=False)
        bot.book=book();bot.book["restats_pending"]=e2.RESET_EPOCH
        with self.assertRaises(RuntimeError):await bot.settle_version_reset(100.)
        bot.conn.paper=True;e2.advance(bot.book,sig(),50000,1)
        bot.ex=SimpleNamespace(fetch_ticker=AsyncMock(return_value={"last":0.}))
        old=copy.deepcopy(bot.book)
        with self.assertRaises(ValueError):await bot.settle_version_reset(100.)
        self.assertEqual(old,bot.book)
