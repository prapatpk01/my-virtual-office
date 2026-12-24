import asyncio
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.trading.signal_state import SignalState, PAPER_TAKER_FEE, PAPER_START_BALANCE
from app.trading.sentinel_stats import apply_paper_stats_window, build_paper_snapshot, render_paper_stats, telegram_chunks


class PaperStatsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name)/"state.json")
        self.sig = SignalState(self.path)

    def test_partial_then_loss_final_is_total_win_and_persisted(self):
        s = self.sig
        s.open_paper_position("BTC","long",100,95,"S",amount=2,leverage=20,module="TREND",tp1=110)
        s.record_paper_partial("BTC",110,.5,"S",filled_amount=1,reason="TP1")
        self.assertEqual(s._paper_positions["BTC||S"]["amount"],1)
        partial = 10-(100+110)*PAPER_TAKER_FEE
        self.assertAlmostEqual(s.paper_balance,PAPER_START_BALANCE+partial)
        s = SignalState(self.path)
        result = s.record_outcome("BTC","long",100,98,100,120,"locked_sl","S",fill={"net_pnl":-2},paper_mode=True)
        net = partial-2-(100+98)*PAPER_TAKER_FEE
        self.assertTrue(result["won"])
        self.assertEqual(result["pnl_usd"],round(net,2))
        self.assertEqual(result["pnl_r"],round(net/10,2))
        self.assertTrue(result["tp1_hit"])
        self.assertEqual(result["module"],"TREND")
        self.assertAlmostEqual(s.paper_balance,PAPER_START_BALANCE+net)
        self.assertEqual(len(s._outcomes),1)
        self.assertAlmostEqual(SignalState(self.path).paper_balance,s.paper_balance)

    def test_virtual_does_not_pop_real_position_or_change_balance(self):
        s=self.sig
        s.open_paper_position("BTC","short",100,105,"S",amount=2)
        cash=s.paper_balance
        s.record_outcome("BTC","short",100,90,105,90,"take_profit","S",virtual=True)
        self.assertIn("BTC||S",s._paper_positions)
        self.assertEqual(s.paper_balance,cash)
        self.assertEqual(s.summary()["trades"],0)

    def test_consistent_window_break_even_and_streak(self):
        now=int(time.time()*1000)
        pnls=[-2,1,1,1,-1,1,1,1]
        rows=[dict(ts=now+i,pnl_usd=p,pnl_r=p/2,won=False,symbol="BTC" if i<3 else "SOL",strategy="S",module="TREND") for i,p in enumerate(pnls)]
        s=apply_paper_stats_window(dict(_ledger=rows,_fired=[]))
        self.assertEqual((s["wins"],s["losses"],s["win_rate"],s["streak_label"]),(6,2,75,"W3"))
        self.assertEqual(sum(d["wins"] for d in s["per_symbol"].values()),s["wins"])
        self.assertEqual(sum(d["net_pnl"] for d in s["by_module"].values()),s["net_pnl"])
        new=apply_paper_stats_window(s,(now+4)/1000)
        self.assertEqual((new["trades"],new["wins"],new["last5"][0]["pnl_usd"]),(3,3,1))
        self.assertEqual(new["profit_factor"],"∞")
        empty=apply_paper_stats_window(s,(now+10)/1000)
        self.assertEqual(empty["trades"],0)
        be=apply_paper_stats_window(dict(_ledger=[dict(ts=now,pnl_usd=0,pnl_r=0)],_fired=[]))
        self.assertEqual((be["wins"],be["losses"],be["breakeven"]),(0,0,1))

    def test_mark_equity_and_missing_price(self):
        s=self.sig
        s.open_paper_position("BTC","short",100,105,"S",amount=2,leverage=20,tp1=95)
        class Connector:
            paper=True
            _futures=True
            async def fetch_ticker(self,symbol):
                return {"last":90}
        p=dict(symbol="BTC",strategy="S",entry=100,amount=2,side="short",stop_loss=105,take_profit=80)
        bot=SimpleNamespace(_sig=s,connector=Connector(),risk=SimpleNamespace(get_positions=lambda:[p]))
        report=asyncio.run(build_paper_snapshot(bot))
        floating=20-(100+90)*2*PAPER_TAKER_FEE
        self.assertAlmostEqual(report["unrealized_pnl"],floating)
        self.assertAlmostEqual(report["equity"],PAPER_START_BALANCE+floating)
        self.assertAlmostEqual(report["used_margin"],10)
        self.assertAlmostEqual(report["available"],report["equity"]-10)
        self.assertIn("Now : 90",render_paper_stats(report))
        async def unavailable(symbol):
            raise RuntimeError("network")
        bot.connector.fetch_ticker=unavailable
        report=asyncio.run(build_paper_snapshot(bot))
        self.assertIsNone(report["equity"])
        self.assertIsNone(report["unrealized_pnl"])
        self.assertIn("Now : N/A",render_paper_stats(report))

    def test_legacy_position_unchanged(self):
        s=self.sig
        s.open_paper_position("BTC","long",100,90,"S")
        old=s._paper_positions["BTC||S"]["amount"]
        s.record_paper_partial("BTC",110,.5,"S",filled_amount=.1)
        self.assertAlmostEqual(s._paper_positions["BTC||S"]["amount"],old*.5)


    def test_v3_render_hides_retired_modules_without_deleting_ledger(self):
        now = int(time.time()*1000)
        self.sig._outcomes = [
            dict(ts=now-2000, symbol="XAU", side="short", module="TREND",
                 strategy="old", pnl_usd=-10, pnl_r=-1, paper_mode=True),
            dict(ts=now-1000, symbol="SOL", side="long", module="BB_TRENDLINE",
                 strategy="SentinelV9(SOL)", quant_version="STRUCTURE3.0",
                 pnl_usd=3, pnl_r=1.5, paper_mode=True),
        ]
        bot = SimpleNamespace(_sig=self.sig, connector=SimpleNamespace(paper=True),
                              risk=SimpleNamespace(get_positions=lambda: []))
        snap = asyncio.run(build_paper_snapshot(bot))
        rendered = render_paper_stats(snap)
        self.assertEqual(snap["trades"], 2)
        self.assertEqual(len(self.sig._outcomes), 2)
        self.assertEqual(snap["structure_v3_view"]["trades"], 1)
        self.assertIn("Trades: 1 (1W / 0L / 0BE)", rendered)
        self.assertIn("BB + Trendline", rendered)
        self.assertIn("OB + Structure + VWAP", rendered)
        self.assertIn("Fib + Trendline + VP", rendered)
        for retired in ("MEAN_REVERSION", "VOLATILITY_EXPANSION", "TREND:", "RANGE:",
                        "BREAKOUT:", "SMC_ICT", "V2.1 ONLY", "V2.2 ONLY", "QUANT V2 ONLY", "XAU"):
            self.assertNotIn(retired, rendered)

    def test_telegram_chunks(self):
        msg="🟢 abc\n"*1500
        chunks=list(telegram_chunks(msg))
        self.assertGreater(len(chunks),1)
        self.assertTrue(all(len(x.encode("utf-16-le"))//2<=3900 for x in chunks))


if __name__ == "__main__":
    unittest.main()


class FreshQuantStatsTest(unittest.TestCase):
    def test_reset_persists_empty_epoch_and_keeps_new_trades(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d)/"state.json")
            s = SignalState(path)
            now = int(time.time()*1000)
            s._fired = [{"ts":now}]
            s._outcomes = [{"ts":now,"pnl_usd":-12.34}]
            s._pending = {"old":{"ts":now}}
            s._paper_balance = 987.66
            s._save()
            self.assertEqual(s.reset_paper_stats_once("test-epoch"), "applied")
            for f in (path, path+".bak"):
                saved = json.loads(Path(f).read_text())
                self.assertEqual((saved["fired"],saved["outcomes"],saved["pending"]),([],[],{}))
                self.assertEqual(saved["stats_epoch"]["id"],"test-epoch")
            s = SignalState(path)
            bot = SimpleNamespace(_sig=s, connector=SimpleNamespace(paper=True),
                                  risk=SimpleNamespace(get_positions=lambda:[]))
            snap = asyncio.run(build_paper_snapshot(bot))
            self.assertEqual((snap["trades"],snap["signals_fired"],snap["starting_balance"],
                              snap["realized_pnl"],snap["return_pct"]), (0,0,987.66,0,0))
            self.assertGreater(snap["since"],0)
            s._fired.append({"ts":now+1000})
            s._save()
            s = SignalState(path)
            self.assertEqual(s.reset_paper_stats_once("test-epoch"),"already_applied")
            self.assertEqual(len(s._fired),1)

    def test_reset_defers_if_position_is_open(self):
        with tempfile.TemporaryDirectory() as d:
            s = SignalState(str(Path(d)/"state.json"))
            s.open_paper_position("BTC","long",100,95,"S",amount=2)
            s._outcomes = [{"ts":int(time.time()*1000),"pnl_usd":1}]
            self.assertEqual(s.reset_paper_stats_once("test-epoch"),"deferred")
            self.assertEqual(len(s._outcomes),1)
            self.assertIn("BTC||S",s._paper_positions)
