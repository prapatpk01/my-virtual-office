import asyncio
import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading import basket_grid_six as six, grid_report_six as report
from trading.basket_grid import leg_values

T=1798800000
def book():
    return dict(cash=300.,legs={},closed=0,cooldown=0,six=True,v2=True)
def signal(tag="E2_PULLBACK_LONG",**kw):
    s=dict(hour="LONG",quarter="LONG",micro="LONG",atr=100,bar=T*1000-300000,
           ema=(50030,50020,50010),wt=20,wt2=19,vwap=50300,
           m5_close=50000,trigger=tag,patterns=[tag] if tag.startswith("E") else [],regime="LONG")
    s.update(kw)
    return s

class ReportTests(unittest.TestCase):
    def test_empty_and_stale(self):
        b=book()
        self.assertIn("0/6",report.positions(b,T))
        self.assertIn("WR — · PF —",report.overview(b,None,T))
        self.assertIn("STALE / WAIT DATA",report.overview(b,None,T))
        self.assertIn("HISTORY · 0/10",report.history(b))
        self.assertIn("Signal —",report.engines(b,None))
        self.assertEqual(len(report.pages(b,None,T)),3)

    def test_positions_mark_and_dashboard_are_read_only(self):
        b=book()
        s=signal(vwap=49000)
        six.advance(b,s,50000,T)
        for i in range(1,6):
            self.assertEqual(six.advance(b,s,50000-i*b["step"],T+i*60),"ADD")
        before=copy.deepcopy(b)
        result=report.positions(b,T+300)
        a=b["basket"]
        self.assertEqual(result.count("POSITION #"),6)
        self.assertIn("Avg Entry 49,583.3",result)
        self.assertIn(f"Total Qty {6*a['unit']:.4f} BTC",result)
        self.assertIn(f"Open Net PnL {b['floating']:+.4f}",result)
        self.assertIn("Basket BE ≈",result)
        self.assertIn("Grid เต็ม 6/6",result)
        self.assertIn("Net ไม้เปิดที่ SL",result)
        self.assertIn("E2 EMA trend pullback · ACTIVE",report.engines(b,s))
        self.assertLess(result.index("POSITION #6"),result.index("BASKET SUMMARY"))
        self.assertEqual(b,before)

    def test_short_each_tp_and_next_grid(self):
        b=book()
        s=signal("E2_PULLBACK_SHORT",hour="SHORT",quarter="SHORT",vwap=52000)
        six.advance(b,s,50000,T)
        six.advance(b,s,50200,T+60)
        a=b["basket"]
        result=report.positions(b,T+60)
        self.assertIn("🔴 SHORT",result)
        self.assertIn("Avg Entry 50,100.0",result)
        self.assertIn("Next grid ≈ 50,333.3",result)
        for e in a["fills"]:
            self.assertIn(f"TP ≈ {leg_values(a,e,50200)[2]:,.1f}",result)

    def test_legacy_and_engine_accounting(self):
        b=book()
        b.update(closed=5,results=dict(w=3,l=2,flat=0,gains=2.,losses=1.,fees=.2,TP=3,SL=1,MIGRATION=1),
                 engines={"E2":dict(n=2,w=1,gain=.7,loss=.5)},
                 eight_stats={"E2":dict(n=1,w=0,gain=0.,loss=.4)})
        msg=report.overview(b,None,T)
        self.assertIn("WR 60.0% · PF 2.00",msg)
        self.assertIn("Expectancy +0.2000",msg)
        self.assertIn("Migration 1",msg)
        msg=report.engines(b)
        self.assertIn("N 2 · WR 50.0% · PF 1.40 · Net +0.2000",msg)
        self.assertIn("Legacy 8E (แยก) · 1 ไม้ · Net -0.4000",msg)
        self.assertIn("ไม่ระบุ Engine 2",msg)

    def test_tp_partial_and_close_reason_exact(self):
        b=book()
        s=signal(vwap=52000)
        six.advance(b,s,50000,T)
        self.assertIn("TRADE |",report.trade_log(b,"OPEN_E2_PULLBACK_LONG"))
        six.advance(b,s,49800,T+60)
        self.assertIn("positions=2/6",report.trade_log(b,"ADD"))
        self.assertEqual(six.advance(b,s,50300,T+120),"PARTIAL_TP")
        self.assertEqual(b["last_partial"]["exit_detail"],"LEG_TARGET")
        self.assertIn("reason=LEG_TARGET",report.trade_log(b,"PARTIAL_TP"))
        self.assertEqual(six.advance(b,s,50700,T+180),"CLOSE_TP")
        row=b["history"][0]
        self.assertEqual(row["exit_detail"],"LEG_TARGET")
        self.assertIn("reason=LEG_TARGET",report.trade_log(b,"CLOSE_TP"))
        self.assertIn("รวม partial 1",report.history(b))
        self.assertIn("Net "+report.signed(row["net"]),report.history(b))
        self.assertAlmostEqual(row["net"],b["cash"]-300)

    def test_exit_reason_vwap_and_basket(self):
        b=book()
        s=signal(vwap=50150)
        six.advance(b,s,50000,T)
        self.assertEqual(six.advance(b,s,50150,T+60),"HOLD")
        self.assertEqual(six.advance(b,s,50200,T+120),"CLOSE_TP")
        self.assertEqual(b["history"][0]["exit_detail"],"VWAP_RETURN")
        b=book()
        s=signal(vwap=52000)
        six.advance(b,s,50000,T)
        for i in range(1,3):
            self.assertEqual(six.advance(b,s,50000-i*b["step"],T+i*60),"ADD")
        self.assertEqual(six.advance(b,s,49950,T+180),"CLOSE_TP")
        self.assertEqual(b["history"][0]["exit_detail"],"BASKET_POSITIVE")

    def test_stop_and_scan_decisions(self):
        b=book()
        s=signal("E5_BOS_RETEST_LONG",breakout_level=49790)
        six.advance(b,s,50000,T)
        s.update(m5_close=49780)
        event=six.advance(b,s,49800,T+60)
        self.assertEqual(event,"ADD_PAUSED")
        text=report.scan_log(b,s,49800,event)
        for token in ("SCAN","H1=LONG","M15=LONG","E5=LONG","action=ADD_PAUSED","M5 ยังไม่ยืนยัน","positions=1/6"):
            self.assertIn(token,text)
        self.assertEqual(six.advance(b,s,49000,T+120),"CLOSE_SL")
        self.assertIn("reason=STOP_PRICE",report.trade_log(b,"CLOSE_SL"))
        self.assertIn("แตะ Basket SL",report.history(b))
        self.assertIn("E1=—",report.scan_log(b,{"trigger":"DATA_WAIT"},49000,"DATA_WAIT"))

    def test_history_ten_and_telegram_limits(self):
        b=book()
        s=signal()
        for i in range(12):
            s["bar"]+=300000
            six.advance(b,s,50000,T+i*300)
            six.advance(b,s,51000,T+i*300+60)
        self.assertEqual(b["closed"],12)
        self.assertEqual(len(b["history"]),10)
        row=b["history"][0]
        b["history"][-1].update(key="E2-1",engine="E2",reason="MIGRATION",exit_detail="MIGRATION")
        hist=report.history(b)
        self.assertIn("HISTORY · 10/10",hist)
        self.assertIn("E2 (8E)",hist)
        self.assertIn("ย้ายระบบ 8E → 6E",hist)
        self.assertIn(report.signed(row["net"]),hist)
        self.assertLess(hist.index("01 ·"),hist.index("10 ·"))
        for page in report.pages(b,s,T+4000):
            c=report.chunks(page)
            self.assertEqual(len(c),1)
            self.assertLessEqual(len(c[0].encode("utf-16-le"))//2,3900)
        c=report.chunks("🔥"*4200+"\nEND")
        self.assertTrue(all(len(x.encode("utf-16-le"))//2<=3900 for x in c))
        self.assertEqual("".join(c).replace("\n",""),"🔥"*4200+"END")

    def test_tick_integration(self):
        async def run():
            grid=six.BasketGrid.__new__(six.BasketGrid)
            grid.conn=SimpleNamespace(paper=True)
            grid.ex=SimpleNamespace(fetch_ticker=AsyncMock(return_value={"last":50000}))
            grid.book=book()
            grid.signal=signal()
            grid.refresh=AsyncMock()
            grid.save=Mock()
            grid.notify=AsyncMock()
            grid.entry_alert=AsyncMock()
            await grid.tick(T)
            self.assertIn("SCAN | BTCUSDT",grid.summary)
            self.assertIn("TRADE |",grid.notify.await_args.args[0])
            self.assertIn("OPEN",grid.notify.await_args.args[0])
            grid.entry_alert.assert_awaited_once()
            self.assertEqual(grid.report_signal,grid.signal)
            grid.ex.fetch_ticker.return_value={"last":51000}
            await grid.tick(T+60)
            self.assertIn("CLOSE_TP",grid.notify.await_args.args[0])
            self.assertEqual(grid.book["closed"],1)
        asyncio.run(run())
