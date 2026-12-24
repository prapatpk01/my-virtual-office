import unittest
from types import SimpleNamespace
from unittest.mock import patch

from trading.sentinel_log_format import scan,replay,heartbeat,activity,stats
from trading.position_monitor import PositionMonitor


class StructureLogTest(unittest.TestCase):
    def test_scan_and_veto_compact_one_record(self):
        q=dict(regime="LONG",modules={"BB_TRENDLINE":"LONG","OB_STRUCTURE_VWAP":"SHORT","FIB_TRENDLINE_PROFILE":"WAIT"},
               veto="SOFT_VETO",veto_candidates={
                   "long":dict(module="BB_TRENDLINE",score=.83,net_rr=1.45),
                   "short":dict(module="OB_STRUCTURE_VWAP",score=.75,net_rr=1.4,watch=True)})
        out=scan("STRUCTURE3.1","BTC/USDT:USDT",49123.4,"15:15 UTC","15M SCAN","HOLD","WAIT_LIMIT_TOUCH",q,"BB_TRENDLINE")
        self.assertIn("[SENTINEL V3.1 | 15M SCAN] BTC",out)
        self.assertIn("Veto=SOFT_VETO",out)
        self.assertIn("SHORT OB/VWAP WATCH",out)
        self.assertIn("Selected=BB/TL",out)
        self.assertNotIn("\n",out)
        self.assertNotIn("QUANT",out)

    def test_replay_and_activity_no_raw_dict_or_legacy_label(self):
        out=replay("STRUCTURE3.1","CL/USDT:USDT",96,{"OB_STRUCTURE_VWAP":2,"BB_TRENDLINE":1},
                   {"PASS":3},{"WAIT_SETUP":92,"VOLATILITY_SHOCK":1})
        for text in ("V3.1 | REPLAY","Setups=3","BB/TL=1","OB/VWAP=2","Veto P/S/H=3/0/0","WAIT_SETUP=92","no pending-watch or fills/PnL"):
            self.assertIn(text,out)
        a=activity("STRUCTURE3.1",{"SCAN:WAIT_SETUP":2,"SCAN:VOLATILITY_SHOCK":2,"CANDIDATE:buy":1},{"NET_RR":1})
        self.assertIn("Scan records=4",a)
        self.assertIn("BUY=1",a)
        self.assertIn("NET_RR=1",a)
        self.assertNotIn("{",a)
        self.assertIn("PAPER",heartbeat("STRUCTURE3.1",True,7.8,52,60,0,"CYCLE_COMPLETE"))

    def test_stats_uses_v3_series_not_old_full_ledger(self):
        snap=dict(trades=8,open_positions=1,structure_v3_view=dict(trades=2,wins=1,losses=1,breakeven=0,net_pnl=2.5))
        out=stats("STRUCTURE3.1",snap)
        self.assertIn("Closed=2",out)
        self.assertNotIn("Closed=8",out)
        self.assertIn("Net=+2.50",out)
        self.assertNotIn("ledger v2",out)

    def test_structure_health_only_real_components_and_no_legacy_position_key(self):
        m=PositionMonitor()
        m.restore("SOL/USDT:USDT","SentinelV9(SOL/USDT:USDT)",dict(module="BB_TRENDLINE",quant_version="STRUCTURE3.1"))
        p=dict(symbol="SOL/USDT:USDT",strategy="SentinelV9(SOL/USDT:USDT)",side="LONG",entry=60,mark=61,
               health=dict(model="STRUCTURE3.1",label="HEALTHY",score=85,regime="LONG",risk=40,fit=30,progress=15,decision="HOLD"))
        with self.assertLogs("position_monitor",level="INFO") as cap:
            m._event("MONITOR",p)
        out=cap.output[0]
        self.assertIn("V3.1 | POSITION MONITOR",out)
        self.assertIn("Risk=40/40 Fit=30/30 Progress=15/30",out)
        for legacy in ("SentinelV9","Quant Regime","Confirm 0/2","Momentum"):
            self.assertNotIn(legacy,out)

    def test_router_does_not_install_old_trendconfirm_formatter(self):
        import run_bot
        bot=SimpleNamespace(_structure_log_version="STRUCTURE3.1",_log_scan=lambda *args: None)
        before=bot._log_scan
        run_bot._install_trendconfirm_scan_logger(bot)
        self.assertIs(bot._log_scan,before)
