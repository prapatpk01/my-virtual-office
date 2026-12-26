"""Production-import smoke test and real scan path through an offline fake exchange."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def test_production_runtime_paper_and_journal(self):
        code = r'''
import asyncio, importlib.util, json, os, sys, tempfile, types, time
from pathlib import Path
from unittest.mock import AsyncMock
import pandas as pd
ccxt = types.ModuleType("ccxt"); ccxt.__path__ = []
a = types.ModuleType("ccxt.async_support")
class Fake:
    calls = 0
    def __init__(self, config): Fake.calls += 1
    async def load_markets(self): pass
    def market(self, symbol): return {"contractSize":1,"precision":{"amount":0.01},"limits":{"amount":{"min":0.01},"cost":{"min":5}}}
a.bitget = a.okx = Fake; ccxt.async_support = a
sys.modules.update({"ccxt": ccxt, "ccxt.async_support": a})
spec = importlib.util.spec_from_file_location("ema_runtime", "ema_hybrid_bot/main.py")
m = importlib.util.module_from_spec(spec); sys.modules[spec.name] = m
spec.loader.exec_module(m)
os.environ.update(PAPER_TRADING="false", EXCHANGE_ID="bitget", LEVERAGE="20")
try: m.Bot()
except RuntimeError: pass
else: raise AssertionError("LIVE boot accepted")
assert Fake.calls == 0, "LIVE initialized exchange"
with tempfile.TemporaryDirectory() as state:
    p = Path(state)/"ema_hybrid_trades.jsonl"
    old = json.dumps({"trigger":"MA_CROSS|ENGINE_TP2","close_ms":1,"pnl":1})+"\n"
    p.write_text(old)
    os.environ.update(PAPER_TRADING="true", STATE_DIR=state, EMA_STRATEGY_VERSION="V2", SYMBOLS="BTC/USDT:USDT")
    bot = m.Bot()
    assert bot.cfg.paper and bot.client.paper and bot.cfg.leverage == 20
    assert (bot.TP1_R,bot.TP1_TRIM_PCT,bot.TP1_LOCK_R)==(1.22,0.7,0.15)
    assert p.read_text()==old and len(bot.ema_journal)==1
    # Test the actual market order scan path with a fixture signal and mocked order transport.
    async def scan():
        symbol=bot.cfg.symbols[0]
        # Provider OHLCV timestamps represent opening times. Verify open candles
        # are dropped at both nanosecond and microsecond datetime resolutions.
        now=1797834900000
        raw=[[now-900000,100,101,99,100,1],[now,100,101,99,100,1]]
        bot.client.fetch_ohlcv=AsyncMock(return_value=raw)
        from unittest.mock import patch
        original=m.core._ohlcv_to_df
        for unit in ("ns","us"):
            def convert(rows):
                d=original(rows)
                d.index=d.index.as_unit(unit)
                return d
            bot._ohlcv_cache.clear()
            with patch.object(m.core,"_ohlcv_to_df",convert), patch.object(m.core.time,"time",return_value=now/1000):
                closed=await bot._frame(symbol,"15m",15)
            assert len(closed)==1 and closed.index[-1]==pd.Timestamp(now-900000,unit="ms",tz="UTC")
        now=pd.Timestamp.now(tz="UTC")
        idx=pd.date_range(end=now.floor("15min")-pd.Timedelta(minutes=15),periods=100,freq="15min")
        df=pd.DataFrame({"open":100., "high":100.2,"low":99.5,"close":100.},index=idx)
        h1=df.copy()
        h1.index=pd.date_range(end=now.floor("h")-pd.Timedelta(hours=1),periods=100,freq="h")
        bot._entry_frames=AsyncMock(return_value=(df,df,h1,h1))
        bot._active_slot_count=lambda:0
        from multi_engine import MultiEngineRouter
        sig=MultiEngineRouter(bot.strat)._signal("long",100,99.5,100.84,"MA_CROSS|V2",0.5,"fixture",df)
        bot.strat.last_engine_status={"strategy_version":"V2","selected":"MA_CROSS","arbitration":"MA_TRIGGER_SMC_CONFIRMED","ema9":100,"score":80,"trigger":"FRESH_EMA_CROSS"}
        bot.strat.generate_entry=lambda *args,**kwargs:sig
        bot.strat.correlation_guard=lambda *args:False
        bot.client.fetch_ticker=AsyncMock(return_value={"last":100})
        bot.client.fetch_balance_usdt=AsyncMock(return_value=10000)
        bot.client.create_order=AsyncMock(return_value=types.SimpleNamespace(avg_price=100,amount=4,fee_cost=0.24))
        bot.tg.send_text=AsyncMock()
        m.core.ema_build_entry_chart=None
        st={}
        stale=df.copy()
        stale.index -= pd.Timedelta(minutes=15)
        bot._entry_frames.return_value=(stale,stale,h1,h1)
        await bot._scan_active_engines(symbol,st)
        assert "STALE_CLOSED_DATA" in bot._view[symbol] and bot.client.create_order.await_count==0
        assert not st
        bot._entry_frames.return_value=(df,df,h1,h1)
        await bot._scan_active_engines(symbol,st)
        assert bot.client.create_order.await_count==1
        assert st["pos"]["strategy_version"]=="V2"
        assert st["pos"]["leverage"]==20
        assert st["pos"]["open_fee"]==0.24 and st["pos"]["accounting_version"]=="V2.1"
        assert bot.client._fee_rate==0.0006
        assert abs(st["pos"]["tp1_price"]-100.61)<1e-9
        assert abs(st["pos"]["tp"]-100.84)<1e-9
        await bot._scan_active_engines(symbol,st)
        assert bot.client.create_order.await_count==1, "duplicate closed candle"
        await bot._scan_active_engines(symbol,{"last_bar": (idx[-1]+pd.Timedelta(minutes=15)).isoformat()})
        assert bot.client.create_order.await_count==1, "older candle replay"
        bot.client.fetch_ticker.return_value={"last":101}
        await bot._scan_active_engines(symbol,{})
        assert bot.client.create_order.await_count==1, "quote chase not blocked"
        pos=st["pos"]
        pos.update(tp1_gross_pnl=1.0,tp1_net_pnl=.85,tp1_fees=.15,tp1_trimmed=2.8,funding_fee=.08)
        done=bot._paper_trade_finalize(symbol,pos,types.SimpleNamespace(realized_pnl=.7,fee_cost=.07,avg_price=100.84),"TP2")
        assert abs(done["net_pnl"]-1.16)<1e-9,done
        assert done["exchange_id"]=="bitget" and done["schema_version"]==3
        assert abs(done["tp1_actual_pct"]-70)<1e-9
        assert abs(done["net_r"]-.58)<1e-9
        assert old in p.read_text()
        report=await bot._build_stats_report()
        assert "EMA HYBRID V2 — PAPER" in report and "ACCOUNT BALANCE" in report
        assert "BY ACCOUNTING VERSION" not in report and "BY ENGINE" in report
        assert "/statsdetail" in report
        report=await bot._build_stats_report(detail=True)
        assert "STATS V5" in report and "BY ACCOUNTING VERSION" in report
        # V2.2 actual scan path: missing/wide spread and net R block, valid PAPER fill.
        bot.strat.strategy_version="V2.2"
        sig22=MultiEngineRouter(bot.strat)._signal("long",100,99.1,101.512,"MA_CROSS|V2.2",0.5,"fixture",df)
        bot.strat.generate_entry=lambda *args,**kwargs:sig22
        bot.strat.last_engine_status={"strategy_version":"V2.2","selected":"MA_CROSS","arbitration":"MA_TRIGGER_SMC_CONFIRMED","ema13":100,"score":90,"trigger":"FRESH_EMA_CROSS","wave":"long|fixture","adx":26,"chop":45}
        bot.client.quantize_amount=AsyncMock(side_effect=lambda symbol,amt:(round(amt,2),round(amt,2)))
        bot.client.fetch_ticker.return_value={"last":100}
        await bot._scan_active_engines(symbol,{})
        assert bot.client.create_order.await_count==1
        bot.client.fetch_ticker.return_value={"last":100,"bid":99.8,"ask":100.2}
        await bot._scan_active_engines(symbol,{})
        assert bot.client.create_order.await_count==1
        bot.client.fetch_ticker.return_value={"last":100,"bid":99.99,"ask":100.01}
        st22={}
        await bot._scan_active_engines(symbol,st22)
        assert bot.client.create_order.await_count==2
        assert st22["pos"]["strategy_version"]=="V2.2"
        assert st22["v22"]["consumed_wave"]=="long|fixture"
        assert st22["pos"]["entry_diagnostics"]["projected_net_rr"]>=1.0
        assert st22["pos"]["mfe_r"]==0 and st22["pos"]["mae_r"]==0
        assert bot._decision_history.latest(symbol)=="PAPER_FILLED"
        await bot._handle_cmd("/diagnostics")
        assert "PAPER_FILLED=1" in bot.tg.send_text.await_args.args[0]
        original=dict(st22["pos"])
        health=bot._position_health_report(symbol,st22["pos"],99.24,4,(df,df,df,df))
        assert health.startswith("🔴") and "POSITION RISK=CRITICAL" in health and "TREND HEALTH=" in health,health
        assert st22["pos"]==original, "monitor mutated position"

        row22=bot._paper_trade_finalize(symbol,st22["pos"],types.SimpleNamespace(realized_pnl=1,fee_cost=.24,avg_price=101.512),"TP2")
        assert row22["strategy_version"]=="V2.2"
        assert "V2.2 DIAGNOSTICS" in await bot._build_stats_report(detail=True)
        # Restart must not let inherited HMA recovery discard the PAPER record.
        st22["pos"].pop("ema_trade_journaled",None)
        bot.state[symbol]=st22
        bot.client._paper_positions={symbol+"||long":{"entry":100,"amount":4,"sl":99.1,"tp":101.512}}
        await bot._reconcile_startup()
        assert bot.state[symbol]["pos"]["strategy_version"]=="V2.2"
        assert bot.state[symbol]["pos"]["open_fee"]==.24
        assert bot.state[symbol]["pos"]["sl"]==99.1
        # Correct a legacy fresh-ATR estimate from the actual persisted account.
        bot.state[symbol]["pos"].update(risk_source="LEGACY_ATR_1_5X_15M",sl=99.3,initial_sl=99.3,risk=.7,tp=101.176)
        await bot._reconcile_startup()
        assert bot.state[symbol]["pos"]["sl"]==99.1
        assert bot.state[symbol]["pos"]["tp"]==101.512
        assert abs(bot.state[symbol]["pos"]["risk"]-.9)<1e-9
        # V3 uses the same protected PAPER execution and records its own event.
        bot.strat.strategy_version="V3.0"
        bot.strat.last_engine_status={"strategy_version":"V3.0","selected":"MA_CROSS","arbitration":"V3_PULLBACK","ema13":100,"score":75,"trigger":"PULLBACK","event":"fixture","regime":"STRONG","roc":.4,"rvol":1.2}
        bot.strat.generate_entry=lambda *args,**kwargs:sig22
        from dataclasses import replace
        sig22=replace(sig22,trigger="MA_CROSS|V3.0|ENGINE_TP2")
        bot.client.fetch_ticker.return_value={"last":100,"bid":99.99,"ask":100.01}
        st30={}
        await bot._scan_active_engines(symbol,st30)
        assert st30["pos"]["strategy_version"]=="V3.0"
        assert st30["v30"]["consumed_event"]=="fixture"
        assert st30["pos"]["entry_diagnostics"]["roc"]==.4
        assert bot.client.create_order.await_count==3
        assert st30["pos"]["leverage"]==20
        assert abs(st30["pos"]["tp1_price"]-101.098)<1e-8
        row30=bot._paper_trade_finalize(symbol,st30["pos"],types.SimpleNamespace(realized_pnl=1,fee_cost=.24,avg_price=101.512),"TP2")
        assert row30["strategy_version"]=="V3.0"
        assert "V3.0 DIAGNOSTICS" in await bot._build_stats_report(detail=True)
        bot.strat.strategy_version="V3.1B"
        bot.strat.last_engine_status.update(strategy_version="V3.1B", arbitration="V31B_PULLBACK", event="fixture31", threshold=55)
        sig22=replace(sig22,trigger="MA_CROSS|V3.1B|ENGINE_TP2")
        st31={}
        await bot._scan_active_engines(symbol,st31)
        assert st31["pos"]["strategy_version"]=="V3.1B"
        assert st31["v31b"]["consumed_event"]=="fixture31"
        assert "v30" not in st31
        assert bot.client.create_order.await_count==4
        assert st31["pos"]["leverage"]==20
        row31=bot._paper_trade_finalize(symbol,st31["pos"],types.SimpleNamespace(realized_pnl=1,fee_cost=.24,avg_price=101.512),"TP2")
        assert row31["strategy_version"]=="V3.1B"
        assert "V3.1B DIAGNOSTICS" in await bot._build_stats_report(detail=True)
        # Compact /stats shows actual amounts, active vs earlier versions, and
        # closed-trade metrics without mutating journal, state, or orders.
        import copy
        bot.state[symbol]=st31
        bot.client.fetch_ticker.return_value={"last":101}
        snapshot=copy.deepcopy(bot.state)
        journal=copy.deepcopy(bot.ema_journal)
        compact=await bot._build_stats_report()
        assert "OPEN POSITIONS (1)" in compact and "BTC LONG" in compact,compact
        assert "V3.1B (active): 1 closes" in compact and "Earlier / other versions:" in compact
        assert "TP2:" in compact and "LAST 5 CLOSES" in compact
        assert "V3.1B DIAGNOSTICS" not in compact and len(compact)<3500,compact
        assert bot.state==snapshot and bot.ema_journal==journal
        bot.tg.send_text.reset_mock()
        await bot._handle_cmd("/stats")
        assert bot.tg.send_text.await_count==1
        assert "ACCOUNT BALANCE" in bot.tg.send_text.await_args.args[0]
        bot.tg.send_text.reset_mock()
        await bot._handle_cmd("/statsdetail")
        assert "V3.1B DIAGNOSTICS" in "\n".join(c.args[0] for c in bot.tg.send_text.await_args_list)
        bot.client.fetch_ticker.side_effect=RuntimeError("mark missing")
        missing=await bot._build_stats_report()
        assert "Now: N/A" in missing and "Current Equity: N/A" in missing,missing
        bot.client.fetch_ticker.side_effect=None
        assert bot.client.create_order.await_count==4
        bot.client.paper=False
        try: await bot._scan_active_engines(symbol,{})
        except RuntimeError: pass
        else: raise AssertionError("non-PAPER scan accepted")
    asyncio.run(scan())
    bot._save_state()
    bot._save_paper_account()
    bot._save_symbol_cooldowns()
    old_journal=p.read_bytes()
    os.environ.update(EMA_PAPER_RESET_ID="fixture_epoch", EMA_PAPER_START_BALANCE="300", MAX_POSITIONS="2")
    fresh=m.Bot()
    assert fresh.cfg.max_positions==2 and fresh.client._paper_balance=={"USDT":300.0}
    assert fresh.client._paper_positions=={} and fresh.ema_journal==[] and fresh.journal==[]
    assert fresh._symbol_cooldowns=={} and fresh._active_slot_count()==0
    assert (Path(state)/"paper_archive"/"fixture_epoch"/p.name).read_bytes()==old_journal
    async def fresh_check():
        await fresh._reconcile_startup()
        report=await fresh._build_stats_report()
        assert "Starting Balance: $300.00" in report and "Wallet: $300.00" in report,report
        assert "OPEN POSITIONS (0)" in report and "Trades: 0 (0W / 0L / 0BE)" in report,report
    asyncio.run(fresh_check())
    fresh.state["pending_test"]={"pending":{"order_id":"one"}}
    assert fresh._active_slot_count()==1
    fresh.state["open_test"]={"pos":{"side":"long"}}
    assert fresh._active_slot_count()==2
    fresh.state.pop("pending_test")
    fresh.state.pop("open_test")
    fresh.client._paper_balance={"USDT":305.0}
    fresh._save_paper_account()
    again=m.Bot()
    assert again.client._paper_balance=={"USDT":305.0}, "restart reset the account again"
    assert (Path(state)/"paper_archive"/"fixture_epoch"/p.name).read_bytes()==old_journal
'''
        env=dict(os.environ, PYTHONPATH="ema_hybrid_bot", EMA_ADV_TP1_LOCK_R="0.15")
        result=subprocess.run([sys.executable,"-c",code],cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+"\n"+result.stderr)


if __name__ == "__main__":
    unittest.main()
