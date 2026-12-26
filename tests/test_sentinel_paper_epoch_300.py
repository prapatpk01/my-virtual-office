"""Regression coverage for one-shot PAPER capital reset and ledger accounting."""
import asyncio
import json
import time
from unittest.mock import AsyncMock, patch

import pytest

import run_strategy_router as router
from trading import sentinel_v51_config as cfg
from trading import signal_state
from trading.bot import TradingBot
from trading.connectors.bitget_conn import BitgetConnector
from trading.risk_manager import RiskManager
from trading.sentinel_log_format import stats
from trading.sentinel_stats import build_paper_snapshot, render_paper_stats
from trading.strategies.sentinel_v52_runtime import SentinelV52PaperStrategy
from test_sentinel_v52_runtime import analyze, fc
from test_sentinel_v51_runtime import SYM, hist
from trading.strategies.sentinel_quant_strategy import TF

RESET = "sentinel-paper-20261226-300"

def test_reset_archives_all_and_is_restart_safe(tmp_path, monkeypatch):
    path = str(tmp_path / "state.json")
    s = signal_state.SignalState(path)
    s.open_paper_position(SYM, "long", 100, 98, "old", amount=2, leverage=20)
    s.lock_strategy(SYM, "old", "long")
    s._fired = [{"ts": int(time.time()*1000), "symbol": SYM}]
    s._outcomes = [{"ts": int(time.time()*1000), "pnl_usd": -12}]
    s._pending = {"legacy": {"ts": int(time.time()*1000)}}
    s._paper_balance = 988
    assert s._save()
    orig = json.loads(open(path).read())
    assert s.reset_paper_account_once(RESET, 300) == "applied"
    archive = json.loads(open(path + ".archive-" + RESET + ".json").read())
    assert archive["state"] == orig
    assert len(archive["state"]["paper_positions"]) == 1
    for f in (path, path + ".bak"):
        saved = json.loads(open(f).read())
        assert saved["paper_balance"] == 300
        assert saved["stats_epoch"]["id"] == RESET
        assert not any(saved[k] for k in ("active", "pending", "fired", "outcomes", "paper_positions"))
    s._paper_balance = 305
    s._outcomes.append({"ts": int(time.time()*1000)+1000, "pnl_usd": 5})
    assert s._save()
    restarted = signal_state.SignalState(path)
    assert restarted.reset_paper_account_once(RESET, 300) == "already_applied"
    assert restarted.paper_balance == 305 and len(restarted._outcomes) == 1
    assert restarted._stats_epoch["peak_cash"] == 305
    assert json.loads(open(path + ".archive-" + RESET + ".json").read()) == archive
    with pytest.raises(RuntimeError, match="different starting balance"):
        restarted.reset_paper_account_once(RESET, 400)

def test_reset_refuses_live_shadow(tmp_path):
    s = signal_state.SignalState(str(tmp_path/"state.json"))
    s.open_paper_position(SYM, "long", 100, 98, "old", paper_mode=False)
    with pytest.raises(RuntimeError, match="LIVE position"):
        s.reset_paper_account_once(RESET, 300)
    assert s._paper_positions

def test_actual_router_and_bitget_paper_fill_restart(tmp_path, monkeypatch):
    async def run():
        monkeypatch.setenv("PAPER_TRADING", "true")
        monkeypatch.setenv("EXCHANGE", "bitget")
        monkeypatch.setenv("MAX_POSITIONS", "2")
        monkeypatch.setenv("MAX_POSITIONS_PER_SYMBOL", "1")
        monkeypatch.setenv("SENTINEL_PAPER_RESET_ID", RESET)
        monkeypatch.setattr(signal_state, "PAPER_START_BALANCE", 300.)
        cfg0 = router._build_config()
        assert cfg0["paper"] and cfg0["max_positions"] == 2
        path = str(tmp_path/"account.json")
        st = SentinelV52PaperStrategy(SYM)
        conn = BitgetConnector(paper=True)
        px = [100.]
        async def ticker(symbol):
            p = px[0]
            return {"last": p, "bid": p-.01, "ask": p+.01}
        conn.fetch_ticker = ticker
        bot = TradingBot(conn, [st], risk_manager=RiskManager(max_open_positions=2), state_file=path)
        await bot._refresh_balance()
        await bot._reconcile_positions()
        assert bot.state.total_balance == 300
        assert (await conn.fetch_balance())[0].total == 300
        snap = await build_paper_snapshot(bot)
        assert snap["starting_balance"] == snap["equity"] == snap["available"] == 300
        assert "Start=$300.00 Cash=$300.00" in stats(cfg.ACTIVE_VERSION, snap)
        assert "$300.00" in render_paper_stats(snap)
        # Use the next closed bar after the reset.
        t = (int(time.time()*1000)//TF+1)*TF
        sig = await analyze(st,t,None,fc(t,"long"))
        with patch("time.time",return_value=(t+30000)/1000):
            await bot._maybe_notify(sig,{},st.name,hist(t,TF))
        assert len(bot.risk.get_positions()) == 1
        p = bot.risk.get_positions()[0]
        pp = next(iter(bot._sig._paper_positions.values()))
        assert pp["init_amount"]*(pp["risk_price"]+2*pp["entry"]*.0006) <= 1.500001
        margin = pp["entry"]*pp["amount"]/20
        await bot._refresh_balance()
        assert (await conn.fetch_balance())[0].free == pytest.approx(300-margin)
        px[0] = pp["tp1"]+.01
        await bot._handle_pos_update(p,st.tick_open_position(px[0]),px[0],st)
        midcash = bot._sig.paper_balance
        assert midcash > 300
        st2 = SentinelV52PaperStrategy(SYM)
        conn2 = BitgetConnector(paper=True)
        conn2.fetch_ticker = ticker
        restored = TradingBot(conn2,[st2],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await restored._reconcile_positions()
        assert restored._sig.paper_balance == midcash
        assert restored.risk._peak_balance == pytest.approx(midcash)
        assert len(restored.risk.get_positions()) == 1
        assert conn2._paper_positions[f"{SYM}|long"]["amount"] == pytest.approx(pp["amount"])
        # Stop after partial and restart under actual hard-stop precheck.
        px[0] = pp["sl"]-.01
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):
            await restored._tick()
        await restored._refresh_balance()
        result = await build_paper_snapshot(restored)
        assert result["momentum_v52_view"]["trades"] == 1
        assert result["prior_strategy_view"]["trades"] == 0
        assert result["open_positions"] == 0
        assert (await conn2.fetch_balance())[0].total == pytest.approx(restored._sig.paper_balance)
        assert result["balance"] == pytest.approx(300+result["net_pnl"],abs=.011)
        assert len(conn2._paper_positions)==0
    asyncio.run(run())

def test_drawdown_blocks_entries_but_keeps_management(tmp_path, monkeypatch):
    from test_sentinel_v51_runtime import FakePaperConnector
    from trading.bot import TradingBot
    async def run():
        monkeypatch.setenv("SENTINEL_PAPER_RESET_ID", RESET)
        monkeypatch.setattr(signal_state,"PAPER_START_BALANCE",300.)
        conn=FakePaperConnector()
        st=SentinelV52PaperStrategy(SYM)
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),state_file=str(tmp_path/"a.json"))
        bot._sig._paper_balance=250.
        bot._sig._save()
        # Avoid startup network. The original scan will run, but the strategy
        # only needs to be called to prove it was not abandoned after halt.
        conn.fetch_ohlcv=AsyncMock(return_value=[])
        await bot._tick()
        assert bot.risk.is_halted
        assert not bot.risk.can_open(SYM,"new")[0]
        assert conn.fetch_ohlcv.called
    asyncio.run(run())
