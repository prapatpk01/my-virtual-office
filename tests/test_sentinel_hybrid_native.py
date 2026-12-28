"""Mocked PAPER-native lifecycle, never a venue order."""
import asyncio,time
from unittest.mock import patch,AsyncMock
import pytest
from trading import sentinel_v51_config as cfg
from trading.strategies.sentinel_v53_runtime import SentinelV53PaperStrategy,candidate_choice,hybrid_entry,M5
from trading.strategies.sentinel_v52_runtime import validate_execution
from trading.strategies.sentinel_quant_strategy import TF
from trading.strategies.sentinel_momentum_runner_v5 import HOUR,FOUR
from trading.strategies.base import SignalType
from trading.risk_manager import RiskManager
from trading.sentinel_stats import build_paper_snapshot,render_paper_stats
from test_sentinel_v51_runtime import SYM,FakePaperConnector,hist,candidate

def rc(t,side):
    sg=1 if side=="long" else -1
    c=dict(side=sg,sl=100-sg*2.,signal=100.,atr=1.,mode="TREND",room=110. if sg==1 else 90.)
    return dict(module=cfg.HYBRID_MODULE,symbol=SYM,side=side,sign=sg,signal_close=100.,atr=1.,ts=t,hybrid=c)

async def analyze(st,t,c,d=None):
    with patch("trading.strategies.sentinel_v53_runtime.v51.evaluate",return_value=(dict(reason="CANDIDATE" if d else "WAIT_BREAKOUT",context="LONG"),d)),patch("trading.strategies.sentinel_v53_runtime.fib.evaluate",return_value=(dict(reason="WAIT_SETUP"),None)),patch("trading.strategies.sentinel_v53_runtime.hunter_diagnose",return_value=(dict(reason="WAIT_SETUP"),None)),patch("trading.strategies.sentinel_v53_runtime.hybrid_diagnose",return_value=(dict(reason="CANDIDATE",regime="TREND",adx=26),c)),patch("time.time",return_value=(t+30000)/1000):
        return await st.analyze(hist(t,TF),100.,{"1h":hist(t,HOUR),"4h":hist(t,FOUR),"5m":hist(t,M5)})

@pytest.mark.parametrize("side",["long","short"])
def test_hybrid_native_paper_lifecycle(tmp_path,side):
    import run_strategy_router as router
    from trading.bot import TradingBot
    async def run():
        t=int(time.time()*1000)//HOUR*HOUR
        c=rc(t,side);st=SentinelV53PaperStrategy(SYM);conn=FakePaperConnector();path=str(tmp_path/"state.json")
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        sig=await analyze(st,t,c)
        assert sig.type==(SignalType.BUY if side=="long" else SignalType.SELL)
        meta=sig.metadata;sg=1 if side=="long" else -1
        assert meta["selected_strategy"]==cfg.HYBRID_MODULE and meta["tp1_price"] is None and meta["tp1_close_pct"]==0
        assert validate_execution(meta,side,100,t+30000)
        assert not validate_execution(meta,side,100,t+91000)
        assert not validate_execution(dict(meta,runner_mode="chandelier"),side,100,t+30000)
        assert not validate_execution(dict(meta,stop_loss=99.9),side,100,t+30000)
        assert not validate_execution(dict(meta,tp1_price=101),side,100,t+30000)
        assert not validate_execution(meta,side,100,t+30000,last_exit_ms=t-60000)
        with patch("time.time",return_value=(t+30000)/1000):
            await bot._maybe_notify(sig,{},st.name,hist(t,TF))
        key=f"{SYM}||{st.name}:{'L' if side=='long' else 'S'}"
        pp=bot._sig._paper_positions[key];p=bot.risk.get_positions()[0]
        assert pp["module"]==cfg.HYBRID_MODULE and pp["tp1"] is None
        assert pp["tp"]==pytest.approx(p["take_profit"])
        assert pp["tp"]==pytest.approx(pp["entry"]+sg*1.50*pp["risk_price"])
        assert pp["amount"]*(pp["risk_price"]+.0016*pp["entry"])<=1.5+1e-7
        assert st.quant_module==cfg.HYBRID_MODULE
        with patch("time.time",return_value=(st.quant_opened+cfg.HYBRID_TIME_STOP_MS-1)/1000):
            assert st.tick_open_position(pp["entry"]).action=="hold"
        with patch("time.time",return_value=(st.quant_opened+cfg.HYBRID_TIME_STOP_MS+1000)/1000):
            assert st.tick_open_position(pp["entry"]).action=="close"
        restored=SentinelV53PaperStrategy(SYM);rc_conn=FakePaperConnector()
        rb=TradingBot(rc_conn,[restored],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await rb._reconcile_positions()
        rp=rb.risk.get_positions()[0]
        assert restored.quant_module==cfg.HYBRID_MODULE and rp["take_profit"]==pytest.approx(pp["tp"])
        rc_conn.price=pp["tp"]+sg*.01
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):await rb._tick()
        assert not rb.risk.get_positions() and len(rc_conn.orders)==1
        snap=await build_paper_snapshot(rb)
        assert snap["momentum_v53_view"]["by_module"][cfg.HYBRID_MODULE]["trades"]==1
        assert "Hybrid Regime V1.1" in render_paper_stats(snap)
    asyncio.run(run())

def test_hybrid_veto_priority_reprice():
    t=1800000000000//HOUR*HOUR
    d=candidate(t,"long");h=rc(t,"long")
    assert candidate_choice(d,None,None,h)[0]["module"]==cfg.MODULE
    assert candidate_choice(d,None,None,rc(t,"short"))[1]=="HARD_VETO_WAIT_NEXT_BAR"
    assert candidate_choice(None,None,None,h)[0]["module"]==cfg.HYBRID_MODULE
    assert hybrid_entry(h,100)[0] and not hybrid_entry(h,101)[0]
    assert not hybrid_entry(dict(h,hybrid=dict(h["hybrid"],sl=99.9)),100)[0]
    assert not hybrid_entry(dict(h,hybrid=dict(h["hybrid"],mode="RANGE",room=102)),100)[0]

def test_native_waits_for_m15():
    async def run():
        t=1800000000000//HOUR*HOUR
        st=SentinelV53PaperStrategy(SYM)
        sig=await analyze(st,t+M5,rc(t,"long"))
        assert sig.type==SignalType.HOLD
    asyncio.run(run())

def test_hybrid_entry_chart_and_scan():
    import os
    from trading.sentinel_watch import render_watch
    from trading.sentinel_log_format import scan
    t=1800000000000//HOUR*HOUR
    values=dict(reason="CANDIDATE",regime="TREND",adx=25.2,zone_low=98.,zone_high=100.,cost_r=.08,cost_cap=.20)
    q=dict(hybrid=values,hybrid_candidate="long",selected_module=cfg.HYBRID_MODULE,veto="PASS")
    p=dict(status="ENTRY SIGNAL",version=cfg.TRI_VERSION,rows=[dict(module=cfg.HYBRID_MODULE,side="long",values=values)],plan=dict(entry=100,sl=98,tp1=None,tp=103))
    path=render_watch(hist(t,TF),SYM,q,p)
    assert path and os.path.getsize(path)>1000
    os.unlink(path)
    out=scan(cfg.TRI_VERSION,SYM,100.,'12:15 UTC','5M SCAN','BUY','LIMIT_ARMED',q,cfg.HYBRID_MODULE)
    assert "HYBRID V1.1=CANDIDATE" in out and "Hybrid TP=1.50R" in out
