import asyncio,time,math
from unittest.mock import patch,AsyncMock
import pytest
from trading import sentinel_v51_config as cfg
from trading.strategies.sentinel_v53_runtime import SentinelV53PaperStrategy,candidate_choice,hunter_entry,validate_hunter_execution,HSET,HRISK,M5
from trading.strategies.sentinel_v52_runtime import validate_execution
from trading.strategies.sentinel_quant_strategy import TF
from trading.strategies.sentinel_momentum_runner_v5 import HOUR,FOUR
from trading.strategies.base import SignalType
from trading.risk_manager import RiskManager
from trading.sentinel_stats import build_paper_snapshot,render_paper_stats
from test_sentinel_v51_runtime import SYM,FakePaperConnector,hist,candidate
from test_sentinel_v52_runtime import fc

def hc(t,side):
    sg=1 if side=="long" else -1
    p=dict(mode="OFFLINE_RESEARCH_ONLY",side=side.upper(),asof=t//1000,entry=100.,extreme=100-sg*1.0,atr=1.,
           setup_id=f"{side.upper()}:{t//1000-1800}",shock=False,quality={"adx":25.,"chop":45.,"rvol":1.5,"score":3},
           opposing=[],h1major=[],h4major=[],zone="FVG",zone_bounds=(98.,102.),fib=(99.5,100.5),h1=side.upper(),m15=side.upper(),h4="NEUTRAL",trigger="RETEST_CLOSE")
    return dict(module=cfg.HUNTER_MODULE,symbol=SYM,side=side,sign=sg,signal_close=100.,atr=1.,ts=t,hunter=p)

async def analyze(st,t,d=None,f=None,h=None,has5=True,offset=30000):
    with patch("trading.strategies.sentinel_v53_runtime.v51.evaluate",return_value=(dict(reason="CANDIDATE" if d else "WAIT_BREAKOUT",context="LONG",adx=25.,rvol=1.2),d)),patch("trading.strategies.sentinel_v53_runtime.fib.evaluate",return_value=(dict(reason="CANDIDATE" if f else "WAIT_SETUP",regime="LONG"),f)),patch("trading.strategies.sentinel_v53_runtime.hunter_diagnose",return_value=(dict(reason="CANDIDATE" if h else "WAIT_SETUP",regime=h["side"].upper() if h else "NEUTRAL"),h)),patch("time.time",return_value=(t+offset)/1000):
        return await st.analyze(hist(t,TF),100.,{"1h":hist(t,HOUR),"4h":hist(t,FOUR),"5m":hist(t,M5) if has5 else []})

@pytest.mark.parametrize("side",["long","short"])
def test_hunter_actual_paper_lifecycle_restart_and_single_target(tmp_path,side):
    import run_strategy_router as router
    from trading.bot import TradingBot
    async def run():
        t=int(time.time()*1000)//HOUR*HOUR+M5
        c=hc(t,side);st=SentinelV53PaperStrategy(SYM);conn=FakePaperConnector();path=str(tmp_path/"state.json")
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        sig=await analyze(st,t,h=c)
        assert sig.type==(SignalType.BUY if side=="long" else SignalType.SELL)
        meta=sig.metadata
        assert meta["version"]==cfg.TRI_VERSION and meta["selected_strategy"]==cfg.HUNTER_MODULE
        assert meta["tp1_price"] is None and meta["tp1_close_pct"]==0
        assert validate_execution(meta,side,100,t+30000)
        assert not validate_execution(meta,side,100,t+91000)
        assert not validate_execution(dict(meta,stop_loss=99.9),side,100,t+30000)
        assert not validate_execution(dict(meta,runner_mode="chandelier"),side,100,t+30000)
        assert not validate_execution(dict(meta,tp1_price=101),side,100,t+30000)
        assert not validate_execution(meta,side,101,t+30000)
        with patch("time.time",return_value=(t+30000)/1000):await bot._maybe_notify(sig,{},st.name,hist(t,TF))
        key=f"{SYM}||{st.name}:{'L' if side=='long' else 'S'}"
        pp=bot._sig._paper_positions[key];p=bot.risk.get_positions()[0]
        assert pp["module"]==cfg.HUNTER_MODULE and pp["quant_version"]==cfg.TRI_VERSION and pp["tp1"] is None
        assert pp["tp"]==pytest.approx(p["take_profit"])
        assert pp["tp"]==pytest.approx(pp["entry"]+(1 if side=="long" else -1)*1.35*pp["risk_price"])
        assert pp["amount"]*(pp["risk_price"]+.0006*(pp["entry"]+pp["sl"])+.0006*pp["entry"])<=bot._sig.paper_balance*.0025+1e-7
        assert st.quant_module==cfg.HUNTER_MODULE
        conn.price=pp["entry"]+(1 if side=="long" else -1)*.9*pp["risk_price"]
        assert st.tick_open_position(conn.price).action=="hold"
        persisted=(pp["entry"],pp["sl"],pp["tp"],pp["amount"],bot._sig.paper_balance)
        restored_st=SentinelV53PaperStrategy(SYM);rc=FakePaperConnector()
        rb=TradingBot(rc,[restored_st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await rb._reconcile_positions()
        rp=rb.risk.get_positions()[0]
        assert (rp["entry"],rp["stop_loss"],rp["take_profit"],rp["amount"],rb._sig.paper_balance)==pytest.approx(persisted)
        assert restored_st.quant_module==cfg.HUNTER_MODULE and restored_st.tick_open_position(pp["tp"]).action=="hold"
        rc.price=pp["tp"]+(1 if side=="long" else -1)*.01
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):await rb._tick()
        assert not rb.risk.get_positions() and len(rc.orders)==1
        snap=await build_paper_snapshot(rb)
        assert snap["momentum_v53_view"]["trades"]==1 and snap["momentum_v53_view"]["by_module"][cfg.HUNTER_MODULE]["trades"]==1
        assert snap["momentum_v52_view"]["trades"]==0
        assert "V5.3" in render_paper_stats(snap) and "SMC Reversal Hunter" in render_paper_stats(snap)
    asyncio.run(run())

@pytest.mark.parametrize("module",[cfg.MODULE,cfg.FIB_MODULE])
def test_native_v53_runner_and_v52_recovery(tmp_path,module):
    import run_strategy_router
    from trading.bot import TradingBot
    from trading.signal_state import SignalState
    async def run():
        t=int(time.time()*1000)//HOUR*HOUR
        s=SentinelV53PaperStrategy(SYM);sig=await analyze(s,t,d=candidate(t,"long") if module==cfg.MODULE else None,f=fc(t,"long") if module==cfg.FIB_MODULE else None)
        assert sig.metadata["selected_strategy"]==module and sig.metadata["version"]==cfg.TRI_VERSION
        assert validate_execution(sig.metadata,"long",100,t+30000)
        assert sig.metadata["runner_mode"]=="chandelier" and sig.metadata["tp1_close_pct"]==.5
        path=str(tmp_path/"old.json");key=f"{s.name}:L";state=SignalState(path)
        state.open_paper_position(SYM,"long",100,97,strategy=key,tp=None,tp1=104.5,amount=.5,leverage=20,module=module,quant_version=cfg.ACTIVE_VERSION,tp1_close_pct=.5)
        r=SentinelV53PaperStrategy(SYM);bot=TradingBot(FakePaperConnector(),[r],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await bot._reconcile_positions()
        p=bot.risk.get_positions()[0]
        assert p["take_profit"] is None and p["stop_loss"]==97 and r.quant_module==module
        assert r.tick_open_position(104.6).action=="partial_tp"
        assert bot._sig._paper_positions[f"{SYM}||{key}"]["quant_version"]==cfg.ACTIVE_VERSION
    asyncio.run(run())

def test_tri_veto_priority_stale_and_cooldown():
    async def run():
        t=1800000000000//HOUR*HOUR
        d,f,h=candidate(t,"long"),fc(t,"long"),hc(t,"long")
        assert candidate_choice(d,f,h)[0]["module"]==cfg.MODULE
        assert candidate_choice(None,f,h)[0]["module"]==cfg.FIB_MODULE
        assert candidate_choice(None,None,h)[0]["module"]==cfg.HUNTER_MODULE
        assert candidate_choice(d,f,hc(t,"short"))[1]=="HARD_VETO_WAIT_NEXT_BAR"
        st=SentinelV53PaperStrategy(SYM)
        assert (await analyze(st,t,d=d,h=hc(t,"short"))).metadata["hold_reason"]=="HARD_VETO_WAIT_NEXT_BAR"
        st=SentinelV53PaperStrategy(SYM)
        assert (await analyze(st,t,d=d,h=h,has5=False)).metadata["hold_reason"]=="STALE_OR_MISSING_M5_MTF"
        st=SentinelV53PaperStrategy(SYM)
        assert (await analyze(st,t+M5,d=d,f=f,h=hc(t+M5,"long"))).metadata["selected_strategy"]==cfg.HUNTER_MODULE
        st=SentinelV53PaperStrategy(SYM);st._last_exit_ms=t-29*60000
        assert (await analyze(st,t,h=h)).metadata["hold_reason"]=="POST_EXIT_COOLDOWN"
    asyncio.run(run())

def test_hunter_price_guard_and_paper_config():
    import run_strategy_router as router
    from trading.sentinel_logic import render_logic
    from test_sentinel_logic import config
    t=1800000000000//M5*M5;c=hc(t,"long")
    assert hunter_entry(c,100)[0]
    assert not hunter_entry(c,102)[0]
    c["hunter"]["opposing"]=[(101,102)];c["hunter"]["h4major"]=[(101,102)]
    assert hunter_entry(c,100)[0] is None
    txt=render_logic(config(sentinel_display_version=cfg.TRI_VERSION))
    assert "V5.3" in txt and "SMC REVERSAL HUNTER" in txt and "1.35R" in txt and len(txt)<4096
    base=dict(exchange="bitget",futures=True,hedge_mode=True,paper=False,symbols=[SYM],max_positions=4,leverage=20)
    with patch.object(router,"_BASE_BUILD_CONFIG",return_value=base):
        with pytest.raises(RuntimeError):router._build_config()

def test_hunter_watch_chart_and_combined_log(tmp_path):
    import os
    from trading.sentinel_watch import v53_watch_payload,v52_caption,render_watch
    from trading.sentinel_log_format import scan
    t=1800000000000//M5*M5
    h=dict(reason="CANDIDATE",regime="LONG",zone="FVG",sweep=98.5,fib_low=99.2,fib_high=99.8,zone_low=98.8,zone_high=100.,h1="LONG",m15="NEUTRAL",cost_r=.12,bars5=300,bars4h=160)
    q=dict(donchian_candidate="short",hunter_candidate="long",donchian=dict(reason="CANDIDATE",context="SHORT"),fib=dict(reason="WAIT_SETUP"),hunter=h,veto="BLOCK")
    p=v53_watch_payload(q,"HARD_VETO_WAIT_NEXT_BAR")
    assert len(p["rows"])==2 and p["plan"] is None and p["version"]==cfg.TRI_VERSION
    assert "V5.3" in v52_caption(SYM,100.,q,p) and "No order placed" in v52_caption(SYM,100.,q,p)
    path=render_watch(hist(t,M5),SYM,q,p)
    assert path and os.path.getsize(path)>1000
    os.unlink(path)
    p=dict(status="ENTRY SIGNAL",version=cfg.TRI_VERSION,rows=[dict(module=cfg.HUNTER_MODULE,side="long",values=h)],plan=dict(entry=100,sl=97,tp1=None,tp=104.05))
    path=render_watch(hist(t,M5),SYM,q,p)
    assert path and os.path.getsize(path)>1000
    os.unlink(path)
    log=scan(cfg.TRI_VERSION,SYM,100.,'12:15 UTC','5M SCAN','HOLD','HARD_VETO_WAIT_NEXT_BAR',q,'NONE')
    assert all(x in log for x in ('V5.3','DONCHIAN=','EMA/FIB=','SMC HUNTER=','VETO=BLOCK')) and '\n' not in log
