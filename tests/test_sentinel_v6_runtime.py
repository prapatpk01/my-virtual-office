import asyncio,math,time
from types import SimpleNamespace
from unittest.mock import patch,AsyncMock,Mock
import pytest
from trading import sentinel_v6_config as cfg
from trading.strategies.sentinel_v6_runtime import SentinelV6PaperStrategy,fixed_plan,validate_execution
from trading.strategies.sentinel_quant_strategy import Bar,TF
from trading.strategies.base import SignalType
from trading.risk_manager import RiskManager
from trading.connectors.base import OrderResult,Balance
from trading.sentinel_stats import build_paper_snapshot,render_paper_stats
from trading.sentinel_watch import v6_watch_payload,v6_caption,render_watch
from trading.sentinel_log_format import scan
from trading.paper_recovery_audit import prepare_recovery

SYM='BTC/USDT:USDT'
def candidate(t,side='long'):
    s=1 if side=='long' else -1
    return dict(module=cfg.MODULE,side=side,sign=s,signal_close=100.,level=100-s*.1,atr=.4,m15_atr=.4,
                h1_atr=2.,structural_stop=100-s*1.5,ts=t,touch_ts=t-TF,adx=25.,rvol=1.2)
def bars(t):
    b=[Bar(t-100*TF+i*TF,100,100.5,99.5,100,100) for i in range(100)]
    th=t//(4*TF)*(4*TF)
    h=[Bar(th-400*TF+i*4*TF,100,101,99,100,1000) for i in range(100)]
    return b,h

class FakePaperConnector:
    paper=True
    _futures=True
    _hedge_mode=True
    _leverage=20
    strict_exchange_protection=True
    def __init__(self):self.price=100.;self.orders=[]
    async def fetch_balance(self):return [Balance("USDT",1000,0,1000)]
    async def fetch_ticker(self,symbol):return dict(last=self.price,bid=self.price-.01,ask=self.price+.01)
    async def setup_futures(self,symbol):return True
    async def set_position_tpsl(self,*a,**kw):return True
    async def create_order(self,symbol,side,amount,order_type="market",price=None,pos_side=None,strategy_id=None):
        assert self.paper
        p=price if order_type=="limit" else self.price
        self.orders.append((symbol,side,amount,order_type,p,pos_side))
        return OrderResult(str(len(self.orders)),symbol,side,amount,p,amount,"closed")

async def make_signal(st,t,side='long'):
    b,h=bars(t);c=candidate(t,side)
    with patch("trading.strategies.sentinel_v6_runtime.evaluate_closed",return_value=(dict(reason="CANDIDATE",regime=side.upper(),structure="HH_HL" if side=="long" else "LH_LL"),c)),patch("time.time",return_value=(t+30_000)/1000):
        signal=await st.analyze(b,100.,{"1h":h})
    return signal,b

def test_fixed_exact_targets_and_cost_gate_both_directions():
    now=1800000000000
    for side in ('long','short'):
        p,why=fixed_plan(candidate(now,side),100)
        assert why=="PASS";r=p["risk"];s=p["sign"]
        assert p["tp1"]==pytest.approx(100+s*1.22*r)
        assert p["tp"]==pytest.approx(100+s*1.80*r)
        assert p["net_rr"]>=1.15
    c=candidate(now);c.update(h1_atr=.4,structural_stop=99.5)
    p,why=fixed_plan(c,100)
    assert why=="NET_RR" and p["net_rr"]<1.15

def test_signal_stale_and_optimistic_cancel():
    t=1800000000000//TF*TF
    st=SentinelV6PaperStrategy(SYM)
    s,b=asyncio.run(make_signal(st,t))
    assert s.type==SignalType.BUY and s.metadata['version']==cfg.VERSION
    assert validate_execution(s.metadata,'long',100,t+30_000)
    assert not validate_execution(s.metadata,'long',100,t+91_000)
    assert not validate_execution(dict(s.metadata,take_profit=999),'long',100,t+30_000)
    with patch("time.time",return_value=(t+30_000)/1000):
        st.cancel_pending_entry("FRESH_SIDE_QUOTE_UNAVAILABLE")
    assert not st._open_position and st._v6_candidate
    _,h=bars(t)
    with patch("time.time",return_value=(t+91_000)/1000):
        late=asyncio.run(st.analyze(b,100,{"1h":h}))
    assert late.type==SignalType.HOLD and late.metadata["hold_reason"]=="ENTRY_WINDOW_EXPIRED"

def test_prior_position_target_and_new_recovery_no_duplicate():
    st=SentinelV6PaperStrategy(SYM)
    st.attach_existing_position("long",100,98,103.6)
    saved=dict(module=cfg.MODULE,quant_version=cfg.VERSION,ts=int(time.time()*1000),sl=98,tp1=102.44,tp=103.6,
               risk_price=2,tp1_hit=False,tp1_close_pct=.5,entry=100,amount=1,init_amount=1)
    st.restore_quant_position(saved)
    a=st.tick_open_position(102.44)
    assert a.action=="partial_tp" and a.close_pct==.5 and a.new_sl==pytest.approx(100.3)
    assert st.tick_open_position(102.5).action=="hold"
    saved.update(tp1_hit=True,sl=100.3,amount=.5)
    assert not prepare_recovery(saved,st)
    st.restore_quant_position(saved)
    assert st.tick_open_position(103.5).action=="hold" # fixed TP2, no trailing/second TP1
    st.attach_existing_position("long",100,98,104.4)
    st.restore_quant_position(dict(saved,module="BB_TRENDLINE",quant_version="STRUCTURE3.2",tp1=103,tp1_hit=False,sl=98))
    assert st.quant_tp1==103 and st.tick_open_position(103.1).action=="partial_tp"

@pytest.mark.parametrize("side",["long","short"])
def test_real_paper_pipeline_and_jump_through_both_targets(tmp_path,side):
    import run_strategy_router as router
    from trading.bot import TradingBot
    async def run():
        t=int(time.time()*1000)//TF*TF
        st=SentinelV6PaperStrategy(SYM);conn=FakePaperConnector()
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),state_file=str(tmp_path/'state.json'))
        signal,b=await make_signal(st,t,side)
        assert signal.type==(SignalType.BUY if side=="long" else SignalType.SELL)
        with patch("time.time",return_value=(t+30_000)/1000):
            await bot._maybe_notify(signal,{},st.name,b)
        key=f"{SYM}||{st.name}:{'L' if side=='long' else 'S'}"
        pp=bot._sig._paper_positions[key]
        assert pp["module"]==cfg.MODULE and pp["quant_version"]==cfg.VERSION
        assert pp["amount"]>0 and len(conn.orders)==1
        amt=pp["amount"];entry=pp["entry"];risk=pp["risk_price"];sg=1 if side=='long' else -1
        assert pp["tp1"]==pytest.approx(entry+sg*cfg.TP1_R*risk)
        assert pp["tp"]==pytest.approx(entry+sg*cfg.TP2_R*risk)
        # Cross TP2 between scans: book both legs at their own target.
        conn.price=pp["tp"]+sg*.05
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):
            await bot._tick()
        assert len(conn.orders)==3 and conn.orders[1][2]==pytest.approx(amt/2,abs=1e-8)
        assert conn.orders[1][4]==pytest.approx(pp["tp1"]) and conn.orders[2][4]==pytest.approx(pp["tp"])
        assert not bot._sig._paper_positions and not bot.risk.get_positions()
        outcome=bot._sig._outcomes[-1]
        assert outcome["tp1_hit"] and outcome["quant_version"]==cfg.VERSION
        snap=await build_paper_snapshot(bot)
        assert snap["structure_v6_view"]["trades"]==1 and snap["structure_v3_view"]["trades"]==0
        assert "V6.0" in render_paper_stats(snap) and "BB + Trendline" not in render_paper_stats(snap)
    asyncio.run(run())

def test_restart_after_partial_exact_stop(tmp_path):
    import run_strategy_router
    from trading.bot import TradingBot
    async def run():
        t=int(time.time()*1000)//TF*TF
        st=SentinelV6PaperStrategy(SYM);conn=FakePaperConnector();path=str(tmp_path/'state.json')
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        sig,b=await make_signal(st,t)
        with patch("time.time",return_value=(t+30_000)/1000):await bot._maybe_notify(sig,{},st.name,b)
        p=bot.risk.get_positions()[0];key=f"{SYM}||{st.name}:L";saved=bot._sig._paper_positions[key]
        conn.price=saved["tp1"]+.001
        update=st.tick_open_position(conn.price,key)
        await bot._handle_pos_update(p,update,conn.price,st)
        assert bot._sig._paper_positions[key]["tp1_hit"]
        new=SentinelV6PaperStrategy(SYM);restored=TradingBot(FakePaperConnector(),[new],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await restored._reconcile_positions()
        pp=restored._sig._paper_positions[key]
        assert pp["tp1_hit"] and new._tp1_done and pp["sl"]==pytest.approx(pp["entry"]+.15*pp["risk_price"])
        assert new.tick_open_position(pp["tp1"]+.001).action=="hold"
    asyncio.run(run())

def test_v6_watch_chart_and_log(monkeypatch,tmp_path):
    import os
    t=1800000000000//TF*TF
    p,why=fixed_plan(candidate(t),100)
    assert why=="PASS"
    q=dict(regime="LONG",structure="HH_HL",side="long",adx=21,rvol=1.2,preview_plan=p,zone_low=99.5,zone_high=100,micro_level=100,
           ema9_1h=100,ema21_1h=99,ema9_15m=100,ema21_15m=99.5)
    payload=v6_watch_payload(q,"WATCH_MICRO_BOS")
    assert payload and "1.22R" in v6_caption(SYM,100,q,payload) and "No order placed" in v6_caption(SYM,100,q,payload)
    b,h=bars(t);path=render_watch(b,SYM,q,payload)
    assert path and os.path.getsize(path)>1000
    os.remove(path)
    text=scan(cfg.VERSION,SYM,100,"02:00 UTC","15M SCAN","HOLD","WATCH_MICRO_BOS",q,"NONE")
    assert "SENTINEL V6.0" in text and "ADX1H" in text and "BB/TL" not in text and "\n" not in text

def test_router_guard_and_crypto_weekend(monkeypatch):
    import run_strategy_router as router
    from datetime import datetime,timezone
    base=dict(exchange='bitget',futures=True,hedge_mode=True,paper=True,symbols=[SYM],max_positions=4,leverage=20)
    with patch.object(router,'_BASE_BUILD_CONFIG',return_value=dict(base)):
        c=router._build_config()
    assert c["sentinel_display_version"]==cfg.VERSION and c["fx_sleep_commodities_only"] and c["max_positions"]==2
    with patch.object(router,'_BASE_BUILD_CONFIG',return_value=dict(base,paper=False)):
        with pytest.raises(RuntimeError,match="PAPER-only"):router._build_config()
    risk=RiskManager(max_open_positions=2);bot=SimpleNamespace(risk=risk)
    with patch.object(router.run_bot,'_fx_entry_session_status',return_value=dict(entry_allowed=False,reason="weekend",next_transition=datetime.now(timezone.utc))):
        router.run_bot._install_fx_sleep_entry_gate(bot,c)
        assert risk.can_open(SYM)[0]
        assert not risk.can_open('XAU/USDT:USDT')[0]

def test_switch_preserves_existing_v3_position_levels(tmp_path):
    import run_strategy_router
    from trading.bot import TradingBot
    from trading.signal_state import SignalState
    key=f"SentinelV9({SYM}):L";path=str(tmp_path/'existing.json')
    sig=SignalState(path)
    sig.open_paper_position(SYM,'long',61.866429,61.325768,key,tp=63.055882,tp1=62.67742,amount=6.465542,
                            leverage=20,module="FIB_TRENDLINE_PROFILE",paper_mode=True,tp1_close_pct=.5,
                            quant_version="STRUCTURE3.2")
    async def run():
        st=SentinelV6PaperStrategy(SYM);bot=TradingBot(FakePaperConnector(),[st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await bot._reconcile_positions()
        p=bot.risk.get_positions()[0];saved=bot._sig._paper_positions[f"{SYM}||{key}"]
        assert p['stop_loss']==61.325768 and p['take_profit']==63.055882
        assert saved['tp1']==62.67742 and saved['quant_version']=="STRUCTURE3.2" and st.quant_module=="FIB_TRENDLINE_PROFILE"
        assert st.tick_open_position(62.7).action=="partial_tp" # uses old stored TP1
    asyncio.run(run())

@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("peak,expect", [(0.59,"close"),(.60,"hold"),(.90,"hold")])
def test_two_hour_mfe_exit(side,peak,expect):
    st=SentinelV6PaperStrategy(SYM);sg=1 if side=="long" else -1;t=1800000000000
    st.attach_existing_position(side,100,100-sg*2,100+sg*3.6)
    st.restore_quant_position(dict(module=cfg.MODULE,ts=t,sl=100-sg*2,tp1=100+sg*2.44,risk_price=2,tp1_hit=False))
    with patch("time.time",return_value=(t+cfg.TIME_STOP_MS-1000)/1000):
        assert st.tick_open_position(100+sg*2*peak).action=="hold"
        assert st.tick_open_position(100-sg*.1).action=="hold"
    with patch("time.time",return_value=(t+cfg.TIME_STOP_MS)/1000):
        u=st.tick_open_position(100-sg*.1)
        assert u.action==expect
        if expect=="close":assert u.close_pct==1 and "QUANT_NO_FOLLOW_THROUGH_EXIT" in u.reason

def test_cooldown_blocks_setup_and_restores_per_symbol():
    t=1800000000000//TF*TF
    st=SentinelV6PaperStrategy(SYM);other=SentinelV6PaperStrategy("SOL/USDT:USDT")
    outcome=dict(symbol=SYM,strategy=st.name,ts=t,paper_mode=True)
    st.restore_v6_cooldown([outcome]);other.restore_v6_cooldown([outcome])
    b,h=bars(t+TF)
    with patch("time.time",return_value=(t+TF+30_000)/1000),patch("trading.strategies.sentinel_v6_runtime.evaluate_closed") as evaluate:
        sig=asyncio.run(st.analyze(b,100,{"1h":h}))
        assert sig.metadata["hold_reason"]=="POST_EXIT_COOLDOWN"
        assert sig.metadata["quant"]["cooldown_remaining_min"]==15
        evaluate.assert_not_called()
    sig,_=asyncio.run(make_signal(other,t+TF))
    assert sig.type==SignalType.BUY
    sig,_=asyncio.run(make_signal(st,t+2*TF))
    assert sig.type==SignalType.BUY
    with patch("time.time",return_value=(t+2*TF+60_000)/1000):
        st.record_closed_trade(100,"stop_loss",0)
    assert st._v6_last_exit_ms==t+2*TF+60_000

def test_mfe_persists_restart_and_time_exit_records_cooldown(tmp_path):
    import run_strategy_router as router
    from trading.bot import TradingBot
    async def run():
        t=int(time.time()*1000)//TF*TF
        st=SentinelV6PaperStrategy(SYM);conn=FakePaperConnector();path=str(tmp_path/'state.json')
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        sig,b=await make_signal(st,t)
        with patch("time.time",return_value=(t+30_000)/1000):await bot._maybe_notify(sig,{},st.name,b)
        key=f"{SYM}||{st.name}:L";saved=bot._sig._paper_positions[key]
        entry=saved["entry"];risk=saved["risk_price"];opened=saved["ts"]
        conn.price=entry+.7*risk
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):await bot._tick()
        assert saved["v6_peak_r"]==pytest.approx(.7)
        new=SentinelV6PaperStrategy(SYM);restored=TradingBot(FakePaperConnector(),[new],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await restored._reconcile_positions()
        assert new._v6_peak_r==pytest.approx(.7)
        with patch("time.time",return_value=(opened+cfg.TIME_STOP_MS)/1000):
            assert new.tick_open_position(entry).action=="hold"
        # Independent test state: position never made 0.6R by the deadline.
        new._v6_peak_r=.3
        with patch("time.time",return_value=(opened+cfg.TIME_STOP_MS)/1000):
            u=new.tick_open_position(entry+.1*risk)
            assert u.action=="close"
            restored.connector.price=entry+.1*risk
            await restored._handle_pos_update(restored.risk.get_positions()[0],u,restored.connector.price,new)
        assert not restored.risk.get_positions()
        outcome=restored._sig._outcomes[-1]
        assert "QUANT_NO_FOLLOW_THROUGH_EXIT" in outcome["reason"]
        assert new._v6_last_exit_ms==opened+cfg.TIME_STOP_MS
        restarted=SentinelV6PaperStrategy(SYM)
        restarted.restore_v6_cooldown(restored._sig._outcomes)
        assert restarted._v6_last_exit_ms==new._v6_last_exit_ms
    asyncio.run(run())
