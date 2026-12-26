import asyncio,time
from unittest.mock import patch,AsyncMock
import pytest
from trading import sentinel_v51_config as cfg
from trading.strategies.sentinel_v51_runtime import SentinelV51PaperStrategy,validate_execution
from trading.strategies.sentinel_quant_strategy import Bar,TF
from trading.strategies.sentinel_momentum_runner_v5 import HOUR,FOUR,entry_at_open
from trading.strategies.base import SignalType
from trading.risk_manager import RiskManager
from trading.connectors.base import OrderResult,Balance
from trading.sentinel_stats import build_paper_snapshot,render_paper_stats
from trading.signal_state import SignalState
SYM="BTC/USDT:USDT"

class FakePaperConnector:
    paper=True;_futures=True;_hedge_mode=True;_leverage=20;strict_exchange_protection=True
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

def candidate(t,side):
    sign=1 if side=="long" else -1
    return dict(module=cfg.MODULE,side=side,sign=sign,signal_close=100.,level=100-sign*.2,atr=1.,structural_stop=100-sign*1.8,ts=t,quality_profile="rvol_or_adx",rvol=1.2,adx=25.)
def hist(t,tf):
    t=t//tf*tf;return [Bar(t-(100-i)*tf,100,100.5,99.5,100,100) for i in range(100)]
async def signal(st,t,side):
    c=candidate(t,side);b=hist(t,TF);h=hist(t,HOUR);f=hist(t,FOUR)
    with patch("trading.strategies.sentinel_v51_runtime.v51.evaluate",return_value=(dict(reason="CANDIDATE",context=side.upper(),adx=25.,rvol=1.2),c)),patch("time.time",return_value=(t+30_000)/1000):
        sig=await st.analyze(b,100.,{"1h":h,"4h":f})
    return sig,b

@pytest.mark.parametrize("side",["long","short"])
def test_v51_real_paper_pipeline_runner_no_fixed_target_restart(tmp_path,side):
    import run_strategy_router as router
    from trading.bot import TradingBot
    async def run():
        t=int(time.time()*1000)//HOUR*HOUR
        st=SentinelV51PaperStrategy(SYM);conn=FakePaperConnector();path=str(tmp_path/'state.json')
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        sig,b=await signal(st,t,side)
        assert sig.type==(SignalType.BUY if side=="long" else SignalType.SELL)
        assert validate_execution(sig.metadata,side,100,t+30_000)
        assert not validate_execution(sig.metadata,side,100,t+91_000)
        assert not validate_execution(dict(sig.metadata,runner_mode="fixed"),side,100,t+30_000)
        with patch("time.time",return_value=(t+30_000)/1000):await bot._maybe_notify(sig,{},st.name,b)
        key=f"{SYM}||{st.name}:{'L' if side=='long' else 'S'}"
        pp=bot._sig._paper_positions[key];p=bot.risk.get_positions()[0]
        assert pp["module"]==cfg.MODULE and pp["quant_version"]==cfg.VERSION
        assert pp["tp"] is None and p["take_profit"] is None
        sg=1 if side=="long" else -1;e=pp["entry"];risk=pp["risk_price"];qty=pp["amount"]
        assert pp["tp1"]==pytest.approx(e+sg*1.5*risk)
        conn.price=pp["tp1"]+sg*.01
        u=st.tick_open_position(conn.price,key);assert u.action=="partial_tp"
        await bot._handle_pos_update(p,u,conn.price,st)
        assert len(conn.orders)==2 and conn.orders[-1][4]==pytest.approx(pp["tp1"])
        assert pp["amount"]==pytest.approx(qty/2,abs=1e-8) and pp["tp1_hit"]
        assert pp["sl"]==pytest.approx(e+sg*.15*risk)
        # No fixed 2.5R take profit: runner is still alive.
        conn.price=e+sg*3*risk
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):await bot._tick()
        assert bot.risk.get_positions() and len(conn.orders)==2
        # New closed H1 ratchets Chandelier stop in the direction of profit.
        st.quant_stop=pp["sl"];st._trail={"chandelier":{side:e+sg*risk}}
        u=st.tick_open_position(conn.price,key)
        assert u.action=="move_sl" and u.new_sl==pytest.approx(e+sg*risk)
        await bot._handle_pos_update(bot.risk.get_positions()[0],u,conn.price,st)
        assert pp["sl"]==pytest.approx(e+sg*risk)
        restored_st=SentinelV51PaperStrategy(SYM);restored_conn=FakePaperConnector()
        restored=TradingBot(restored_conn,[restored_st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await restored._reconcile_positions()
        assert restored.risk.get_positions()[0]["take_profit"] is None
        assert restored_st._tp1_done and restored_st.quant_stop==pytest.approx(e+sg*risk)
        restored_conn.price=e+sg*.8*risk
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):await restored._tick()
        assert not restored.risk.get_positions()
        snap=await build_paper_snapshot(restored)
        assert snap["momentum_v51_view"]["trades"]==1
        assert "V5.1" in render_paper_stats(snap) and "EMA9/21 + Structure Pullback" not in render_paper_stats(snap)
    asyncio.run(run())

def test_legacy_sol_recovery_exact_levels(tmp_path):
    import run_strategy_router
    from trading.bot import TradingBot
    path=str(tmp_path/'state.json');key=f"SentinelV9({SYM}):L"
    ss=SignalState(path)
    ss.open_paper_position(SYM,'long',61.866429,61.325768,key,tp=63.055882,tp1=62.67742,amount=6.465542,
        leverage=20,module='FIB_TRENDLINE_PROFILE',paper_mode=True,tp1_close_pct=.5,quant_version='STRUCTURE3.2')
    async def run():
        st=SentinelV51PaperStrategy(SYM);bot=TradingBot(FakePaperConnector(),[st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await bot._reconcile_positions()
        pos=bot.risk.get_positions()[0]
        assert pos['stop_loss']==61.325768 and pos['take_profit']==63.055882 and st.quant_tp1==62.67742
        assert st.tick_open_position(62.7).action=='partial_tp'
    asyncio.run(run())
def test_router_guard():
    import run_strategy_router as router
    base=dict(exchange='bitget',futures=True,hedge_mode=True,paper=True,symbols=[SYM],max_positions=4,leverage=20)
    with patch.object(router,'_BASE_BUILD_CONFIG',return_value=dict(base)):
        assert router._build_config()['sentinel_display_version']==cfg.ACTIVE_VERSION
    with patch.object(router,'_BASE_BUILD_CONFIG',return_value=dict(base,paper=False)):
        with pytest.raises(RuntimeError,match='PAPER-only'):router._build_config()
def test_v51_cooldown_and_timeout():
    st=SentinelV51PaperStrategy(SYM);st.attach_existing_position('long',100,98,None)
    st.restore_quant_position(dict(module=cfg.MODULE,ts=1800000000000,risk_price=2,sl=98,tp1=103,tp1_hit=False))
    with patch("time.time",return_value=(1800000000000+cfg.TIME_STOP_MS-1000)/1000):assert st.tick_open_position(100.9).action=='hold'
    with patch("time.time",return_value=(1800000000000+cfg.TIME_STOP_MS)/1000):assert st.tick_open_position(100.9).action=='close'
    st.restore_v51_cooldown([dict(symbol=SYM,strategy=st.name,ts=1800000000000,paper_mode=True)])
    assert st._last_exit_ms==1800000000000 and cfg.COOLDOWN_MS==30*60_000

def test_v51_watch_and_donchian_chart():
    import os
    from trading.sentinel_watch import v51_watch_payload,v51_caption,render_watch
    from trading.chart_renderer import render_entry_chart
    from trading.sentinel_log_format import scan
    t=1800000000000//HOUR*HOUR
    q=dict(reason='QUALITY_WAIT_RVOL_OR_ADX',regime='LONG',side='long',entry=100.,sl=98.,tp1=103.,net_rr_reference=1.6,
      adx=19.,rvol=1.0,channel_high=99.8,channel_low=97.,h1_close=100.,atr=1.)
    p=v51_watch_payload(q,q['reason']);assert p and p['plan']['tp'] is None
    assert 'V5.1' in v51_caption(SYM,100.,q,p) and 'no fixed TP2' in v51_caption(SYM,100.,q,p)
    for path in [render_watch(hist(t,HOUR),SYM,q,p),render_entry_chart(hist(t,HOUR),SYM,'long',100.,sl=98.,tp=None,ma_type='donchian',ema_fast=24,ema_slow=24,lower_panel='structure',tf_label='1h')]:
        assert path and os.path.getsize(path)>1000
        os.remove(path)
    line=scan(cfg.VERSION,SYM,100.,'08:00 UTC','1H SCAN','HOLD',q['reason'],q,'NONE')
    assert 'SENTINEL V5.1' in line and 'Donchian24H' in line and 'RVOL1H' in line


def test_v51_scan_diagnostic_gates_and_distances():
    from trading.sentinel_log_format import scan
    from trading.strategies.sentinel_momentum_runner_v51 import evaluate
    t = 132 * HOUR
    h = [Bar(i*HOUR,100,100.7,99.4,100,500) for i in range(132)]
    f = [Bar(i*FOUR,100,101,99,100,2000) for i in range(33)]
    d, c = evaluate(h, f)
    assert c is None and d['reason'] == 'WAIT_BREAKOUT'
    d['regime'] = d['context']
    line = scan(cfg.VERSION, SYM, 100., '12:00 UTC', '1H SCAN',
                'HOLD', d['reason'], d, 'NONE')
    for item in ['Module=DONCHIAN NO_BREAK', 'EMA20=', 'ToHighATR=', 'ToLowATR=',
                 'ShockTR/ATR H1=', 'Quality=OBSERVE', 'ADX1H=0.00/20(WAIT)',
                 'OR RVOL1H=1.00/1.15(WAIT)', 'NetRR=N/A']:
        assert item in line
    assert '\n' not in line
    assert d['long_gap_atr'] > 0 and d['short_gap_atr'] > 0
    h[-1] = Bar(131*HOUR,100,101.4,99.9,101,1000)
    d, c = evaluate(h, f)
    assert c is not None and d['quality_state'] == 'PASS'
    d['regime'] = d['context']
    line = scan(cfg.VERSION, SYM, 101., '12:00 UTC', 'SIGNAL',
                'BUY', 'V5.1 DONCHIAN MOMENTUM', d, cfg.MODULE)
    assert 'FRESH_BREAK:LONG' in line and 'RVOL1H=2.00/1.15(PASS)' in line
    assert 'ChaseATR=' in line and 'SL=' in line and d['long_gap_atr'] < 0
    assert d['ts'] == t


def test_v51_watch_mock_only_paper_single_alert_per_closed_bar():
    from unittest.mock import Mock
    from types import SimpleNamespace
    from trading.sentinel_watch import notify_watch
    q = dict(regime='LONG',side='long',entry=100.,sl=98.,tp1=103.,
             net_rr_reference=1.6,adx=19.,rvol=1.,channel_high=99.8,
             channel_low=97.,h1_close=100.,atr=1.)
    signal = SimpleNamespace(metadata=dict(quant=q, hold_reason='QUALITY_WAIT_RVOL_OR_ADX'))
    strategy = SimpleNamespace(VERSION=cfg.VERSION,symbol=SYM,quant_bar=HOUR,_open_position=None)
    bot = SimpleNamespace(connector=SimpleNamespace(paper=True),telegram=Mock(_enabled=True))
    with patch('trading.sentinel_watch.render_watch', return_value=None):
        notify_watch(bot,strategy,signal,100.)
        notify_watch(bot,strategy,signal,100.)
        assert bot.telegram.notify.call_count == 1
        assert 'No order placed.' in bot.telegram.notify.call_args.args[0]
        assert bot.telegram.notify_photo.call_count == 0
        strategy.quant_bar += HOUR
        bot.connector.paper = False
        notify_watch(bot,strategy,signal,100.)
        assert bot.telegram.notify.call_count == 1


def test_v51_close_caption_labels_legacy_and_active_using_entry_identity():
    from unittest.mock import Mock
    from types import SimpleNamespace
    import run_strategy_router as router
    notifier=SimpleNamespace(notify=Mock())
    outcome=dict(strategy=f"SentinelV9({SYM}):L",symbol=SYM,side="long",entry=100.,exit=101.,
        pnl_usd=1.02,pnl_r=.29,reason="QUANT_NO_FOLLOW_THROUGH_EXIT",paper_mode=True,
        module="FIB_TRENDLINE_PROFILE",quant_version="STRUCTURE3.2")
    router._sentinel_notify_trade_closed(notifier,SYM,outcome,{})
    text=notifier.notify.call_args.args[0]
    assert "Entry version: V3.2 Structure" in text and "not counted in V5.1" in text
    assert "Symbol re-entry cooldown: 30m" in text
    assert "SentinelV5.1(" not in text
    outcome.update(module=cfg.MODULE,quant_version=cfg.VERSION)
    router._sentinel_notify_trade_closed(notifier,SYM,outcome,{})
    text=notifier.notify.call_args.args[0]
    assert "Entry version: V5.1 Momentum" in text and "V5.1 performance" in text
    assert "SentinelV5.1(" in text


def test_v51_30m_restarts_from_actual_legacy_close_and_rejects_preexpiry_bar(tmp_path):
    """A prior 4h runtime persisted the close time, not a cooldown deadline."""
    import run_strategy_router
    from trading.bot import TradingBot
    SOL = "SOL/USDT:USDT"
    t=1800000000000//HOUR*HOUR
    close_ts=t-30*60_000+15_000  # 15 seconds after the half-hour
    path=str(tmp_path/'legacy.json')
    sig=SignalState(path)
    key=f"SentinelV9({SOL}):L"
    with patch("time.time",return_value=(close_ts-2*HOUR)/1000):
        sig.open_paper_position(SOL,'long',61.866429,61.325768,key,tp=63.055882,
            tp1=62.67742,amount=6.465542,leverage=20,module='FIB_TRENDLINE_PROFILE',
            paper_mode=True,paper_fee_rate=.0006,tp1_close_pct=.5,quant_version='STRUCTURE3.2')
    with patch("time.time",return_value=close_ts/1000):
        sig.record_outcome(SOL,'long',61.866429,62.099,61.325768,63.055882,
            'QUANT_NO_FOLLOW_THROUGH_EXIT',key,paper_mode=True)
    # Non-paper and virtual records and other symbols must not extend SOL.
    sig._outcomes.extend([
        dict(symbol=SOL,strategy=key,ts=t,paper_mode=False),
        dict(symbol=SOL,strategy=key,ts=t,virtual=True,paper_mode=True),
        dict(symbol=SYM,strategy=f"SentinelV9({SYM}):L",ts=t-1000,paper_mode=True),
    ])
    sig._save()

    async def run():
        # Reconciliation before the cooldown expires, exactly at first H1 close.
        st=SentinelV51PaperStrategy(SOL)
        risk=RiskManager(cooldown_hours=3,max_open_positions=2)
        risk._cooldown_until[SYM]=(t+2*HOUR)/1000
        bot=TradingBot(FakePaperConnector(),[st],risk_manager=risk,state_file=path)
        with patch("time.time",return_value=t/1000):
            await bot._reconcile_positions()
        assert st._last_exit_ms==close_ts
        assert risk._cooldown_until[SYM]==(t+2*HOUR)/1000
        assert not bot.risk.get_positions()
        assert len(SignalState(path)._outcomes)==4

        c=candidate(t,'long')
        with patch("trading.strategies.sentinel_v51_runtime.v51.evaluate",return_value=(dict(reason="CANDIDATE",context="LONG"),c)),patch("time.time",return_value=(t+10000)/1000):
            blocked=await st.analyze(hist(t,TF),100.,{"1h":hist(t,HOUR),"4h":hist(t,FOUR)})
        assert blocked.type==SignalType.HOLD
        assert blocked.metadata["hold_reason"]=="POST_EXIT_COOLDOWN"
        assert blocked.metadata["quant"]["cooldown_remaining_min"]==1

        # Restart just after expiry: the 10:00 signal itself preceded expiry
        # by 15 s, so even though its 90 s execution window is open it is invalid.
        fresh=SentinelV51PaperStrategy(SOL)
        with patch("time.time",return_value=(t+30000)/1000):
            fresh.restore_v51_cooldown(SignalState(path)._outcomes)
        expired,_=await signal(fresh,t,'long')
        assert expired.type==SignalType.HOLD and expired.metadata["hold_reason"]=="ENTRY_WINDOW_EXPIRED"

        # Next eligible closed H1 can signal normally; no synthetic entry now.
        new,b=await signal(fresh,t+HOUR,'long')
        assert new.type==SignalType.BUY
        assert validate_execution(new.metadata,'long',100.,t+HOUR+30000,last_exit_ms=close_ts)
        with patch("time.time",return_value=(t+HOUR+30000)/1000):
            await bot._reconcile_positions()
        records=SignalState(path)._outcomes
        assert len(records)==4 and records[0]["pnl_usd"]==1.02
    asyncio.run(run())


def test_exact_30_minute_boundary_and_execution_revalidation(tmp_path):
    from trading.strategies.sentinel_v51_runtime import post_close_eligible
    t=1800000000000//HOUR*HOUR
    last=t-30*60_000
    assert not post_close_eligible(last,t-1)
    assert post_close_eligible(last,t)
    async def run():
        st=SentinelV51PaperStrategy(SYM)
        st.restore_v51_cooldown([dict(symbol=SYM,strategy=st.name,paper_mode=True,ts=last)])
        sig,_=await signal(st,t,'long')
        assert sig.type==SignalType.BUY
        # Quote-time revalidation after actual retained close moves expiry past
        # candidate H1 close; window is otherwise valid.
        assert validate_execution(sig.metadata,'long',100.,t+30000,last_exit_ms=last)
        assert not validate_execution(sig.metadata,'long',100.,t+30000,last_exit_ms=last+1)
        assert not validate_execution(sig.metadata,'long',100.,t+91000,last_exit_ms=last)
        # The actual execution path obtains the latest strategy close timestamp
        # rather than trusting an older queued Signal's metadata.
        import run_strategy_router
        from trading.bot import TradingBot
        conn=FakePaperConnector()
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),
                       state_file=str(tmp_path/'revalidate.json'))
        st.restore_v51_cooldown([dict(symbol=SYM,strategy=st.name,paper_mode=True,ts=last+1)])
        with patch("time.time",return_value=(t+30000)/1000):
            await bot._maybe_notify(sig,{},st.name,hist(t,TF))
        assert not conn.orders
        assert not bot.risk.get_positions()
        assert cfg.TIME_STOP_MS==48*HOUR
    asyncio.run(run())
