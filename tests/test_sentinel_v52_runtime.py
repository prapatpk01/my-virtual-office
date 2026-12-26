import asyncio,time
from unittest.mock import patch,AsyncMock
import pytest
from trading import sentinel_v51_config as cfg
from trading.strategies.sentinel_v52_runtime import SentinelV52PaperStrategy,validate_execution,candidate_choice
from trading.strategies.sentinel_fib_v52 import entry_at_open,evaluate
from trading.strategies.sentinel_quant_strategy import TF
from trading.strategies.sentinel_momentum_runner_v5 import HOUR,FOUR
from trading.strategies.base import SignalType
from trading.risk_manager import RiskManager
from trading.sentinel_stats import build_paper_snapshot,render_paper_stats
from test_sentinel_v51_runtime import SYM,FakePaperConnector,hist,candidate

def fc(t,side):
    sign=1 if side=='long' else -1
    return dict(module=cfg.FIB_MODULE,side=side,sign=sign,signal_close=100.,level=100.,atr=1.,hatr=2.4,structural_stop=100-sign*1.8,ts=t)

async def analyze(st,t,d=None,f=None):
    with patch("trading.strategies.sentinel_v52_runtime.v51.evaluate",return_value=(dict(reason='CANDIDATE' if d else 'WAIT_BREAKOUT',context='LONG',adx=25.,rvol=1.2),d)),patch("trading.strategies.sentinel_v52_runtime.fib.evaluate",return_value=(dict(reason='CANDIDATE' if f else 'WAIT_FIB_EMA200_RETEST',regime='LONG',bars15=600,bars1h=420),f)),patch("time.time",return_value=(t+30000)/1000):
        return await st.analyze(hist(t,TF),100.,{"1h":hist(t,HOUR),"4h":hist(t,FOUR)})

@pytest.mark.parametrize("module,side",[(cfg.MODULE,'long'),(cfg.MODULE,'short'),(cfg.FIB_MODULE,'long'),(cfg.FIB_MODULE,'short')])
def test_full_paper_dual_pipeline_and_recovery(tmp_path,module,side):
    import run_strategy_router as router
    from trading.bot import TradingBot
    async def run():
        t=int(time.time()*1000)//HOUR*HOUR
        if module==cfg.FIB_MODULE:t+=TF
        st=SentinelV52PaperStrategy(SYM);conn=FakePaperConnector();path=str(tmp_path/'state.json')
        bot=TradingBot(conn,[st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        sig=await analyze(st,t,candidate(t,side) if module==cfg.MODULE else None,fc(t,side) if module==cfg.FIB_MODULE else None)
        assert sig.type==(SignalType.BUY if side=='long' else SignalType.SELL)
        assert sig.metadata['selected_strategy']==module and sig.metadata['version']==cfg.ACTIVE_VERSION
        assert validate_execution(sig.metadata,side,100,t+30000)
        assert not validate_execution(sig.metadata,side,100,t+91000)
        assert not validate_execution(dict(sig.metadata,stop_loss=99.99),side,100,t+30000)
        assert not validate_execution(dict(sig.metadata,veto='BLOCK'),side,100,t+30000)
        with patch("time.time",return_value=(t+30000)/1000):
            await bot._maybe_notify(sig,{},st.name,hist(t,TF))
        key=f"{SYM}||{st.name}:{'L' if side=='long' else 'S'}"
        pp=bot._sig._paper_positions[key];p=bot.risk.get_positions()[0]
        assert pp['quant_version']==cfg.ACTIVE_VERSION and pp['module']==module
        assert pp['tp'] is None and p['take_profit'] is None
        assert st.quant_module==module
        sg=1 if side=='long' else -1;e=pp['entry'];risk=pp['risk_price'];qty=pp['amount']
        conn.price=pp['tp1']+sg*.01
        u=st.tick_open_position(conn.price,key);assert u.action=='partial_tp'
        await bot._handle_pos_update(p,u,conn.price,st)
        assert pp['amount']==pytest.approx(qty/2,abs=1e-8)
        assert pp['sl']==pytest.approx(e+sg*.15*risk)
        restored_st=SentinelV52PaperStrategy(SYM);rc=FakePaperConnector()
        rb=TradingBot(rc,[restored_st],risk_manager=RiskManager(max_open_positions=2),state_file=path)
        await rb._reconcile_positions()
        assert rb.risk.get_positions()[0]['take_profit'] is None and restored_st._tp1_done
        assert restored_st.quant_module==module
        rc.price=e+sg*3*risk
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):await rb._tick()
        assert rb.risk.get_positions()
        rc.price=e-sg*.1*risk
        with patch.object(router,"_ORIGINAL_TICK",new=AsyncMock()):await rb._tick()
        assert not rb.risk.get_positions()
        snap=await build_paper_snapshot(rb);view=snap['momentum_v52_view']
        assert view['trades']==1 and view['by_module'][module]['trades']==1
        assert snap['momentum_v51_view']['trades']==0
        text=render_paper_stats(snap)
        assert 'V5.2' in text and 'EMA 10/50/200' in text and 'Donchian Momentum' in text
    asyncio.run(run())

def test_candidate_veto_priority_and_freshness():
    async def run():
        t=1800000000000//HOUR*HOUR
        s=SentinelV52PaperStrategy(SYM)
        sig=await analyze(s,t,candidate(t,'short'),fc(t,'long'))
        assert sig.type==SignalType.HOLD and sig.metadata['hold_reason']=='HARD_VETO_WAIT_NEXT_BAR'
        s=SentinelV52PaperStrategy(SYM)
        same=await analyze(s,t,candidate(t,'long'),fc(t,'long'))
        assert same.metadata['selected_strategy']==cfg.MODULE
        s=SentinelV52PaperStrategy(SYM)
        mid=await analyze(s,t+TF,candidate(t,'long'),None)
        assert mid.type==SignalType.HOLD
        s=SentinelV52PaperStrategy(SYM)
        s._last_exit_ms=t-29*60000
        blocked=await analyze(s,t,None,fc(t,'long'))
        assert blocked.type==SignalType.HOLD
        assert blocked.metadata['hold_reason']=='POST_EXIT_COOLDOWN'
    asyncio.run(run())

def test_fib_cost_and_data_guard():
    c=fc(1800000000000,'long');p,why=entry_at_open(c,100)
    assert p and p['cost_r']<=.20
    c.update(atr=.15,hatr=.4,structural_stop=99.8)
    p,why=entry_at_open(c,100);assert p is None and why in ('NET_RR','COST_R')
    assert evaluate(hist(1800000000000,TF),hist(1800000000000,HOUR))[0]['reason']=='WARMUP'

def test_watch_veto_and_log_are_one_line():
    from trading.sentinel_watch import v52_watch_payload,v52_caption
    from trading.sentinel_log_format import scan
    q=dict(donchian_candidate='short',fib_candidate='long',donchian=dict(reason='CANDIDATE',context='SHORT'),fib=dict(reason='CANDIDATE',regime='LONG'),veto='BLOCK')
    p=v52_watch_payload(q,'HARD_VETO_WAIT_NEXT_BAR')
    assert p and len(p['rows'])==2 and p['plan'] is None
    assert 'No order placed' in v52_caption(SYM,100.,q,p)
    line=scan(cfg.ACTIVE_VERSION,SYM,100.,'12:15 UTC','15M SCAN','HOLD','HARD_VETO_WAIT_NEXT_BAR',q,'NONE')
    assert 'SENTINEL V5.2' in line and 'DONCHIAN=' in line and 'EMA/FIB=' in line and 'VETO=BLOCK' in line and '\n' not in line
