import asyncio
import os
from types import SimpleNamespace
from unittest.mock import patch,Mock

from test_sentinel_structure_strategy import sample
from trading.strategies.sentinel_structure_strategy import (
    evaluate, plan_risk, make_plan, pending_valid, SentinelStructureStrategy, V3_MODULES, MIN_NET_RR)
from trading.strategies.sentinel_quant_strategy import Bar,TF
from trading.strategies.base import SignalType
from trading.sentinel_log_format import scan
from trading.sentinel_watch import watch_payload,caption,notify_watch,render_watch


def test_adaptive_risk_keeps_fees_and_rejects_uneconomic_quiet_market():
    b=[Bar(0,3640,3641,3639,3640,1)]
    c=dict(side='long',stop=3639,score=.85)
    r=plan_risk(c,b,1,2)
    assert r['sl_atr']<4 and r['reason']=='NET_RR'
    assert make_plan(c,V3_MODULES[0],b,1,2) is None
    # Real structural stop >4*M15 ATR but within H1-scaled cap and fee hurdle.
    b=[Bar(0,100,100.1,99.9,100,1)]
    p=make_plan(dict(side='long',stop=99.35,score=.85),V3_MODULES[0],b,.10,.40)
    assert p and p['net_rr']>=MIN_NET_RR and abs(p['entry']-p['sl'])>.4


def test_pending_expiry_and_invalidation():
    p=dict(side='long',kind='limit',ts=0,entry=100,sl=97,tp1=104.5,tp=106,stop=98)
    assert pending_valid(p,Bar(TF,100,101,99,100,1))
    assert pending_valid(p,Bar(2*TF,100,101,99,100,1))
    assert not pending_valid(p,Bar(3*TF,100,101,99,100,1))
    assert not pending_valid(p,Bar(TF,100,105,99,100,1))
    assert not pending_valid(p,Bar(TF,100,101,97.9,97.9,1))


def test_fast_signal_and_watch_only_when_hold():
    b,h=sample();i=345;b=b[:i+1];h=h[:(i+1)//4]
    now=b[-1].timestamp+TF+2000;st=SentinelStructureStrategy('BTC')
    with patch('trading.strategies.sentinel_structure_strategy.time.time',return_value=now/1000):
        signal=asyncio.run(st.analyze(b,b[-1].close,{'1h':h}))
    assert signal.type==SignalType.BUY and signal.metadata['net_rr']>=MIN_NET_RR
    st.cancel_pending_entry('post-restart warmup suppressed entry')
    assert st.quant_plan is not None and not st._open_position
    with patch('trading.strategies.sentinel_structure_strategy.time.time',return_value=(now+2000)/1000):
        signal=asyncio.run(st.analyze(b,b[-1].close,{'1h':h}))
    assert signal.type==SignalType.BUY
    st.cancel_pending_entry('POSITION_LIMIT')
    assert st.quant_plan is None


def test_staged_signals_preserve_closed_bar_and_fee_gates():
    b,h=sample(); found=set()
    for i in range(120,len(b)-1):
        d,p=evaluate(b[max(0,i-299):i+1],h[:(i+1)//4][-100:])
        if p and p.get('stage_age'):
            assert p['stage_age'] in (1,2)
            assert p['ts']==b[i].timestamp and p['stage_ts']<p['ts'] and p['net_rr']>=MIN_NET_RR
            found.add(p['module'])
        if len(found)==3:break
    assert found and found.issubset(set(V3_MODULES))


def test_one_symbol_log_and_deduplicated_watch_chart():
    q=dict(regime='LONG',veto='WAIT_SETUP',modules={V3_MODULES[0]:'WATCH'},watches={V3_MODULES[0]:dict(side='long',setup='BREAKOUT',missing=['REJECTION'],level=101,stop=99,alertable=True,values={'TL':101,'BBmid':100})},details={V3_MODULES[0]:dict(side='LONG',setup='BREAKOUT',missing=['REJECTION'],passed=4,total=5,values={'GapATR':.5})})
    result=scan('STRUCTURE3.2','BTC/USDT:USDT',101,'02:00 UTC','15M SCAN','HOLD','WAIT_SETUP',q,'NONE')
    assert '\n' not in result and all(v in result for v in ('BB/TL=WATCH','OB/VWAP=WAIT','FIB/VP=WAIT','REJECTION'))
    p=watch_payload(q,'WAIT_SETUP');assert p['status']=='MODULE WATCH'
    assert 'No order placed' in caption('BTC',101,q,p)
    assert watch_payload(q,'SETUP_INVALIDATED') is None
    assert watch_payload(dict(q,regime='SHOCK'),'WAIT_SETUP') is None
    b,h=sample(); photo=render_watch(b[-80:],'BTC',q,p)
    assert photo and os.path.isfile(photo);os.remove(photo)
    st=SimpleNamespace(VERSION='STRUCTURE3.2',symbol='BTC',quant_bar=TF,_latest_15m=b[-80:],_open_position=None)
    tg=Mock(_enabled=True);bot=SimpleNamespace(connector=SimpleNamespace(paper=True),telegram=tg)
    signal=SimpleNamespace(metadata={'quant':q,'hold_reason':'WAIT_SETUP'})
    with patch('trading.sentinel_watch.render_watch',return_value=None):
        notify_watch(bot,st,signal,101);notify_watch(bot,st,signal,101)
        st.quant_bar+=TF; notify_watch(bot,st,signal,101)
        st.quant_bar+=2*TF;notify_watch(bot,st,signal,101)
    assert tg.notify.call_count==2
    veto=watch_payload(dict(q,veto_candidates={'long':dict(module=V3_MODULES[0],score=.8,net_rr=1.3),'short':dict(module=V3_MODULES[1],score=.79,net_rr=1.4)}),'HARD_VETO_WAIT_NEXT_BAR')
    assert veto['status']=='CANDIDATE VETO WAIT' and len(veto['rows'])==2
