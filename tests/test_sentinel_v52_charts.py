import os
import math
import pytest
import pandas as pd
from trading import sentinel_v51_config as cfg
from trading.chart_renderer import _to_dataframe
from trading.sentinel_log_format import format_price, scan
from trading.sentinel_watch import technical_series, v52_caption, v52_watch_payload, render_watch
from trading.strategies.sentinel_quant_strategy import Bar
from trading.strategies.sentinel_fib_v52 import frame, atr_features, TF


def make_bars(n=310, tf=TF):
    bars=[]
    for i in range(n):
        p=49000+2*i+220*math.sin(i/12)
        bars.append(Bar(1795737600000+i*tf,p,p+40,p-40,p+10*math.sin(i),100+i))
    return bars


def test_fixed_price_and_watch_caption():
    assert format_price(49320.12)=='49,320.12'
    assert format_price(0.00000012345)=='0.0000001235'
    assert format_price(None)=='N/A'
    f=dict(regime='LONG',reason='WAIT_EMA10_RECLAIM',retest=True,reclaim=False,
           ema10=49060.23,ema50=49230.1,ema200=49030.12,fib_low=48970.2,fib_high=49040.1)
    q=dict(fib=f)
    p=v52_watch_payload(q,'WAIT_SETUP')
    t=v52_caption('BTC/USDT:USDT',49320.12,q,p)
    assert '49,320.12' in t and '49,060.23' in t and '48,970.2' in t
    assert 'WAIT EMA10 RECLAIM' in t and 'EMA/FIB LONG' in t
    assert 'Retest: PASS' in t and 'reclaim: WAIT' in t
    assert 'e+04' not in t and 'No order placed' in t
    log=scan(cfg.ACTIVE_VERSION,'BTC/USDT:USDT',49320.12,'12:15 UTC','15M SCAN','HOLD','WAIT_SETUP',q,'NONE')
    assert 'Px=49,320.12' in log


def test_technical_indicators_match_strategy():
    bars=make_bars()
    df=_to_dataframe(bars)
    fib=atr_features(frame(bars,TF))
    overlays=technical_series(df,cfg.FIB_MODULE,'15M')
    for period in (10,50,200):
        actual=overlays[f'EMA{period}']
        assert actual.iloc[-1]==pytest.approx(fib[f'e{period}'].iloc[-1])
        assert actual.iloc[-80]==pytest.approx(fib[f'e{period}'].iloc[-80])
        assert technical_series(df.iloc[:-1],cfg.FIB_MODULE,'15M')[f'EMA{period}'].iloc[-1]==pytest.approx(actual.iloc[-2])
    channel=technical_series(df,cfg.MODULE,'1H')
    assert channel['Donchian 24H high'].iloc[-1]==max(b.high for b in bars[-25:-1])
    assert channel['Donchian 24H low'].iloc[-1]==min(b.low for b in bars[-25:-1])
    assert technical_series(df,cfg.MODULE,'15M')=={}


@pytest.mark.parametrize('module,tf',[(cfg.FIB_MODULE,TF),(cfg.MODULE,3600000)])
@pytest.mark.parametrize('status', ['MODULE WATCH','ENTRY SIGNAL'])
def test_v52_chart_renders(module,tf,status):
    bars=make_bars(tf=tf)
    p=dict(version=cfg.ACTIVE_VERSION,status=status,
        rows=[dict(module=module,side='long',values=dict(fib_low=49300,fib_high=49400,level=49500))],
        plan=dict(entry=49600,sl=49300,tp1=50050,tp=None) if status=='ENTRY SIGNAL' else None)
    path=render_watch(bars,'BTC/USDT:USDT',{},p)
    assert path and os.path.getsize(path)>10000
    os.unlink(path)
