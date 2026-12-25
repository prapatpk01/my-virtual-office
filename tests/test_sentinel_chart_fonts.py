import logging
import os
from trading.strategies.sentinel_quant_strategy import Bar
from trading.sentinel_watch import render_watch
from trading.chart_renderer import render_entry_chart

def test_watch_and_entry_render_without_semibold_warning(caplog,tmp_path):
    bars=[Bar(1795737600000+i*900000,100+i*.1,101+i*.1,99+i*.1,100.5+i*.1,1000+i) for i in range(80)]
    q={'regime':'LONG','details':{}}
    p={'status':'MODULE WATCH','rows':[{'module':'BB_TRENDLINE','side':'long','values':{'BBmid':104.0,'BBupper':108.0,'BBlower':100.0}}]}
    with caplog.at_level(logging.WARNING,logger='matplotlib.font_manager'):
        path=render_watch(bars,'SOL/USDT:USDT',q,p)
        assert path and os.path.getsize(path)>1000
        os.unlink(path)
        chart=render_entry_chart(bars,'SOL/USDT:USDT','long',108,105,114,strategy='Sentinel',lower_panel='structure',out_dir=str(tmp_path))
        assert chart and os.path.getsize(chart)>1000
    assert not [x for x in caplog.records if 'font_manager' in x.name and 'semibold' in x.getMessage()]
