from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import ast
import logging
import os
from datetime import datetime, timezone

from trading import aegis, aegis_v22, aegis_alert_chart as alerts
from trading.adaptive_trading_bot import Position
from trading.adaptive_simple_v93_bot import STYLE
from test_aegis_v22 import bars


def pos(style=STYLE):
    return Position(direction="LONG",entry=100,sl=98,initial_sl=97,tp=105,tp1=102,tp2=105,
                    size=1,initial_size=2,strategy="test",trigger="test",opened_at=1799900000,
                    actual_entry_price=100.01,style=style,tp1_hit=True)


def test_dedup_is_position_scoped_and_flat_never_notifies():
    assert alerts.alert_transition(None,None,"CRITICAL")== (False,None)
    assert alerts.alert_transition(None,"a","NORMAL")== (False,("a","NORMAL"))
    assert alerts.alert_transition(None,"a","ELEVATED")== (True,("a","ELEVATED"))
    assert alerts.alert_transition(("a","ELEVATED"),"a","ELEVATED")== (False,("a","ELEVATED"))
    assert alerts.alert_transition(("a","ELEVATED"),"a","NORMAL")== (True,("a","NORMAL"))
    assert alerts.alert_transition(("a","ELEVATED"),None,"ELEVATED")== (False,None)
    assert alerts.alert_transition(("a","ELEVATED"),"b","ELEVATED")== (True,("b","ELEVATED"))
    assert alerts.alert_transition(("a","ELEVATED"),"b","NORMAL")== (False,("b","NORMAL"))


def test_actual_notification_routing_flat_to_position():
    # Execute the actual nested runtime handler in isolation with fake book/queue.
    src=Path(__file__).resolve().parents[1]/"app"/"run_bot.py"
    handler=next(n for n in ast.walk(ast.parse(src.read_text()))
                 if isinstance(n,ast.FunctionDef) and n.name=="emergency_alert")
    class Queue:
        def __init__(self):self.items=[]
        def put_nowait(self,item):self.items.append(item)
    q=Queue()
    ns=dict(emergency_announced={},emergency_position_alerted={},aegis_counts={"emergency_transitions":0},
            simple_asset=lambda s:s.split("/")[0],fx_open=lambda n:True,
            datetime=datetime,timezone=timezone,logger=logging.getLogger("test"),
            bots={"BTC/USDT":SimpleNamespace(_position_id=lambda p: str(p.opened_at))},
            telegram_enabled=True,paper=True,queue=q,aegis_alert_chart=alerts)
    exec(compile(ast.Module(body=[handler],type_ignores=[]),str(src),"exec"),ns)
    fn=ns["emergency_alert"];symbol="BTC/USDT";state=aegis_v22.Emergency("CRITICAL","MARKET_SHOCK",100,"SHORT")
    rows=bars();shock=aegis.inspect_m5(rows,rows[-1][0]+300)
    fn(symbol,state,[],{},None,None,rows,shock,99)
    assert not q.items and ns["aegis_counts"]["emergency_transitions"]==1
    p=pos()
    fn(symbol,state,[],{},None,p,rows,shock,99)
    assert len(q.items)==1 and q.items[0]["kind"]=="aegis_chart" and q.items[0]["levels"]["direction"]=="LONG"
    fn(symbol,state,[],{},None,p,rows,shock,99)
    assert len(q.items)==1
    fn(symbol,aegis_v22.Emergency(),[],{},None,p,rows,shock,99)
    assert len(q.items)==2 and "RECOVERED" in q.items[-1]["caption"]
    fn(symbol,state,[],{},None,None,rows,shock,99)
    assert len(q.items)==2


def test_chart_and_caption_use_actual_levels_and_single_or_split_tp(tmp_path):
    rows=bars();shock=aegis.inspect_m5(rows,rows[-1][0]+300)
    assert alerts.make_message("BTC",None,99,rows,shock,"CRITICAL","text") is None
    p=pos()
    item=alerts.make_message("BTC/USDT",p,99.2,rows,shock,"CRITICAL","AEGIS CRITICAL")
    assert "Entry 100.01" in item["caption"] and "SL 98" in item["caption"]
    assert "TP 105" in item["caption"] and "TP1" not in item["caption"]
    assert "RVOL" in item["caption"] and "Displacement" in item["caption"]
    p.sl=100 # snapshot doesn't follow later changes
    assert item["levels"]["sl"]==98
    assert alerts.render_chart(item["candles"],item["symbol"],item["levels"],shock,"CRITICAL",str(tmp_path/"single.png"))
    split=alerts.make_message("SOL",pos("LEGACY"),99.2,rows,shock,"ELEVATED","AEGIS")
    assert "TP1 102 (HIT)" in split["caption"] and "TP2 105" in split["caption"]
    assert alerts.render_chart(split["candles"],split["symbol"],split["levels"],shock,"ELEVATED",str(tmp_path/"split.png"))
    assert os.path.getsize(tmp_path/"split.png")>10000
    assert not alerts.render_chart([],split["symbol"],split["levels"],shock,"ELEVATED",str(tmp_path/"missing.png"))


def test_worker_sends_photo_or_text_fallback(monkeypatch):
    import asyncio
    import uuid
    src=Path(__file__).resolve().parents[1]/"app"/"run_bot.py"
    worker=next(n for n in ast.walk(ast.parse(src.read_text()))
                if isinstance(n,ast.AsyncFunctionDef) and n.name=="telegram_worker")
    rows=bars();shock=aegis.inspect_m5(rows,rows[-1][0]+300)
    sent=[]; paths=[]
    class Queue:
        def __init__(self,items):self.items=items;self.done=0
        async def get(self):
            if not self.items:raise asyncio.CancelledError()
            return self.items.pop(0)
        def task_done(self):self.done+=1
    def render(candles,symbol,levels,shock,label,path,paper=True):
        if label=="FAIL":return False
        Path(path).write_bytes(b"png-test");paths.append(path);return True
    def api(method,fields,photo=""):
        sent.append((method,dict(fields),photo))
        assert not photo or os.path.isfile(photo)
        return {"result":{"message_id":1}}
    monkeypatch.setattr(alerts,"render_chart",render)
    q=Queue([alerts.make_message("BTC",pos(),99,rows,shock,"CRITICAL","AEGIS"),
             alerts.make_message("BTC",pos(),99,rows,shock,"FAIL","AEGIS")])
    ns=dict(queue=q,asyncio=asyncio,uuid=uuid,os=os,logger=logging.getLogger("test"),
            aegis_alert_chart=alerts,telegram_api=api,chat_id="test")
    exec(compile(ast.Module(body=[worker],type_ignores=[]),str(src),"exec"),ns)
    async def test():
        try:await ns["telegram_worker"]()
        except asyncio.CancelledError:pass
    asyncio.run(test())
    assert q.done==2 and [x[0] for x in sent]==["sendPhoto","sendMessage"]
    assert all(not os.path.exists(p) for p in paths)
