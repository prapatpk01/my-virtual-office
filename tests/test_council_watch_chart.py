"""Presentation and actual notification routing tests; no exchange/network calls."""
import ast
import asyncio
import logging
import math
import os
from pathlib import Path
import tempfile
import unittest
import uuid
from unittest.mock import patch

from trading import aegis, aegis_v22, adaptive_council as council
from trading import council_watch_chart as watch
import run_bot


ASOF = 1800000000
SYMBOL = "SOL/USDT:USDT"


def rows(n=100):
    # Deterministic synthetic test fixture, not market data.
    return [(ASOF - (n-i)*900, 100+i*.018+math.sin(i/5)*.35,
             100+i*.018+math.sin(i/5)*.35+.25,
             100+i*.018+math.sin(i/5)*.35-.22,
             100+i*.018+math.sin(i/5)*.35+.04*math.cos(i), 80+15*math.sin(i/8))
            for i in range(n)]


def fixture():
    opinions = [
        council.Opinion("V9.3H-SK", "SK", "LONG", True, fresh=True, strong=True),
        council.Opinion("V9.3S", "SMC92", "LONG", True, fresh=True, strong=True),
        council.Opinion("V8.4", "SMC84", "NEUTRAL", False, fresh=True, strong=False),
    ]
    plans = {
        "V9.3H-SK": dict(side="LONG",entry=101.7,sl=100.8,tp1=103.05,tp2=103.95),
        "V9.3S": dict(side="LONG",entry=101.7,sl=100.7,tp1=103.05,tp2=103.8),
    }
    vote = council.Decision("WATCH","EMERGENCY_WAIT_CONFIRMATION","LONG",support=0,
                             opposing=0,origin="V9.3H-SK",independent=0)
    shock = aegis.Shock(score=75,direction="LONG",fresh=True)
    emergency = aegis_v22.Emergency("ELEVATED","ELEVATED_SHOCK",75,"LONG")
    checks = {"LONG":{"SK":False,"SMC92":False}}
    return opinions,plans,vote,shock,emergency,checks


def build_item(data=None):
    opinions,plans,vote,shock,emergency,checks=fixture()
    return watch.make_message(SYMBOL, rows() if data is None else data, ASOF,
        opinions,plans,vote,shock,emergency=emergency,checks=checks,guard="PASS")


def nested(name):
    source = Path(run_bot.__file__)
    return next(n for n in ast.walk(ast.parse(source.read_text()))
                if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==name)


def bind(name,ns):
    exec(compile(ast.Module(body=[nested(name)],type_ignores=[]),"<offline runtime handler>","exec"),ns)
    return ns[name]


class WatchTest(unittest.TestCase):
    def test_exact_watch_0_of_3_fixture_no_fill(self):
        item=build_item(rows()+[(ASOF,110,111,109,110,100)])
        self.assertEqual(item["kind"],"council_watch_chart")
        self.assertEqual(item["candles"][-1][0]+900,ASOF)
        self.assertEqual(len(item["candles"]),100)
        self.assertEqual(item["decision"]["support"],0)
        self.assertIn("WATCH LONG · 0/3",item["caption"])
        self.assertIn("NO ORDER PLACED",item["caption"])
        self.assertIn("AEGIS 75/100 LONG",item["caption"])
        self.assertIn("V9.3H-SK LONG · candidate | extra WAIT",item["caption"])
        self.assertIn("V9.3S LONG · candidate | extra WAIT",item["caption"])
        self.assertIn("V8.4 NEUTRAL · abstain",item["caption"])
        self.assertNotIn("Plan only V8.4",item["caption"])
        self.assertEqual(len([o for o in item["opinions"] if o["plan"]]),2)
        self.assertLessEqual(len(item["caption"]),1024)
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/"watch.png")
            self.assertTrue(watch.render_chart(item,path))
            self.assertGreater(os.path.getsize(path),10000)

    def test_neutral_stale_malformed_never_invent_direction_or_plan(self):
        opinions,plans,vote,shock,emergency,checks=fixture()
        opinions[0]=council.Opinion("V9.3H-SK","SK","SHORT",True,fresh=False)
        plans["V9.3S"]=dict(side="LONG",entry=100,sl=105,tp1=110,tp2=115)
        item=watch.make_message(SYMBOL,rows(),ASOF,opinions,plans,vote,shock,
            emergency=emergency,checks=checks,guard="PASS")
        self.assertEqual(item["opinions"][0]["side"],"STALE")
        self.assertIsNone(item["opinions"][0]["plan"])
        self.assertIsNone(item["opinions"][1]["plan"])
        self.assertIsNone(item["opinions"][2]["plan"])
        self.assertNotIn("Plan only",item["caption"])
        for data in ([], rows()[:-1], rows()+[rows()[-1]]):
            self.assertEqual(build_item(data)["kind"],"text")
        # A true single-target plan remains a single target.
        plans["V9.3S"]=dict(side="LONG",entry=100,sl=99,tp1=102,tp2=102)
        item=watch.make_message(SYMBOL,rows(),ASOF,opinions,plans,vote,shock)
        self.assertEqual(dict(item["opinions"][1]["plan"]),dict(entry=100,sl=99,tp=102))

    def test_actual_candidate_queue_routes_cache_and_keeps_shadow_advisory(self):
        items=[]
        class Queue:
            def put_nowait(self,item):items.append(item)
        notify=bind("queue_candidate_watch",dict(tf_cache={(SYMBOL,"15m"):rows()},
                                               queue=Queue(),council_watch_chart=watch))
        opinions,plans,vote,shock,emergency,checks=fixture()
        notify(SYMBOL,ASOF,opinions,plans,vote,shock,"fallback",
               emergency=emergency,checks=checks,guard="PASS")
        notify(SYMBOL,ASOF,opinions,plans,vote,shock,"fallback",
               guard="NOT EVALUATED (shadow)",shadow=True)
        self.assertEqual([i["mode"] for i in items],["PAPER","SHADOW"])
        self.assertTrue(all(i["kind"]=="council_watch_chart" for i in items))
        self.assertTrue(all("NO ORDER PLACED" in i["caption"] for i in items))
        # The active alert stays under the original no-event condition, with
        # the original 30m dedup. The committed event path remains independent.
        main=ast.get_source_segment(Path(run_bot.__file__).read_text(),nested("main"))
        self.assertIn("if telegram_enabled and any(o.candidate for o in ops) and not event:", main)
        self.assertIn("ts-council_alerted.get(key,0)>=1800", main)
        self.assertIn('queue_signal_entry("OPEN_"+event["direction"],event)', main)

    def test_entry_chart_is_actual_paper_fill_and_has_text_fallback(self):
        payload=dict(symbol=SYMBOL,direction="LONG",style="SPECIAL_K_QUALITY",
                     council_origin="V9.3H-SK",council_votes=2,
                     entry=101.7,actual_entry_price=101.71,sl=100.8,tp=103.95,
                     tp1=103.05,tp2=103.95,risk_usdt=.7)
        caption=run_bot.signal_entry_text("OPEN_LONG",payload,True)
        self.assertIn("SIGNAL ENTRY — PAPER FILL",caption)
        self.assertIn("Simulated fill 101.71",caption)
        self.assertNotIn("CANDIDATE / WATCH",caption)
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/"entry.png")
            self.assertTrue(run_bot.chart(rows(),payload,path))
            self.assertGreater(os.path.getsize(path),10000)
        items=[]
        class Queue:
            def put_nowait(self,item):items.append(item)
        def failing_chart(*args):raise RuntimeError("offline chart failure")
        notify=bind("queue_signal_entry",dict(uuid=uuid,os=os,signal_entry_text=run_bot.signal_entry_text,
                    latest_candles={SYMBOL:rows()},paper=True,chart=failing_chart,queue=Queue(),
                    logger=logging.getLogger("test")))
        notify("OPEN_LONG",payload)
        self.assertEqual(items[0]["kind"],"text")
        self.assertIn("SIGNAL ENTRY",items[0]["text"])


class WorkerTest(unittest.IsolatedAsyncioTestCase):
    async def test_worker_candidate_photo_and_render_failure_cleanup(self):
        sent=[]; paths=[]
        good=build_item(); bad=build_item(); bad["guard"]="RENDER_FAIL"
        class Queue:
            def __init__(self):self.items=[good,bad];self.done=0
            async def get(self):
                if not self.items:raise asyncio.CancelledError()
                return self.items.pop(0)
            def task_done(self):self.done+=1
        def render(item,path):
            Path(path).write_bytes(b"png-test")
            paths.append(path)
            if item["guard"]=="RENDER_FAIL":raise RuntimeError("offline render failure")
            return True
        def api(method,fields,photo=""):
            sent.append((method,dict(fields),photo))
            self.assertTrue(not photo or os.path.isfile(photo))
            return {"result":{"message_id":1}}
        from trading import aegis_alert_chart
        queue=Queue()
        worker=bind("telegram_worker",dict(queue=queue,asyncio=asyncio,uuid=uuid,os=os,
                    logger=logging.getLogger("test"),council_watch_chart=watch,
                    aegis_alert_chart=aegis_alert_chart,telegram_api=api,chat_id="test"))
        with patch.object(watch,"render_chart",render):
            with self.assertRaises(asyncio.CancelledError):await worker()
        self.assertEqual(queue.done,2)
        self.assertEqual([m[0] for m in sent],["sendPhoto","sendMessage"])
        self.assertIn("NO ORDER PLACED",sent[0][1]["caption"])
        self.assertIn("NO ORDER PLACED",sent[1][1]["text"])
        self.assertTrue(all(not os.path.exists(p) for p in paths))
