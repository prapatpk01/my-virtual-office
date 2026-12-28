"""Offline Telegram notification tests. No network or exchange mutations."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from live_telegram import LiveTelegram

class Context:
    def __init__(self,obj):self.obj=obj
    async def __aenter__(self):return self.obj
    async def __aexit__(self,*args):pass

class TelegramTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ledger=SimpleNamespace(data={'pending':None,'closed':[]})
        self.tg=LiveTelegram(self.ledger,'LIVE STANDBY GET ONLY',env={
            'TELEGRAM_BOT_TOKEN':'fake-token','TELEGRAM_CHAT_ID':'123'})
        self.snap=dict(balance={'equity':'200','cross_available':'198','margin_used':None},
                       positions=[],orders=[])
    def update(self):
        self.tg.update(self.snap,{'readiness_ok':True,'symbols':{'BTC/USDT:USDT':{'ready':True,'leverage':'20'}}})
    def cmd(self,txt,chat=123,age=0):
        self.tg.process_update({'message':{'chat':{'id':chat},'text':txt,'date':self.tg.started_at-age}})
    async def test_startup_once(self):
        self.update();self.update()
        self.assertEqual(self.tg.queue.qsize(),1)
        msg=self.tg.queue.get_nowait()
        self.assertIn('No real orders',msg);self.assertIn('BTC: x20',msg)
    async def test_read_only_balance(self):
        self.tg.update(self.snap);self.cmd('/balance')
        msg=self.tg.queue.get_nowait()
        self.assertIn('200.00 USDT',msg);self.assertIn('Used margin: N/A',msg)
    async def test_live_stats_commands(self):
        self.tg.update(self.snap)
        self.cmd("/stats",chat=456);self.assertTrue(self.tg.queue.empty())
        self.cmd("/stats");msg=self.tg.queue.get_nowait()
        for label in ("OPEN POSITIONS (0)","ACCOUNT BALANCE — LIVE","Starting Balance: $200.00","BY ENGINE","LAST 5 CLOSES","Details: /statsdetail"):
            self.assertIn(label,msg)
        self.cmd("/statsdetail");self.assertIn("LAST 20 CLOSES",self.tg.queue.get_nowait())
    async def test_auth_and_old_command(self):
        self.cmd('/status',chat=456);self.cmd('/status',age=121)
        self.tg.process_update({'message':[]})
        self.assertTrue(self.tg.queue.empty())
    async def test_no_reset(self):
        self.cmd('/restats');self.assertIn('read-only',self.tg.queue.get_nowait())
        self.assertEqual(self.ledger.data,{'pending':None,'closed':[]})
    async def test_readiness_change_and_error_dedup(self):
        self.update();self.tg.update(self.snap,{'readiness_ok':False})
        self.tg.error('TimeoutError');self.tg.error('TimeoutError')
        self.assertEqual(self.tg.queue.qsize(),3)
    async def test_send_acceptance(self):
        r=SimpleNamespace(status=200,json=AsyncMock(return_value={'ok':True}))
        sent=[]
        def post(url,**kw):sent.append(kw['json']);return Context(r)
        self.tg.session_factory=lambda:Context(SimpleNamespace(post=post))
        self.assertTrue(await self.tg.send('hello'))
        self.assertEqual(sent,[{'chat_id':'123','text':'hello'}])
        r.json.return_value={'ok':False}
        self.assertFalse(await self.tg.send('hello'))
        r.status=401
        self.assertFalse(await self.tg.send('hello'))
    async def test_disabled(self):
        tg=LiveTelegram(self.ledger,'LIVE',env={});tg.start();tg.notify('test')
        self.assertFalse(tg.tasks);self.assertTrue(tg.queue.empty())

if __name__=='__main__':unittest.main()
