import ast
import asyncio
import logging
import unittest
from pathlib import Path
from io import BytesIO
from PIL import Image
import pandas as pd
import aiohttp
from live_trade_chart import render,caption,entry_evidence

def fixture():
    idx=pd.date_range('2026-12-28',periods=250,freq='15min',tz='UTC')
    close=[3600+i*.035+((i%11)-5)*.3 for i in range(250)]
    return pd.DataFrame({'open':[x+(.4 if i%2 else -.4) for i,x in enumerate(close)],
                         'high':[x+.9 for x in close],'low':[x-.9 for x in close],
                         'close':close,'volume':[100+i%19*30 for i in range(250)]},index=idx)

POS={'side':'long','engine':'XAU_V11_LIVE_PILOT','entry':'3608.50','sl':'3601.2','tp2':3618.355,
     'single_tp':True,'qty':'0.09','fill_risk_usdt':'2.84','planned_risk_usdt':'2.81'}

def isolated_class(file,name,methods,ns):
    tree=ast.parse(Path(file).read_text())
    cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==name)
    cl.body=[n for n in cl.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in methods]
    module=ast.fix_missing_locations(ast.Module(body=[cl],type_ignores=[]))
    exec(compile(module,file,'exec'),ns)
    return ns[name]

class ChartTests(unittest.TestCase):
    def test_entry_png(self):
        data=render(fixture(),'XAU/USDT',POS,'ENTRY FILL','15m')
        self.assertTrue(data.startswith(b'\x89PNG\r\n\x1a\n'));self.assertEqual(Image.open(BytesIO(data)).size,(1440,960))
    def test_exit_png(self):
        self.assertTrue(render(fixture(),'XAU/USDT',POS,'EMERGENCY EXIT','15m',3607.5).startswith(b'\x89PNG'))
        self.assertIn('pending history',caption('XAU',POS,'EMERGENCY EXIT','15m',3607.5))
    def test_verified_history_overrides_order_detail(self):
        pos=dict(POS,entry_fill_metadata={'entry_source':'BITGET_FILL_HISTORY','fill_vwap':'3608.55','fill_qty':'.09','fill_count':2})
        self.assertEqual(entry_evidence(pos),('3608.55','BITGET FILL HISTORY',True))
        self.assertIn('Entry: 3,608.55 (BITGET FILL HISTORY)',caption('XAU',pos,'ENTRY FILL','15m'))
        self.assertTrue(render(fixture(),'XAU',pos,'ENTRY FILL','15m'))
    def test_pending_history_not_claimed_verified(self):
        pos=dict(POS,entry_fill_metadata={'entry_source':'ORDER_DETAIL_PENDING_HISTORY'})
        self.assertFalse(entry_evidence(pos)[2])
        self.assertIn('HISTORY PENDING',caption('XAU',pos,'ENTRY FILL','15m'))
    def test_wrong_qty_metadata_not_verified(self):
        pos=dict(POS,entry_fill_metadata={'entry_source':'BITGET_FILL_HISTORY','fill_vwap':'3608.55','fill_qty':'.08'})
        self.assertFalse(entry_evidence(pos)[2])
    def test_invalid(self):
        with self.assertRaises(ValueError):render(fixture().head(4),'XAU',POS,'ENTRY FILL','15m')
    def test_missing_volume(self):
        self.assertTrue(render(fixture().drop(columns='volume'),'XAU',POS,'ENTRY FILL','15m'))
    def test_entry_sl_pending(self):
        t=caption('XAU',POS,'ENTRY FILL','15m')
        self.assertIn('SL verification pending',t);self.assertIn('TP1 (planned): N/A',t)
    def test_notification_failure_not_raised(self):
        C=isolated_class('live_runtime.py','Runner',{'fill_chart','exit_chart'},{'LOG':logging.getLogger('test')})
        c=C(); messages=[];c.alert=messages.append
        class Broken:
            def notify_chart(self,*a):raise RuntimeError('mock')
        c.telegram=Broken()
        c.fill_chart('XAU',POS,fixture(),'15m');c.exit_chart('XAU',POS,3607.5)
        self.assertEqual(len(messages),2)
    def test_lifecycle_hooks(self):
        for path in ('live_runtime.py','live_xau.py'):
            s=Path(path).read_text();self.assertIn('fill_chart(',s)
        self.assertIn("self.exit_chart(s,p,fill)",Path('live_runtime.py').read_text())

class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_send_photo_mock(self):
        C=isolated_class('live_telegram.py','LiveTelegram',{'notify_chart','chart_sender'},{'LOG':logging.getLogger('test'),'asyncio':asyncio,'aiohttp':aiohttp})
        c=C();c.enabled=True;c.chart_queue=asyncio.Queue(maxsize=2);c.chat_id='fixture';c.token='mock'
        calls=[]
        class Response:
            status=200
            async def json(self):return {'ok':True}
            async def __aenter__(self):return self
            async def __aexit__(self,*a):pass
        class Session:
            async def __aenter__(self):return self
            async def __aexit__(self,*a):pass
            def post(self,url,**kw):calls.append((url,kw));return Response()
        c.session_factory=Session;c.notify_chart(fixture(),'XAU',POS,'ENTRY FILL','15m')
        task=asyncio.create_task(c.chart_sender())
        try:await asyncio.wait_for(c.chart_queue.join(),15)
        finally:task.cancel();await asyncio.gather(task,return_exceptions=True)
        self.assertEqual(len(calls),1);self.assertTrue(calls[0][0].endswith('/sendPhoto'))
    async def test_queue_full(self):
        C=isolated_class('live_telegram.py','LiveTelegram',{'notify_chart'},{'LOG':logging.getLogger('test'),'asyncio':asyncio})
        c=C();c.enabled=True;c.chart_queue=asyncio.Queue(maxsize=1)
        c.notify_chart(fixture(),'XAU',POS,'ENTRY FILL','15m');c.notify_chart(fixture(),'XAU',POS,'ENTRY FILL','15m')
        self.assertEqual(c.chart_queue.qsize(),1)

if __name__=='__main__':unittest.main()
