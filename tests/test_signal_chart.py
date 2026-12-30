import asyncio, math, os, sys, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"app"))
from trading.smart_grid import Grid
from trading.grid_chart import render

def sample():
    rows=[]
    for i in range(200):
        p=48000+i*2+120*math.sin(i*.18)
        rows.append([1798502400000+i*300000,p,p+55,p-45,p+32*math.sin(i)])
    s=dict(bar=rows[-1][0],hour="LONG",quarter="RANGE",micro="LONG",
           trigger="OS_REBOUND",rsi=28,atr=105)
    v=dict(entry=48300,tp=48588,sl=47916,side="long",qty="0.0018",level=48300)
    return rows,s,v

class ChartTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        g=self.g=Grid.__new__(Grid)
        g.candles,g.signal,self.v=sample()
        g.book=dict(legs={"long1":self.v},step=192)
        g.chart_tasks=set()
        g.conn=SimpleNamespace(paper=True)
        g.telegram=AsyncMock()
        g.notify=AsyncMock()

    async def test_png(self):
        def receive(path,caption,parse_mode):
            self.assertEqual(Path(path).read_bytes()[:8],bytes.fromhex("89504e470d0a1a0a"))
            self.assertIn("PAPER",caption)
            self.assertIn("48,300",caption)
            return True
        self.g.telegram._send_photo.side_effect=receive
        await self.g.entry_alert(self.v)
        await asyncio.gather(*self.g.chart_tasks)
        self.g.notify.assert_not_awaited()
        self.assertFalse(os.path.exists(self.g.telegram._send_photo.call_args.args[0]))

    async def test_fallback(self):
        with patch("trading.grid_chart.render",side_effect=ValueError):
            await self.g.entry_alert(self.v)
            await asyncio.gather(*self.g.chart_tasks)
        self.g.notify.assert_awaited_once()
        self.g.telegram._send_photo.assert_not_awaited()

    async def test_live(self):
        self.g.conn.paper=False
        self.g.c=dict(btc_grid=True)
        self.v.update(pending=dict(action="entry",clientOid="x",size="0.0018"))
        self.g.save=lambda:None
        self.g.api=AsyncMock(side_effect=[dict(clientOid="x",state="filled",baseVolume="0.0018",orderId="12"),
            dict(fillList=[dict(tradeId="1",orderId="12",price="48298",baseVolume="0.0018")])])
        with patch("trading.grid_chart.render"):
            await self.g.settle("BTC/USDT:USDT",self.v)
            await asyncio.gather(*self.g.chart_tasks)
        self.g.notify.assert_not_awaited()
        self.assertIn("48,298",self.g.telegram._send_photo.call_args.args[1])
