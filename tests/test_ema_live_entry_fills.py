import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from decimal import Decimal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from live_entry_fills import get_entry_fills,FillHistoryError,entry_display
def fill(tid='t1',**kw):
    return dict(dict(tradeId=tid,symbol='XAUUSDT',orderId='id',price='4000',baseVolume='.01',side='sell',tradeSide='open',posMode='hedge_mode'),**kw)
def response(*rows,end=None):
    return {'code':'00000','data':{'fillList':list(rows),'endId':end}}
class Fills(unittest.IsolatedAsyncioTestCase):
    async def test_short_vwap_deduplicates_exact(self):
        a=fill();b=fill('t2',price='4003',baseVolume='.02')
        ex=SimpleNamespace(privateMixGetV2MixOrderFills=AsyncMock(return_value=response(a,b,a)))
        r=await get_entry_fills(ex,'XAUUSDT','id','short','.03')
        self.assertEqual(Decimal(r['fill_vwap']),Decimal('4002'));self.assertEqual(r['fill_count'],2)
    async def test_foreign_side_order_and_quantity_rejected(self):
        for row in [fill(orderId='other'),fill(symbol='BTCUSDT'),fill(side='buy'),fill(tradeSide='close'),fill(posMode='one_way_mode'),fill(baseVolume='.02')]:
            ex=SimpleNamespace(privateMixGetV2MixOrderFills=AsyncMock(return_value=response(row)))
            with self.assertRaises(FillHistoryError):await get_entry_fills(ex,'XAUUSDT','id','short','.01')
    async def test_conflicting_duplicate_and_pagination(self):
        ex=SimpleNamespace(privateMixGetV2MixOrderFills=AsyncMock(return_value=response(fill(),fill(price='4001'))))
        with self.assertRaisesRegex(FillHistoryError,'CONFLICTING_TRADE_ID'):await get_entry_fills(ex,'XAUUSDT','id','short','.01')
        first=[fill(str(i)) for i in range(100)]
        ex.privateMixGetV2MixOrderFills.side_effect=[response(*first,end='99'),response(fill('last'))]
        r=await get_entry_fills(ex,'XAUUSDT','id','short','1.01');self.assertEqual(r['fill_count'],101)
        self.assertEqual(ex.privateMixGetV2MixOrderFills.call_args.kwargs, {})
        self.assertEqual(ex.privateMixGetV2MixOrderFills.call_args.args[0]['idLessThan'],'99')
if __name__=='__main__':unittest.main()
