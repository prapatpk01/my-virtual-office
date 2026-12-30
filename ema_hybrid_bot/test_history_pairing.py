import unittest
from live_stats import identity,normalized
class Pairing(unittest.TestCase):
    def test_history(self):
        row=dict(market='SOLUSDT',side='short',entry_order='a',initial_qty='5.5',entry='59.351',
            opened_at=1000,closed_at=1016,exchange_open_ms=1001000,entry_fill_metadata=dict(
            entry_source='BITGET_FILL_HISTORY',first_fill_ms=1001000,fill_qty='5.5',fee='-.1958583'),
            exit_orders=[dict(id='b',qty='5.5',price='59.331',fee='-.1957923')])
        h=dict(symbol='SOLUSDT',holdSide='short',marginCoin='USDT',positionId='p',openAvgPrice='59.351',
            closeAvgPrice='59.331',openTotalPos='5.5',closeTotalPos='5.5',cTime='1001100',uTime='1015000',
            openFee='-.1958583',closeFee='-.1957923',totalFunding='0',pnl='.11',netProfit='-.2816506')
        self.assertTrue(identity(row,h))
        self.assertIsNotNone(normalized(h))
        for k,v in [('openFee','0'),('closeAvgPrice','59'),('cTime','1010000'),('holdSide','long'),('openTotalPos','1')]:
            self.assertFalse(identity(row,dict(h,**{k:v})))
        self.assertIsNone(normalized(dict(h,netProfit='0')))

    def test_native_stop_one_ms_drift(self):
        row=dict(market='SOLUSDT',side='short',entry_order='a',initial_qty='6.2',entry='59.265',
            opened_at=1798598720,closed_at=1798607529,exchange_open_ms=1798598716659,reason='EXCHANGE_FLAT',
            entry_fill_metadata=dict(entry_source='BITGET_FILL_HISTORY',first_fill_ms=1798598716660,
            fill_qty='6.2',fee='-0.2204658'),exit_orders=[])
        h=dict(symbol='SOLUSDT',holdSide='short',marginCoin='USDT',positionId='p',openAvgPrice='59.265',
            closeAvgPrice='59.656',openTotalPos='6.2',closeTotalPos='6.2',ctime='1798598716660',
            utime='1798607527175',openFee='-0.2204658',closeFee='-0.22192032',totalFunding='0',
            pnl='-2.4242',netProfit='-2.86658612')
        self.assertTrue(identity(row,h))
        self.assertEqual(normalized(h)['net'],'-2.86658612')
        for k,v in [('openFee','0'),('openAvgPrice','59.264'),('openTotalPos','6.1'),('ctime','1798598716662'),
                    ('utime','1798607999000'),('holdSide','long')]:
            self.assertFalse(identity(row,dict(h,**{k:v})),k)
        self.assertFalse(identity(dict(row,entry_fill_metadata={}),h))
        self.assertFalse(identity(dict(row,reason='HEALTH_EXIT'),h))
