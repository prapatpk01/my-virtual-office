import unittest
from live_stats import render

class StatsTP1(unittest.TestCase):
    def test_partial_then_closed(self):
        p=dict(entry_order='a',market='SOLUSDT',side='short',entry='59.488',tp1=58.97438,
               exit_orders=[dict(qty='3.5',price='58.97')],sl_unverified=True)
        snap=dict(positions=[dict(symbol='SOLUSDT',holdSide='short',total='2.4')])
        state=dict(positions={'SOL':p},closed=[])
        for detail in (False,True):
            def report():return render(snap,state,{},'LIVE',0,detail)
            p['trimmed']=False
            self.assertNotIn('✅ TP1 HIT',report())
            p['trimmed']=True
            self.assertIn('✅ TP1 HIT · ปิด 3.5 @ 58.97',report())
            self.assertIn('TP1 HIT: 1',report())
            self.assertIn('Closed Trades: 0',report())
            p['single_tp']=True
            self.assertIn('TP1 HIT: 0',report())
            p['single_tp']=False
        state['closed']=[dict(p,reason='TP2',closed_at=1000)]
        self.assertIn('TP1 HIT: 1',report())
        state['positions'].clear()
        snap['positions'].clear()
        self.assertIn('✅ TP1 HIT',report())
        self.assertIn('TP1 HIT: 1',report())

    def test_order_detail_and_no_double_count(self):
        from live_stats import partial_match,partial_for
        from decimal import Decimal
        row=dict(entry_order='a',market='SOLUSDT',side='short',entry='59.488',initial_qty='5.9',
                 exit_orders=[dict(id='b',qty='3.5',price='58.983')])
        a=dict(orderId='a',symbol='SOLUSDT',posSide='short',tradeSide='open',state='filled',marginCoin='USDT',
               baseVolume='5.9',priceAvg='59.488',fee='-0.21058752')
        b=dict(a,orderId='b',tradeSide='close',baseVolume='3.5',priceAvg='58.983',fee='-0.1238643',totalProfits='1.7675')
        m=partial_match(row,row['exit_orders'][0],a,b)
        self.assertEqual(Decimal(m['net']),Decimal('1.5187109'))
        self.assertIsNone(partial_match(row,row['exit_orders'][0],a,dict(b,orderId='wrong')))
        self.assertIsNone(partial_match(row,row['exit_orders'][0],a,dict(b,baseVolume='5.9')))
        report=dict(partial_orders={'a':{'b':m}})
        self.assertEqual(partial_for(row,report),Decimal('1.5187109'))
        snap=dict(positions=[dict(symbol='SOLUSDT',holdSide='short',total='2.4')])
        state=dict(positions={'SOL':row},closed=[])
        self.assertIn('Combined realized (open funding excluded): $+1.52',render(snap,state,report,'LIVE',0))
        state['positions'].clear();snap['positions'].clear()
        state['closed']=[dict(row,closed_at=1001)]
        report['matches']={'a':dict(net='2',gross='2',fees='0',funding='0')}
        self.assertIn('Combined realized (open funding excluded): $+2.00',render(snap,state,report,'LIVE',0))
