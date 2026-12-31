import json
import tempfile
import unittest
from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock
import numpy as np
import live_log
import five_vote
from live_stats import render, LiveStats
from trade_journal import snapshot, entry_snapshot, diagnostic, close_evidence, exchange_close_evidence
from bitget_real_history import chunks

class Journal(unittest.TestCase):
    def setup_context(self):
        votes=dict(zip(five_vote.NAMES,[-1,-1,-1,-1,1]))
        plans=live_log.Plans(FIB=61.)
        plans.details=([('FIB','Fib 15M/1H · CANDIDATE | retest 1')],(0,0),{'FIB':('PASS',1.1)})
        pair=NS(native_status={'score':np.int64(80),'adx':np.nan},hunter_status={},hunter_signal=None)
        plans.journal_diagnostics=diagnostic(pair,{},dict(ema200=60.,reclaim=True),{},dict(FIB='PASS'))
        d=five_vote.decide(votes,plans)
        return d,votes,plans

    def test_entry_snapshot_persistent_and_immutable(self):
        d,votes,plans=self.setup_context()
        ctx=entry_snapshot(d,votes,plans,9000,(60.,59.99,60.01),([],[],[],[],15,60),
                           rr=1.1,quality='PASS',live_quote=(60.,59.99,60.01),
                           qty=Decimal('5.5'),sl=Decimal('61'),planned_risk=Decimal('2.9'),fee=.0006)
        self.assertIsNotNone(ctx)
        encoded=json.loads(json.dumps(ctx,allow_nan=False))
        self.assertEqual(encoded['selected'],'FIB')
        self.assertEqual(encoded['diagnostics']['EMA_V31B']['score'],80)
        self.assertIsNone(encoded['diagnostics']['EMA_V31B']['adx'])
        self.assertEqual(encoded['execution']['net_rr'],1.1)
        self.assertEqual((encoded['entry_policy'],encoded['required_votes'],encoded['actual_support']),('V5.2_ENGINES',4,4))
        votes['FIB']=0
        self.assertEqual(ctx['votes']['FIB'],-1)

    def test_report_legacy_and_new_exit(self):
        d,votes,plans=self.setup_context()
        ctx=snapshot(d,votes,plans,9000,(60.,59.99,60.01),([],[],[],[],15,60))
        health=snapshot(five_vote.Decision('EXIT','OPPOSITE_MAJORITY'),
                        {k:-v for k,v in votes.items()},plans,9900,(60.5,60.49,60.51),([],[],[],[],15,60))
        row=dict(entry_order='a',engine='FIB',strategy_version='FIVE_V1',market='SOLUSDT',
                 side='short',entry='60',initial_qty='2',qty='0.8',sl='61',tp1=58.78,tp2=58,
                 opened_at=9001,closed_at=9901,trimmed=True,entry_context=ctx,
                 reason='HEALTH_EXIT',exit_context=close_evidence('HEALTH_EXIT',{},(60.5,60.49,60.51),9900,health),
                 exit_orders=[dict(reason='TP1',qty='1.2',price='58.78')])
        old=dict(row,entry_order='b',entry_context=None,entry_votes=votes,reason='EXCHANGE_FLAT',exit_context=None)
        report={'matches':{k:dict(net='1',gross='1.2',fees='.2',funding='0',exit='60.5') for k in ('a','b')}}
        text=render({'positions':[]},dict(positions={},closed=[row,old]),report,'LIVE',0,True)
        for term in ('FIB | HEALTH_EXIT','EMA Fibonacci','OPPOSITE_MAJORITY','TP1 HIT','Legacy votes only','exact cause not verified','Entry indicators','Fill TP1'):
            self.assertIn(term,text)
        summary=render({'positions':[]},dict(positions={},closed=[row,old]),report,'LIVE',0)
        self.assertIn('Closed Trades: 2 (2W / 0L / 0BE)',summary)
        self.assertIn('Net $+2.00',summary)
        self.assertTrue(all(len(part)<=3400 for part in chunks(text*15)))

    def test_native_proof_requires_exact_unique_order(self):
        row=dict(reason='EXCHANGE_FLAT',market='SOLUSDT',side='short',opened_at=1000,
                 initial_qty='2',entry_fill_metadata=dict(fee='-.1'),exit_orders=[])
        match=dict(position_id='a',closed_at=1100,fees='.2',gross='-2',exit='61')
        order=dict(orderId='b',symbol='SOLUSDT',posSide='short',marginCoin='USDT',
                   tradeSide='close',status='filled',uTime='1100000',baseVolume='2',
                   priceAvg='61',fee='-.1',totalProfits='-2',orderSource='loss_market')
        proof=exchange_close_evidence(row,match,[order])
        self.assertEqual(proof['reason'],'EXCHANGE_SL')
        for k,v in [('orderSource','market'),('totalProfits','-1'),('fee','-.2'),
                    ('baseVolume','1'),('priceAvg','60.9'),('uTime','1200000'),('status','canceled'),('posSide','long')]:
            self.assertIsNone(exchange_close_evidence(row,match,[dict(order,**{k:v})]),k)
        self.assertIsNone(exchange_close_evidence(row,match,[order,dict(order,orderId='c')]))
        partial=dict(row,exit_orders=[dict(id='partial',qty='1',price='59',fee='-.05',totalProfits='1')])
        match=dict(match,gross='0',exit='60')
        order=dict(order,baseVolume='1',fee='-.05',totalProfits='-1')
        self.assertEqual(exchange_close_evidence(partial,match,[order])['reason'],'EXCHANGE_SL')

if __name__=='__main__':unittest.main()
