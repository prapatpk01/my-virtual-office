import unittest
from itertools import product
from types import SimpleNamespace as NS
import five_vote as fv
import pandas as pd
import numpy as np

class Consensus(unittest.TestCase):
    def test_all_ballots(self):
        for vals in product((-1,0,1),repeat=5):
            votes=dict(zip(fv.NAMES,vals))
            self.assertEqual(fv.decide(votes,{}).action,'WAIT')
            for side in (-1,1):
                health=fv.decide(votes,{},side)
                self.assertEqual(health.action=='EXIT',vals.count(-side)>=3)
                for name in fv.NAMES:
                    entry=fv.decide(votes,{name:100})
                    self.assertEqual(entry.side==side,votes[name]==side and vals.count(side)>=(3 if name=='EMA_V31B' else 4))
                self.assertEqual(fv.decide(votes,{},side,'SHOCK').action,'WAIT')

    def test_chief_priority_all_candidate_subsets(self):
        order=('EMA_V31B','TH_V22','REGIME','FIB','SMC')
        for vals in product((-1,0,1), repeat=5):
            votes=dict(zip(fv.NAMES,vals))
            for flags in product((False,True), repeat=5):
                plans={name:100+i for i,(name,yes) in enumerate(zip(order,flags)) if yes}
                valid=[k for k in order if k in plans and votes[k] and vals.count(votes[k]) >= (3 if k==order[0] else 4)]
                result=fv.decide(votes,plans)
                if valid:
                    self.assertEqual((result.action,result.selected,result.side,result.stop),
                                     ('ENTER',valid[0],votes[valid[0]],plans[valid[0]]))
                else:
                    self.assertEqual(result.action,'WAIT')
                self.assertEqual(fv.decide(votes,plans,veto='DATA_OR_SHOCK').action,'WAIT')

    def test_real_uploads(self):
        ts=1798502400//14400*14400
        def frame(n):
            t=pd.date_range(end=pd.Timestamp(ts,unit='s',tz='UTC'),periods=301,freq=f'{n}min')
            c=100+np.sin(np.arange(len(t))*.2)
            return pd.DataFrame(dict(open=c-.1,high=c+.5,low=c-.6,close=c,volume=120.),index=t)
        frames=list(map(frame,[5,15,60,240]))
        import primary_runtime as pr
        m,h=[x.iloc[:-1] for x in frames[1:3]]
        pair=pr.evaluate(NS(strat=NS()),"BTC/USDT:USDT",(m,h,m,h,15,60),dict(last=100,bid=99.99,ask=100.01),ts,{},True)
        self.assertTrue(all(v.ready for v in pair.votes))
        def run():return fv.evaluate(pair,'BTCUSDT',frames,ts,99.99,100.01)
        a=run()
        self.assertEqual(len(a[1]),5)
        frames[0].iloc[-1,0]=9999
        self.assertEqual(run(),a)
        frames[0]=frames[0].iloc[:-2]
        with self.assertRaises(ValueError):run()

    def test_xau_five(self):
        ts=1798502400//14400*14400
        def frame(n):
            t=pd.date_range(end=pd.Timestamp(ts,unit='s',tz='UTC'),periods=301,freq=f'{n}min')
            c=100+np.sin(np.arange(len(t))*.2)
            return pd.DataFrame(dict(open=c-.1,high=c+.5,low=c-.6,close=c,volume=120.),index=t)
        frames=list(map(frame,[5,15,60,240]))
        import primary_runtime as pr
        m,h=[x.iloc[:-1] for x in frames[1:3]]
        pair=pr.evaluate(NS(strat=NS()),"XAU/USDT:USDT",(m,h,m,h,15,60),dict(last=100,bid=99.99,ask=100.01),ts,{},True)
        self.assertTrue(all(v.enabled and v.ready for v in pair.votes))
        self.assertNotEqual(pair.hunter_status.get('reason'),'SYMBOL_DISABLED')
        self.assertEqual(set(fv.evaluate(pair,'XAUUSDT',frames,ts,99.99,100.01,held=-1)[1]),set(fv.NAMES))
        def run():return fv.evaluate(pair,'XAUUSDT',frames,ts,99.99,100.01)
        a=run()
        self.assertEqual(len(a[1]),5)
        frames[0].iloc[-1,0]=9999
        self.assertEqual(run(),a)
        frames[0]=frames[0].iloc[:-2]
        with self.assertRaises(ValueError):run()

    def test_remaining_close(self):
        # Isolate the actual manager method without importing exchange clients.
        import ast, asyncio, logging
        from pathlib import Path
        from decimal import Decimal
        from unittest.mock import AsyncMock,Mock
        tree=ast.parse(Path(__file__).with_name('live_runtime.py').read_text())
        method=next(x for x in ast.walk(tree) if isinstance(x,ast.AsyncFunctionDef) and x.name=='manage')
        quote=(100.,99.99,100.01)
        pr=NS(quote=lambda t:quote,frames=AsyncMock(),evaluate=Mock())
        poll=AsyncMock()
        env=dict(pr=pr,five_vote=NS(poll=poll,decide=fv.decide),time=NS(time=lambda:9001),
                 live_xau=NS(ENGINE='XAU',xp=NS(RR=1.35)),apply_late_history=lambda *_:False,
                 LOG=logging.getLogger(),positive=Decimal,Decimal=Decimal,new_client_oid=lambda:'mock')
        exec(compile(ast.Module([method],type_ignores=[]),'manager','exec'),env)
        for side in ('long','short'):
            for trimmed in (True,False):
                for action in ('HOLD','EXIT','WAIT'):
                    qty=Decimal('0.3' if trimmed else '1')
                    p=dict(side=side,market='BTCUSDT',engine='SMC',strategy_version='FIVE_V1',
                           opened_at=8500,qty=str(qty),trimmed=trimmed,exit_orders=[],
                           tp1=105 if side=='long' else 95,tp2=110 if side=='long' else 90)
                    t=Mock()
                    t.ex.fetch_ticker=AsyncMock()
                    t.snapshot=AsyncMock()
                    t.order=AsyncMock(return_value=(qty,100,'mock'))
                    t.confirmed_fill_metadata.return_value={}
                    bot=Mock(t=t,data=dict(positions={'BTC':p},states={},closed=[]))
                    bot.positions.return_value={}
                    poll.return_value=(fv.Decision(action,'TEST'),dict(zip(fv.NAMES,([-1 if side=='long' else 1]*3+[0,0]))), {})
                    asyncio.run(env['manage'](bot,'BTC',p,{}))
                    if action=='EXIT':
                        t.order.assert_awaited_once_with('BTCUSDT',side,'close',qty,'mock',reason='HEALTH_EXIT')
                        self.assertEqual(bot.data['closed'][0]['reason'],'HEALTH_EXIT')
                    else:
                        asyncio.run(env['manage'](bot,'BTC',p,{}))
                        t.order.assert_not_awaited()
        self.assertEqual(poll.await_count,12)
