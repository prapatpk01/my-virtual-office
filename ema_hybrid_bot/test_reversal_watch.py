import ast
import logging
import unittest
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock
import pandas as pd
import five_vote as fv

TS=9600
def series(held=1, mode='confirm'):
    x=pd.DataFrame([[100,100.5,99.5,100,100]]*45,
        columns=['open','high','low','close','volume'],
        index=pd.date_range(end=pd.Timestamp(TS-300,unit='s',tz='UTC'),periods=45,freq='5min'),dtype=float)
    x.iloc[-2]=[100,100.2,97.7,97.8,200]
    x.iloc[-1]=[97.8,98.0,97.2,97.3,110]
    if mode=='wick':x.iloc[-2]=[100,100.2,97.7,99.9,200]
    if mode=='recover':x.iloc[-1]=[97.8,100.2,97.7,100,150]
    if mode=='lowvol':x.iloc[-2,4]=100
    if mode=='single':
        x.iloc[-1]=x.iloc[-2].copy()
        x.iloc[-2]=[100,100.5,99.5,100,100]
    if held==-1:
        x[['open','close']]=200-x[['open','close']]
        hi=200-x.low.copy();lo=200-x.high.copy()
        x['high']=hi;x['low']=lo
    return x

class ReversalWatch(unittest.TestCase):
    def test_mirror_and_reclaim(self):
        for held in (1,-1):
            for mode,result in [('confirm','CONFIRMED'),('wick','NONE'),('recover','RECOVERED'),('lowvol','NONE'),('single','WATCH')]:
                x=series(held,mode)
                w=fv.reversal_watch(x,TS,TS-900,held)
                self.assertEqual(w.state,result,(held,mode))
                price=97.3 if held==1 else 102.7
                self.assertEqual(w.still_adverse((price,price-.01,price+.01)),result=='CONFIRMED')
                self.assertFalse(w.still_adverse((100,99.99,100.01)))
                self.assertFalse(w.still_adverse((price,price-.3,price+.3)))

    def test_open_bar_and_data_gap(self):
        x=series()
        expected=fv.reversal_watch(x,TS,TS-900,1)
        x.loc[pd.Timestamp(TS,unit='s',tz='UTC')]=[200,300,1,200,999999]
        self.assertEqual(fv.reversal_watch(x,TS,TS-900,1),expected)
        self.assertNotEqual(fv.reversal_watch(x,TS,TS-500,1).state,'CONFIRMED')
        with self.assertRaises(ValueError):fv.reversal_watch(x.drop(x.index[-8]),TS,TS-900,1)

    def test_fast_poll_all_engines_real_inputs(self):
        import numpy as np
        import primary_runtime as pr
        ts=1798502400//14400*14400+300
        def frame(n):
            t=pd.date_range(end=pd.Timestamp(ts//(n*60)*(n*60),unit='s',tz='UTC'),periods=301,freq=f'{n}min')
            c=100+np.sin(np.arange(len(t))*.2)
            return pd.DataFrame(dict(open=c-.1,high=c+.5,low=c-.6,close=c,volume=120.),index=t)
        frames=list(map(frame,[5,15,60,240]))
        m,h=[x.iloc[:-1] for x in frames[1:3]]
        pair=pr.evaluate(NS(strat=NS()),"BTC/USDT:USDT",(m,h,m,h,15,60),dict(last=100,bid=99.99,ask=100.01),ts//900*900,{},True)
        self.assertEqual(set(fv.evaluate(pair,'BTCUSDT',frames,ts,99.99,100.01,held=1)[1]),set(fv.NAMES))
        with self.assertRaises(ValueError):fv.evaluate(pair,'BTCUSDT',frames,ts,99.99,100.01)

class FastExit(unittest.IsolatedAsyncioTestCase):
    async def test_real_manager_requires_majority_and_live_price(self):
        tree=ast.parse(Path(__file__).with_name('live_runtime.py').read_text())
        method=next(x for x in ast.walk(tree) if isinstance(x,ast.AsyncFunctionDef) and x.name=='manage')
        for mode,majority,recover,exit_expected in (
                ('confirm',True,False,True),('confirm',False,False,False),
                ('confirm',True,True,False),('recover',True,False,False),('single',True,False,False)):
            votes=dict(zip(fv.NAMES,[-1,-1,-1 if majority else 0,0,0]))
            pr=NS(quote=lambda t:t,frames=AsyncMock(),evaluate=Mock())
            poll=AsyncMock(return_value=(fv.Decision('EXIT','TEST'),votes,{}))
            env=dict(pr=pr,five_vote=NS(poll=poll,decide=fv.decide,reversal_watch=fv.reversal_watch),
                     time=NS(time=lambda:TS+1),LOG=logging.getLogger(),positive=Decimal,Decimal=Decimal,
                     new_client_oid=lambda:'mock')
            exec(compile(ast.Module([method],type_ignores=[]),'manager','exec'),env)
            p=dict(side='long',market='SOLUSDT',strategy_version='FIVE_V1',opened_at=TS-900,qty='1',
                   fixed_targets=True,trimmed=False,exit_orders=[],tp1=105,tp2=110,sl=95)
            t=Mock(snapshot=AsyncMock(),order=AsyncMock(return_value=(Decimal('1'),97.3,'mock')))
            t.ex.fetch_ticker=AsyncMock(side_effect=[(97.3,97.29,97.31),
                    (100,99.99,100.01) if recover else (97.3,97.29,97.31)])
            t.confirmed_fill_metadata.return_value={}
            bot=Mock(t=t,data=dict(positions={'SOL':p},states={},closed=[]))
            bot._frame=AsyncMock(return_value=series(mode=mode))
            bot.positions.return_value={}
            await env['manage'](bot,'SOL',p,{})
            self.assertEqual(t.order.await_count,int(exit_expected),(mode,majority,recover))
            self.assertEqual(poll.await_count,int(mode=='confirm'))
            if exit_expected:self.assertEqual(t.order.await_args.kwargs['reason'],'HEALTH_EXIT')
