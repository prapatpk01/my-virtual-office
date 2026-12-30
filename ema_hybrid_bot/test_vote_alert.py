import unittest,ast
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pandas as pd
import numpy as np
from live_trade_chart import caption,render
from vote_alert import LABELS

class Alerts(unittest.TestCase):
    def test_separate_photos(self):
        src=Path(__file__).with_name('live_runtime.py').read_text()
        method=next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=='vote_chart')
        env={}
        exec(compile(ast.Module([method],type_ignores=[]),'alerts','exec'),env)
        c=100+np.sin(np.arange(250))
        frame=pd.DataFrame(dict(open=c,close=c+.1,high=c+.4,low=c-.4,volume=100),index=pd.date_range('2026-01-01',periods=250,freq='15min',tz='UTC'))
        bot=Mock()
        args=(bot,'BTC/USDT:USDT',[frame],dict(zip(LABELS,[1,1,-1,0,1])),{'SMC':98},NS(native_status={},hunter_status={}),NS(action='ENTER',selected='SMC'),1798502400)
        pos=dict(engine='SMC',side='long',entry=100,qty='1',sl=98,tp1=102.44,tp2=103.36,fill_risk_usdt=2.14)
        env['vote_chart'](*args)
        env['vote_chart'](*args,pos)
        calls=bot.telegram.notify_chart.call_args_list
        self.assertEqual(len(calls),2)
        for i,call in enumerate(calls):
            a=call.args
            msg=caption(*a[1:])
            self.assertLess(len(msg.encode('utf-16-le'))//2,1024)
            self.assertIn('Long 3/5',msg)
            for label in LABELS.values():self.assertIn(label,msg)
            self.assertEqual(a[3],['CANDIDATE VOTE','ENTRY FILL'][i])
            self.assertEqual('Fill 100' in msg,bool(i))
            self.assertEqual('ยังไม่ได้เปิด' in msg,not i)
            self.assertTrue(render(*a).startswith(b'\x89PNG'))
        self.assertNotIn('vote_text',pos)
        env['vote_chart'](*args,dict(pos,emergency_exit=True,emergency_reason='SL_NOT_VERIFIED'))
        a=bot.telegram.notify_chart.call_args.args
        self.assertIn('SL_NOT_VERIFIED',caption(*a[1:]))
        self.assertNotIn('✓',caption(*a[1:]))
        self.assertTrue(render(*a).startswith(b'\x89PNG'))
        self.assertIn('def fill_chart(',src)
        self.assertLess(src.index('self.t.commit();LOG.info(\'[LIVE FILLED]'),src.rindex('result,d,asof,p)'))

    def test_candidate_panel_is_not_fill_chart(self):
        from unittest.mock import patch
        from matplotlib.figure import Figure
        from vote_alert import report
        original=Figure.savefig
        frames=[]
        def inspect(fig,*args,**kwargs):
            frames.append((len(fig.axes),[t.get_text() for a in fig.axes for t in a.texts],
                           [l.get_label() for a in fig.axes for l in a.lines]))
            return original(fig,*args,**kwargs)
        c=100+np.sin(np.arange(250))
        df=pd.DataFrame(dict(open=c,close=c+.1,high=c+.4,low=c-.4,volume=100),
                        index=pd.date_range('2026-01-01',periods=250,freq='15min',tz='UTC'))
        votes=dict(zip(LABELS,[1,1,0,1,-1]))
        info=report(votes,{'TH_V22':98},NS(native_status={},hunter_status={}),
                    NS(action='ENTER',selected='TH_V22',reason='MAJORITY'),1798502400)
        p=dict(info,side='long',reference=100,entry=100,qty='1',sl=98,tp1=102.44,tp2=104,engine='TH_V22')
        with patch.object(Figure,'savefig',inspect):
            render(df,'SOL/USDT:USDT',p,'CANDIDATE VOTE','15m')
            render(df,'SOL/USDT:USDT',p,'ENTRY FILL','15m')
        self.assertEqual(frames[0][0],4)
        self.assertIn('NO ORDER PLACED',frames[0][1])
        self.assertIn('SELECTED PLAN',frames[0][1])
        self.assertIn('3/5',frames[0][1])
        self.assertIn('1/5',frames[0][1])
        self.assertTrue(any('Reference close' in x for x in frames[0][2]))
        self.assertFalse(any('SL planned' in x or 'ORDER DETAIL' in x for x in frames[0][2]))
        self.assertEqual(frames[1][0],3)
        self.assertTrue(any('SL planned' in x for x in frames[1][2]))
        self.assertNotIn('NO ORDER PLACED',frames[1][1])
