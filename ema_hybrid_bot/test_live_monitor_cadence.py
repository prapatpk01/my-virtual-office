import ast,asyncio,logging,time,unittest
from pathlib import Path
from types import SimpleNamespace
import pandas as pd

tree=ast.parse(Path('live_runtime.py').read_text())
cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Runner')
cl.body=[n for n in cl.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name in {'locked_scan_preview','position_health_log','_display_number'}]
def clz(ns):
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cl],type_ignores=[])),'test','exec'),ns)
    return ns['Runner']
class T(unittest.IsolatedAsyncioTestCase):
    async def test_preview_does_not_mutate(self):
        async def frames(*args):return (None,None,None,None,15,60)
        async def ticker(*args):return {'last':1,'bid':1,'ask':1}
        def evaluate(view,data_symbol,data,ticker,asof,st,secondary):
            st['test']=2;return None
        pr=SimpleNamespace(frames=frames,quote=lambda x:(1,1,1),evaluate=evaluate,scan_details=lambda *x:('fixture',),is_selective=lambda x:False,_number=lambda x,n:str(x))
        ns={'LOG':logging.getLogger('test'),'asyncio':asyncio,'pd':pd,'pr':pr,'live_xau':SimpleNamespace(SYMBOL='XAU'),'time':time}
        bot=clz(ns)();bot.core=SimpleNamespace(EMAHybridProStrategy=lambda:object());bot.active_policy='test';bot.symbols=['BTC'];bot.data={'states':{'BTC':{'test':1}}}
        bot.t=SimpleNamespace(ex=SimpleNamespace(fetch_ticker=ticker))
        with self.assertLogs('test',level='INFO') as capture:await bot.locked_scan_preview(900)
        self.assertIn('ENTRY LOCKED | NO ORDER',capture.output[0]);self.assertEqual(bot.data['states']['BTC']['test'],1)
    async def test_no_health_for_flat(self):
        pr=SimpleNamespace(_number=lambda x,n:str(x))
        ns={'LOG':logging.getLogger('test'),'asyncio':asyncio,'pd':pd,'pr':pr,'time':time}
        bot=clz(ns)();bot.data={'positions':{}};bot.position_health_log({});first=bot._health_bucket;bot.position_health_log({});self.assertEqual(bot._health_bucket,first)
if __name__=='__main__':unittest.main()
