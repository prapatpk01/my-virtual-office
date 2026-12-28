import sys,unittest,tempfile,logging
from pathlib import Path
from unittest.mock import AsyncMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from bitget_live import Ledger,Transport
from live_leverage_sync import run_sync,requested,FLAG,TOKEN

ENV=dict(PAPER_TRADING='false',EXCHANGE_ID='bitget',BITGET_DEMO='false',**{FLAG:TOKEN})
def row(lev):
    return dict(marginMode='crossed',posMode='hedge_mode',crossedMarginLeverage=str(lev))
class TestSync(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.l=Ledger(self.tmp.name)
        self.ex=type('Ex',(),{})()
        self.lev={'SOLUSDT':10,'CLUSDT':10}
        async def get(params):return {'code':'00000','data':row(self.lev[params['symbol']])}
        async def set_(params):
            self.lev[params['symbol']]=int(params['leverage'])
            return {'code':'00000','data':{}}
        async def config(params):return {'code':'00000','data':[dict(symbol=params['symbol'],minLever='1',maxLever='50')]}
        self.ex.privateMixGetV2MixAccountAccount=AsyncMock(side_effect=get)
        self.ex.privateMixPostV2MixAccountSetLeverage=AsyncMock(side_effect=set_)
        self.ex.publicMixGetV2MixMarketContracts=AsyncMock(side_effect=config)
        self.t=Transport(self.ex,self.l,ENV)
        self.t.snapshot=AsyncMock(return_value={k:[] for k in ('positions','orders','trigger','trailing','protection')})
        self.t.permissions=AsyncMock(return_value={'position_write':True,'withdrawal_write':False})
        self.log=logging.getLogger('test')
    async def asyncTearDown(self):
        self.l.close();self.tmp.cleanup()
    async def test_exact_scope_and_verify(self):
        await run_sync(self.t,self.log)
        self.assertEqual(self.lev,{'SOLUSDT':20,'CLUSDT':20})
        self.assertEqual(self.ex.privateMixPostV2MixAccountSetLeverage.await_count,2)
        for c in self.ex.privateMixPostV2MixAccountSetLeverage.await_args_list:
            self.assertEqual(c.args[0]['leverage'],'20')
            self.assertNotIn('holdSide',c.args[0])
        self.assertEqual(self.l.data['leverage_sync_v1']['SOLUSDT']['status'],'verified')
        await run_sync(self.t,self.log)
        self.assertEqual(self.ex.privateMixPostV2MixAccountSetLeverage.await_count,2)
    async def test_xau_only_scope(self):
        from live_leverage_sync import XAU_TOKEN
        self.lev['XAUUSDT']=10
        self.t.env=dict(ENV,**{FLAG:XAU_TOKEN})
        await run_sync(self.t,self.log)
        self.assertEqual(self.lev,{'SOLUSDT':10,'CLUSDT':10,'XAUUSDT':20})
        self.ex.privateMixPostV2MixAccountSetLeverage.assert_awaited_once()
    async def test_flat_guard(self):
        self.t.snapshot.return_value['positions']=[{}]
        await run_sync(self.t,self.log)
        self.ex.privateMixPostV2MixAccountSetLeverage.assert_not_awaited()
    async def test_contract_limit(self):
        async def limited(params):return {'code':'00000','data':[dict(symbol=params['symbol'],minLever='1',maxLever='10')]}
        self.ex.publicMixGetV2MixMarketContracts.side_effect=limited
        await run_sync(self.t,self.log)
        self.ex.privateMixPostV2MixAccountSetLeverage.assert_not_awaited()
    async def test_timeout_no_retry(self):
        self.ex.privateMixPostV2MixAccountSetLeverage.side_effect=TimeoutError
        await run_sync(self.t,self.log);await run_sync(self.t,self.log)
        self.assertEqual(self.ex.privateMixPostV2MixAccountSetLeverage.await_count,2)
        self.assertEqual(self.l.data['leverage_sync_v1']['CLUSDT']['status'],'unverified')
    async def test_armed_blocks(self):
        self.t.env=dict(ENV,BITGET_LIVE_ARMED='true')
        await run_sync(self.t,self.log)
        self.ex.privateMixPostV2MixAccountSetLeverage.assert_not_awaited()
    def test_explicit_flag(self):
        self.assertTrue(requested(ENV));self.assertFalse(requested(dict(ENV,**{FLAG:''})))
        self.assertFalse(requested(dict(ENV,BITGET_DEMO='true')))
if __name__=='__main__':unittest.main()
