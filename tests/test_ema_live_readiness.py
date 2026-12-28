import sys
import unittest
from pathlib import Path
from decimal import Decimal
from unittest.mock import AsyncMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ema_hybrid_bot'))
from live_readiness import audit, configured_symbols, audit_xau
from bitget_live import Transport

class Readiness(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ex=type('Exchange',(),{})()
        self.ex.privateSpotGetV2SpotAccountInfo=AsyncMock(return_value={'code':'00000','data':{'authorities':['coow','cpow'],'userId':'SECRET'}})
        self.ex.privateMixGetV2MixAccountAccount=AsyncMock(return_value={'code':'00000','data':{'marginMode':'crossed','posMode':'hedge_mode','crossedMarginLeverage':'20'}})
        self.t=Transport(self.ex,None,{})
        self.snap={k:[] for k in ('positions','orders','trigger','trailing','protection')}
        self.snap['balance']={'funded':True,'cross_available':Decimal('100')}
    async def test_supported_account_flat(self):
        result=await audit(self.t,self.snap,True,{})
        self.assertTrue(result['readiness_ok'])
        self.assertNotIn('SECRET',str(result))
        self.assertEqual(self.ex.privateMixGetV2MixAccountAccount.await_count,3)
    async def test_wrong_leverage_blocks(self):
        self.ex.privateMixGetV2MixAccountAccount.return_value['data']['crossedMarginLeverage']='10'
        self.assertFalse((await audit(self.t,self.snap,True,{}))['readiness_ok'])
    async def test_read_only_key_blocks(self):
        self.ex.privateSpotGetV2SpotAccountInfo.return_value['data']['authorities']=['coor','cpor']
        self.assertFalse((await audit(self.t,self.snap,True,{}))['readiness_ok'])
    async def test_withdrawal_permission_blocks(self):
        self.ex.privateSpotGetV2SpotAccountInfo.return_value['data']['authorities'].append('wwow')
        self.assertFalse((await audit(self.t,self.snap,True,{}))['readiness_ok'])
    async def test_unknown_permissions(self):
        self.ex.privateSpotGetV2SpotAccountInfo.side_effect=TimeoutError
        result=await audit(self.t,self.snap,True,{})
        self.assertFalse(result['readiness_ok'])
        self.assertEqual(result['permission_error'],'TimeoutError')
        self.assertTrue(all(x['ready'] for x in result['symbols'].values()))
    async def test_volume_or_exposure_blocks(self):
        self.assertFalse((await audit(self.t,self.snap,False,{}))['readiness_ok'])
        self.snap['positions'].append({})
        self.assertFalse((await audit(self.t,self.snap,True,{}))['readiness_ok'])
    async def test_verified_owned_leg_allows_two_slots_not_foreign(self):
        from types import SimpleNamespace
        from test_ema_live_lifecycle import position,snap
        p=position();self.t.ledger=SimpleNamespace(data={'positions':{'BTC/USDT:USDT':p},'pilot_attempted_markets':['BTCUSDT'],'pending':None})
        e={'EMA_LIVE_PILOT':'true','MAX_POSITIONS':'2'}
        snapshot=snap(p);snapshot['balance']=self.snap['balance']
        report=await audit(self.t,snapshot,True,e)
        self.assertTrue(report['owned_protected']);self.assertTrue(report['readiness_ok']);self.assertFalse(report['flat'])
        snapshot['protection']=[]
        self.assertFalse((await audit(self.t,snapshot,True,e))['readiness_ok'])
        snapshot=snap(p);snapshot['balance']=self.snap['balance'];snapshot['orders']=[{}]
        self.assertFalse((await audit(self.t,snapshot,True,e))['readiness_ok'])
    async def test_insufficient_margin(self):
        self.snap['balance']['cross_available']=Decimal('10')
        self.assertFalse((await audit(self.t,self.snap,True,{}))['readiness_ok'])
    async def test_xau_probe_is_read_only(self):
        from unittest.mock import Mock
        self.ex.load_markets=AsyncMock(return_value={'XAU/USDT:USDT':{'active':True,'linear':True,'swap':True,'settle':'USDT'}})
        self.ex.publicMixGetV2MixMarketContracts=AsyncMock(return_value={'code':'00000','data':[{'symbol':'XAUUSDT','minLever':'1','maxLever':'50','symbolStatus':'normal'}]})
        self.assertTrue((await audit_xau(self.t,Mock()))['ready'])
        self.ex.privateMixGetV2MixAccountAccount.return_value['data']['crossedMarginLeverage']='10'
        r=await audit_xau(self.t,Mock())
        self.assertFalse(r['ready'])
        self.assertEqual(r['leverage'],'10')
    def test_scope(self):
        self.assertEqual(configured_symbols({'SYMBOLS':' XAU/USDT:USDT,BTC/USDT:USDT, SOL/USDT:USDT'}),('BTC/USDT:USDT','SOL/USDT:USDT'))

if __name__=='__main__':unittest.main()
