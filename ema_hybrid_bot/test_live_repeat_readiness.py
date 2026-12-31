import unittest
from types import SimpleNamespace as NS
from live_readiness import owned_protected

class Readiness(unittest.TestCase):
    def test_repeat_owned_leg(self):
        key='BTC/USDT:USDT'
        env={'EMA_LIVE_PILOT':'true','MAX_POSITIONS':'2'}
        p=dict(market='BTCUSDT',side='long',qty='0.0054',sl='50663.9',entry_order='confirmed')
        state=dict(positions={key:p},pending=None,pilot_halted=True,pilot_attempted_markets=[])
        transport=NS(ledger=NS(data=state))
        pos=dict(symbol='BTCUSDT',holdSide='long',marginCoin='USDT',marginMode='crossed',posMode='hedge_mode',leverage='20',total='0.0054')
        sl=dict(symbol='BTCUSDT',posSide='long',planType='loss_plan',orderId='SL',planStatus='not_trigger',marginCoin='USDT',triggerType='fill_price',triggerPrice='50663.9',orderType='market',size='0.0054',executePrice='0')
        snap=dict(positions=[pos],protection=[sl],orders=[],trigger=[],trailing=[])
        self.assertTrue(owned_protected(transport,snap,env))
        for change in (dict(entry_order=None),dict(emergency_exit=True),dict(needs_lock=True),dict(qty='.004'),dict(sl='50600')):
            state['positions'][key]=dict(p,**change)
            self.assertFalse(owned_protected(transport,snap,env),change)
        state['positions'][key]=p
        for change in (dict(orders=[{}]),dict(protection=[]),dict(positions=[pos,dict(pos,symbol='SOLUSDT')]),dict(protection=[sl,dict(sl,orderId='other')])):
            self.assertFalse(owned_protected(transport,dict(snap,**change),env),change)
        state['pending']={'kind':'open'}
        self.assertFalse(owned_protected(transport,snap,env))

if __name__=='__main__': unittest.main()
