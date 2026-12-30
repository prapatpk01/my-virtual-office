import unittest
from run_bot import live_loss_guard

def event(**kwargs):
    return dict(dict(symbol='SOL',mode='LIVE',event='CLOSE',timestamp=86300,pnl=-3,position_id='p'),**kwargs)

class TestGuard(unittest.TestCase):
    def test_expiry_restart_midnight(self):
        for now in [86300,87000,93499]:
            self.assertTrue(live_loss_guard('SOL',[event()],now,100,110).startswith('SYMBOL_LOSS_COOLDOWN'))
        self.assertEqual(live_loss_guard('SOL',[event()],93500,100,110),'PASS')
    def test_other_symbols(self):
        self.assertEqual(live_loss_guard('BTC',[event()],86400,96,100),'PASS')
    def test_partial_and_paper(self):
        for rows in ([event(event='PARTIAL')],[event(mode='PAPER')],[event(event='PARTIAL',pnl=4),event()]):
            self.assertEqual(live_loss_guard('SOL',rows,86400,98,100),'PASS')
    def test_verified_overrides_estimate(self):
        row=event(exchange_round_trip=dict(net_pnl=1,gross_pnl=2,fees_usdt=1,funding_usdt=0))
        self.assertEqual(live_loss_guard('SOL',[row],86400,100,100),'PASS')
    def test_account_emergency(self):
        self.assertEqual(live_loss_guard('BTC',[],86400,85,100),'ACCOUNT_DRAWDOWN_GUARD')
