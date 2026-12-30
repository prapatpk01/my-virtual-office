import unittest
from types import SimpleNamespace as NS
import live_log as log
class Display(unittest.TestCase):
    def test_views(self):
        for sym in ['BTC','SOL','XAU','CL']:
            keys=['EMA_V31B','TH_V22','FIB','REGIME','SMC']
            votes=dict(zip(keys,[1,0,-1,1,0]))
            plans=log.Plans()
            plans.details=log.details(sym+'USDT',NS(native_status={},hunter_status={},hunter_signal=None),{},dict(ema200=3618.254748085687),{},dict.fromkeys(keys,'WAIT'),{},plans,(0,0))
            for mode in ('SCAN','HEALTH VOTE','PREVIEW ONLY'):
                msg=log.scan(mode,sym+'/USDT:USDT',1800000000,(100,99.99,100),NS(action='WAIT',reason='NO_CONFIRMED_MAJORITY'),votes,plans)
                self.assertIn('LONG 2 · SHORT 1 · NEUTRAL 2',msg)
                self.assertIn('TH 30M/2H' if sym=='CL' else 'TH 15M/1H',msg)
                self.assertIn('SMC 5M/15M/1H/4H',msg)
                self.assertEqual(len(msg.splitlines()),1)
                self.assertNotIn('None',msg)
                self.assertNotIn('254748',msg)
                self.assertEqual(plans,{})

    def test_health_badges(self):
        for risk,badge in [('LOW','🟢 HEALTHY'),('CAUTION','🟠 WATCH'),('HIGH','🔴 AT RISK'),('CRITICAL','🔴 AT RISK'),('UNKNOWN','🟠 DATA PENDING')]:
            self.assertEqual(log.position_health_badge(risk,'VERIFIED'),badge)
            self.assertTrue(log.position_health_badge(risk,'UNVERIFIED').startswith('🔴'))
        for action,reason,badge in [('HOLD','SUPPORTED','🟢 HEALTHY'),('HOLD','WATCH','🟠 WATCH'),('EXIT','OPPOSITE_MAJORITY','🔴 EXIT'),('WAIT','INVALID_BALLOT','🟠 WATCH')]:
            p=log.Plans()
            d=NS(action=action,reason=reason)
            self.assertIn('[EMA HEALTH VOTE 15M] '+badge,log.scan('HEALTH VOTE','SOL/USDT:USDT',1800000000,(100,99.99,100),d,{},p))
            self.assertNotIn(badge,log.scan('SCAN','SOL/USDT:USDT',1800000000,(100,99.99,100),d,{},p))
