import json, unittest
from trading.engine_guard import status, apply, PAUSE
from trading.adaptive_council import Opinion, LIVE_VERSIONS, entry

A,B,*_=LIVE_VERSIONS
def close(t,engine=A,net=-1,symbol='SOL'):
    return dict(mode='LIVE',event='CLOSE',timestamp=t,position_id=str(t),symbol=symbol,
                council_origin=engine,exchange_round_trip=dict(net_pnl=net,exchange_position_id=str(t)))

class Guard(unittest.TestCase):
    def test_cross_asset_and_restart(self):
        events=[close(86500,symbol='BTC'),close(86200,B,1),close(86000),close(86500,symbol='BTC')]
        for now in (86500,86501,86500+PAUSE-1):
            state=status(json.loads(json.dumps(events)),now)
            self.assertEqual(state[A],(0,86500+PAUSE-now))
            self.assertEqual(state[B],(0,0))
        self.assertEqual(status(events,86500+PAUSE)[A],(0,0))
        self.assertEqual(status(events+[close(110000)],110001)[A],(1,0))

    def test_reset_and_pending(self):
        for net in (0,2):
            self.assertEqual(status([close(1),close(2,net=net),close(3)],4)[A],(1,0))
        events=[close(1),dict(close(2),mode='PAPER'),dict(close(3),event='PARTIAL'),close(4,net=None)]
        self.assertEqual(status(events,10)[A],(1,0))
        events[-1]=close(4)
        self.assertEqual(status(events,10)[A][1],PAUSE-6)

    def test_vote_only(self):
        state=status([close(1),close(2)],3)
        for alternate in (True,False):
            ops=[Opinion(k,k,'LONG' if i<3 else 'NEUTRAL',i==0 or (i==1 and alternate)) for i,k in enumerate(LIVE_VERSIONS)]
            plans={A:1,B:2}
            votes=apply(ops,plans,state)
            self.assertTrue(votes[0].strong and votes[0].fresh)
            self.assertNotIn(A,plans)
            result=entry(votes)
            if alternate:self.assertEqual((result.action,result.origin,result.support),('PASS',B,3))
            else:self.assertEqual(result.action,'WAIT')
