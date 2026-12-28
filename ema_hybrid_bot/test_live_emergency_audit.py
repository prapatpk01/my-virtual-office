import copy
import unittest
from live_emergency_audit import classify,matching_plans,audit_closed_emergency
P={'market':'XAUUSDT','side':'short','entry':'3600','sl':'3630','initial_qty':'0.09','fill_risk_usdt':'3.1','planned_risk_usdt':'2.84','emergency_reason':'SL_OR_FILL_INVALID','emergency_exit':True,'entry_order':'fixture','opened_at':1000,'closed_at':1015,'exit_orders':[{'price':'3601'}]}
class Tests(unittest.IsolatedAsyncioTestCase):
 def test_reasons(self):
  self.assertEqual(classify(P),'SL_OR_EXECUTION_QUALITY_NOT_DISTINGUISHED')
  self.assertEqual(classify(dict(P,fill_risk_usdt='5.1')),'POST_FILL_RISK_EXCEEDED')
  self.assertEqual(classify(dict(P,sl='3599')),'FILL_STOP_GEOMETRY_INVALID')
  self.assertEqual(classify(dict(P,fill_risk_usdt=None)),'POST_FILL_RISK_UNKNOWN')
 def test_history_match(self):
  row=dict(symbol='XAUUSDT',planType='loss_plan',posSide='short',size='.09',triggerPrice='3630',cTime='1002000')
  self.assertEqual(matching_plans([row],P),[row])
  self.assertEqual(matching_plans([dict(row,posSide='long')],P),[])
  self.assertEqual(matching_plans([dict(row,cTime='900000')],P),[])
  self.assertEqual(matching_plans([dict(row,size='.08')],P),[])
 def test_truncated(self):
  self.assertEqual(matching_plans([{}]*100,P),[])
 async def test_read_only_and_no_mutation(self):
  class X:
   def __init__(self):self.calls=[]
   async def privateMixGetV2MixOrderDetail(self,params):
    self.calls.append('GET_detail');return {'code':'00000','data':dict(orderId='fixture',symbol='XAUUSDT',presetStopLossPrice='3630')}
   async def privateMixGetV2MixOrderOrdersPlanHistory(self,params):
    self.calls.append('GET_plan_history');return {'code':'00000','data':{'entrustedList':[]}}
  state=dict(pilot_halted=True,positions={},pending=None,closed=[P]);old=copy.deepcopy(state);x=X()
  with self.assertLogs('ema_emergency_audit',level='INFO') as logs:await audit_closed_emergency(state,x)
  self.assertEqual(state,old);self.assertEqual(x.calls,['GET_detail','GET_plan_history'])
  self.assertIn('lock retained',logs.output[0])
 async def test_not_locked_or_not_flat_skips(self):
  class X:pass
  await audit_closed_emergency(dict(pilot_halted=False,positions={},pending=None,closed=[P]),X())
  await audit_closed_emergency(dict(pilot_halted=True,positions={'XAU':{}},pending=None,closed=[P]),X())
if __name__=='__main__':unittest.main()
