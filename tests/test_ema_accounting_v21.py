"""Offline tests for EMA accounting; no credentials or exchange orders."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"ema_hybrid_bot"))
from accounting_v21 import (fee_schedule, fill_metadata, funding_delta, settle_funding,
                             record_size_change, account_snapshot, entry_size)
from bitget_preflight import read_position_ledger


class AccountingTests(unittest.IsolatedAsyncioTestCase):
    def test_fees(self):
        self.assertEqual(fee_schedule("bitget", {}), (0.0006, 0.0002))
        self.assertEqual(fee_schedule("okx", {}), (0.0005, 0.0002))
        with self.assertRaises(ValueError):
            fee_schedule("bitget", {"EMA_PAPER_TAKER_FEE": "nan"})
        fill = fill_metadata(NS(fee_cost=.24), 100, 4, 20, "bitget", .0006)
        self.assertEqual(fill["open_fee"], .24)
        self.assertEqual(fill["margin_usd"],20)
        self.assertEqual(fill_metadata(NS(fee_cost=0),100,4,20,"bitget",0)["open_fee"],0)

    def test_funding_direction_timeline_and_dedupe(self):
        rows = [{"timestamp":t,"fundingRate":.001} for t in (10,20,30,40)]
        timeline = [[10,4],[25,1]]
        self.assertEqual(funding_delta(rows,10,30,{"20":.4},timeline,100,"long"),{"30":.1})
        self.assertEqual(funding_delta(rows,10,30,{},timeline,100,"short"),{"20":-.4,"30":-.1})

    async def test_funding_restart_no_duplicate(self):
        api=NS(fetch_funding_rate_history=AsyncMock(return_value=[{"timestamp":2000,"fundingRate":.001}]))
        pos={"side":"long","accounting_version":"V2.1","opened_ms":1000,"initial_amount":4}
        p={"amount":4,"entry":100}
        bot=NS(cfg=NS(exchange_id="bitget"),client=NS(_paper_positions={"BTC||long":p},_paper_balance={"USDT":200},_exchange=api),_save_paper_account=Mock())
        with patch("accounting_v21.time.time",return_value=3):
            await settle_funding(bot,"BTC",pos,True)
            await settle_funding(bot,"BTC",pos,True)
        self.assertAlmostEqual(bot.client._paper_balance["USDT"],199.6)
        self.assertAlmostEqual(pos["funding_fee"],.4)
        self.assertEqual(pos["funding_event_count"],1)
        p["amount"]=1
        with patch("accounting_v21.time.time",return_value=4):
            record_size_change(bot,"BTC",pos,1)
        api.fetch_funding_rate_history.return_value.append({"timestamp":5000,"fundingRate":.001})
        with patch("accounting_v21.time.time",return_value=6):
            await settle_funding(bot,"BTC",pos,True)
        self.assertAlmostEqual(bot.client._paper_balance["USDT"],199.5)
        self.assertAlmostEqual(pos["funding_fee"],.5)
        api.fetch_funding_rate_history.side_effect=RuntimeError()
        with patch("accounting_v21.time.time",return_value=7):
            await settle_funding(bot,"BTC",pos,True)
        self.assertIn("INCOMPLETE",pos["funding_source"])

    async def test_margin_and_missing_quote(self):
        client=NS(_paper_positions={"BTC||long":{"amount":4,"entry":100}},
                  fetch_balance_usdt=AsyncMock(return_value=200),fetch_ticker=AsyncMock(return_value={"info":{"markPrice":101},"last":99}))
        bot=NS(client=client,cfg=NS(leverage=20,margin_per_position_usd=20),state={"ETH":{"pending":{"margin_usd":20}}})
        a=await account_snapshot(bot)
        self.assertEqual(a["equity"],204)
        self.assertEqual(a["available"],164)
        client.fetch_ticker.side_effect=ValueError()
        self.assertIsNone((await account_snapshot(bot))["available"])

    async def test_min_notional(self):
        bot=NS(client=NS(quantize_amount=AsyncMock(return_value=(1,.01)),_exchange=NS(market=lambda _:{"info":{"minTradeUSDT":"5"},"limits":{}})))
        self.assertEqual(await entry_size(bot,"BTC",.02,100),0)
        self.assertEqual(await entry_size(bot,"BTC",.02,500),.01)

    async def test_ledger_read_only_and_no_double_count(self):
        env={"PAPER_TRADING":"true","BITGET_API_KEY":"fake","BITGET_API_SECRET":"fake","BITGET_API_PASSPHRASE":"fake"}
        row={"marginCoin":"USDT","positionId":"a","netProfit":"1.2"}
        api=NS(privateMixGetV2MixPositionHistoryPosition=AsyncMock(return_value={"code":"00000","data":{"list":[row,row]}}),close=AsyncMock())
        result=await read_position_ledger(env,factory=lambda _:api,now_ms=1000000000)
        self.assertEqual(result["status"],"ok")
        self.assertEqual(result["count"],1)
        self.assertAlmostEqual(float(result["net"]),1.2)
        api.privateMixGetV2MixPositionHistoryPosition.assert_awaited_once()
        api.close.assert_awaited_once()
        env["PAPER_TRADING"]="false"
        result=await read_position_ledger(env,factory=lambda _:self.fail("must not create client"))
        self.assertEqual(result["status"],"skipped")


if __name__ == "__main__":
    unittest.main()
