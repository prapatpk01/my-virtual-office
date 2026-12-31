import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from trading import council_watch_chart as chart
from trading.adaptive_council import Opinion, Decision, LIVE_VERSIONS, VERSIONS

def fixture():
    start=1700000100//900*900
    rows=[]
    for i in range(100):
        o=51000+i*4
        c=o+20 if i%2 else o-10
        rows.append([start+i*900,o,max(o,c)+15,min(o,c)-15,c,100+i])
    ops=[Opinion(LIVE_VERSIONS[0],"TREND","LONG",False,True,True),
         Opinion(LIVE_VERSIONS[1],"SMC92","SHORT",False,True,False),
         Opinion(LIVE_VERSIONS[2],"SMC84","NEUTRAL",False,True,False),
         Opinion(LIVE_VERSIONS[3],"BREAKOUT","LONG",False,False,False),
         Opinion(LIVE_VERSIONS[4],"AUCTION","LONG",True,True,True)]
    vote=Decision("WATCH","WAIT_3_INDEPENDENT","LONG",2,0,"E5",2)
    plans={"E5":dict(side="LONG",entry=51400,sl=51200,tp1=51650,tp2=51650)}
    return rows,ops,vote,plans

class MobileChart(unittest.TestCase):
    def message(self,rows,ops,vote,plans,**kw):
        return chart.make_message("BTC/USDT:USDT",rows,rows[-1][0]+900,ops,plans,vote,None,
           emergency=SimpleNamespace(elevated=True,mode="ELEVATED",reason="SHOCK"),
           checks={"LONG":{"AUCTION":True}},guard="ACCOUNT_DRAWDOWN_COOLDOWN_1111s",
           engine_status={LIVE_VERSIONS[0]:(0,7210)},**kw)

    def test_all_vote_states(self):
        item=self.message(*fixture())
        self.assertEqual(item["kind"],"council_watch_chart")
        cap=item["caption"]
        for expected in ("🟢 ▲ E1 Momentum | LONG","🔴 ▼ E2 SMC | SHORT","⚪ ● E3 Reversal | NEUTRAL","⚫ × E4 Breakout | STALE","🟢 ▲ E5 Auction | LONG","VOTE ONLY 121m","★ STRONG","◇ WEAK","ORIGIN","NO ORDER"):
            self.assertIn(expected,cap)
        self.assertLessEqual(len(cap.encode("utf-16-le"))//2,1024)
        self.assertIsNone(item["opinions"][0]["plan"])
        self.assertEqual(item["opinions"][0]["pause_minutes"],121)
        self.assertEqual(item["opinions"][4]["plan"],(("entry",51400.),("sl",51200.),("tp",51650.)))

    def test_compact_caption_keeps_all_votes_and_plans(self):
        from dataclasses import replace
        from copy import deepcopy
        rows,ops,vote,plans=fixture()
        ops=[replace(o,side="LONG",candidate=True,fresh=True,strong=True) for o in ops]
        plans={o.version:dict(side="LONG",entry=51400,sl=51200,tp1=51600,tp2=51700) for o in ops}
        original=deepcopy(plans)
        item=self.message(rows,ops,vote,plans)
        for i in range(1,6):
            self.assertIn(f"E{i} ",item["caption"])
        self.assertLessEqual(len(item["caption"].encode("utf-16-le"))//2,1024)
        self.assertTrue(all(row["plan"] for row in item["opinions"]))
        self.assertEqual(plans,original)
        self.assertTrue(all(o.candidate for o in ops))

    def test_stale_candles_text_fallback(self):
        rows,ops,vote,plans=fixture()
        item=self.message(rows[-3:],ops,vote,plans)
        self.assertEqual(item["kind"],"text")
        self.assertIn("VOTE ONLY",item["text"])
        self.assertIn("M15 chart unavailable",item["text"])

    def test_render_mobile_and_legacy(self):
        rows,ops,vote,plans=fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/"mobile.png")
            self.assertTrue(chart.render_chart(self.message(rows,ops,vote,plans),path))
            from PIL import Image
            with Image.open(path) as im:self.assertGreater(im.height,im.width)
            legacy=chart.make_message("BTC",rows,rows[-1][0]+900,ops[:3],{},Decision("WAIT","NO_CANDIDATE"),None,shadow=True)
            self.assertTrue(chart.render_chart(legacy,str(Path(tmp)/"legacy.png")))

if __name__=="__main__":unittest.main()
