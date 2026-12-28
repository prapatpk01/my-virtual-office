"""Operator-run DEMO-only trial. No real order or production bot mutation."""
import argparse, json, os
from demo_execution import DemoHTTP, Ledger, ExecutionTrial, Plan, snapshot, flat, Blocked
def main():
    p=argparse.ArgumentParser(description="Bitget DEMO execution certification. Never uses REAL funds.")
    p.add_argument("--ledger",required=True,help="durable local SQLite path shared by two DEMO tests")
    p.add_argument("--bot",choices=["adaptive","ema"],required=True)
    sub=p.add_subparsers(dest="cmd",required=True)
    sub.add_parser("check");sub.add_parser("summary")
    for cmd in ("preview","submit-demo"):
        b=sub.add_parser(cmd);b.add_argument("--symbol",required=True);b.add_argument("--side",required=True,choices=["LONG","SHORT"]);b.add_argument("--qty",required=True);b.add_argument("--sl",required=True);b.add_argument("--tp",required=True);b.add_argument("--max-notional",required=True)
    for cmd in ("reconcile","close-demo"):
        b=sub.add_parser(cmd);b.add_argument("client_id")
    a=p.parse_args()
    l=Ledger(a.ledger)
    try:
        if a.cmd=="summary":print(json.dumps(l.summary()));return
        ex=DemoHTTP(a.bot);trial=ExecutionTrial(l,ex,a.bot)
        if a.cmd=="check":
            s=snapshot(ex); print(json.dumps({"mode":"DEMO","flat":flat(s),"positions":len(s["positions"]),"orders":len(s["orders"]),"plans":len(s["plans"]),"attempts":l.summary()}));return
        if a.cmd in {"preview","submit-demo"}:
            plan=Plan(a.symbol,a.side,a.qty,a.sl,a.tp,a.max_notional)
            print(json.dumps({"mode":"DEMO","plan":plan.validated(ex,snapshot(ex)),"attempts":l.summary()}))
            if a.cmd=="submit-demo":
                if input("Submit DEMO only? Type DEMO-ONLY: ")!="DEMO-ONLY":raise Blocked("not submitted")
                print("DEMO attempt",trial.submit(plan,"DEMO-ONLY"))
            return
        if a.cmd=="reconcile":print(trial.reconcile(a.client_id));return
        if a.cmd=="close-demo":
            if input("Close verified DEMO position only? Type DEMO-ONLY: ")!="DEMO-ONLY":raise Blocked("not submitted")
            print(trial.request_demo_close(a.client_id,"DEMO-ONLY"))
    except (Blocked,EOFError) as e:print("BLOCKED:",str(e));raise SystemExit(2)
    finally:l.close()
if __name__=="__main__":main()
