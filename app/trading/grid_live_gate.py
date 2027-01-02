"""Forward PAPER validation and a separate, manual LIVE eligibility review.
This module never sends exchange orders and never automatically arms trading.
"""
from datetime import datetime,timezone,timedelta
import math

KST=timezone(timedelta(hours=9))
REVIEW_AT=datetime(2027,1,20,0,0,tzinfo=KST).timestamp()
MIN_ROUNDS=20
MIN_PF=1.20
MAX_DD=.05
EXPECTED_EPOCH="sentinel-e2-v32-paper-2027-01-02-300"
MANUAL_CONFIRMATION="I_CONFIRM_SENTINEL_E2_V32_LIVE"

def track(book,now):
    if book.get("auto_reset_epoch")!=EXPECTED_EPOCH:return
    equity=float(book["cash"])+float(book.get("floating",0.))
    if not math.isfinite(equity):raise ValueError("invalid paper equity")
    m=book.setdefault("forward_validation",dict(tracking_since=now,peak=float(book.get("starting_cash",300.)),max_dd=0.,samples=0))
    m["max_gap"]=max(m.get("max_gap",0.),max(0.,now-m.get("last_sample",now)))
    m["peak"]=max(m["peak"],equity)
    m["max_dd"]=max(m["max_dd"],1-equity/m["peak"] if m["peak"]>0 else 1.)
    m["samples"]+=1;m["last_sample"]=now

def review(book,now):
    r=book.get("results",{});m=book.get("forward_validation",{})
    n=sum(int(r.get(k,0)) for k in ("w","l","flat"))
    gain,loss=float(r.get("gains",0.)),float(r.get("losses",0.))
    pf=gain/loss if loss>0 else None
    dd=m.get("max_dd")
    since=book.get("stats_since",0) or 0
    coverage=bool(since and m.get("tracking_since") and abs(m["tracking_since"]-since)<=900 and m.get("samples",0)>0 and m.get("max_gap",0.)<=900)
    # Unknown PF (no losses) is not accepted as confirmed performance.
    reasons=[]
    if now<REVIEW_AT:reasons.append("BEFORE_JAN20_KST")
    if book.get("auto_reset_epoch")!=EXPECTED_EPOCH or book.get("starting_cash")!=300.:reasons.append("WRONG_TEST_EPOCH")
    if not coverage or not m.get("last_sample") or not 0<=now-m["last_sample"]<=180:reasons.append("INCOMPLETE_TELEMETRY")
    if n<MIN_ROUNDS or n!=book.get("closed",0):reasons.append("INSUFFICIENT_CLOSED_ROUNDS")
    if gain-loss<=0:reasons.append("NET_NOT_POSITIVE")
    if pf is None or pf<MIN_PF:reasons.append("PF_NOT_VALIDATED")
    if dd is None or not math.isfinite(dd) or dd>MAX_DD:reasons.append("DRAWDOWN_NOT_VALIDATED")
    if book.get("basket") or book.get("legs"):reasons.append("PAPER_NOT_FLAT")
    return dict(eligible=not reasons,reasons=reasons,closed=n,profit=gain-loss,pf=pf,dd=dd,coverage=coverage,
                review_at=REVIEW_AT,tracking_since=m.get("tracking_since"),last_sample=m.get("last_sample"))

def arm_allowed(book,now,confirmation):
    return confirmation==MANUAL_CONFIRMATION and review(book,now)["eligible"]
