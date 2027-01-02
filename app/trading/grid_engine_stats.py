"""Durable attribution for classic grid baskets, distinct from legacy independent 8E legs."""
from datetime import datetime, timezone

SCHEMA = 2
# The deployed Sentinel 6-leg build reported FLAT at its first start at this time.
# The pre-schema journal did not store max_legs; only use this cutoff for its retained rows.
CAP6_START = datetime(2027,1,1,14,19,55,tzinfo=timezone.utc).timestamp()
JOURNAL_LIMIT = 10


def blank():
    return dict(n=0,w=0,l=0,flat=0,unknown_nonwins=0,gain=0.,loss=0.)


def classic_row(row,key=None):
    return (str(row.get("key","")).startswith("basket") and
            row.get("engine") is not None and (key is None or row.get("engine")==key) and
            row.get("net") is not None)


def is_cap6(row,*,legacy=False):
    cap=row.get("max_legs")
    if cap is not None:
        return cap==6
    return legacy and row.get("opened") is not None and row["opened"]>=CAP6_START


def add(row,net):
    row["n"]+=1
    row["w"]+=int(net>0)
    row["l"]+=int(net<0)
    row["flat"]+=int(net==0)
    row["gain"]+=max(net,0.)
    row["loss"]+=max(-net,0.)


def migrate_counts(b,key,row,history):
    """Never treat all non-winners as losses if historical flat counts are unknown."""
    n,w=row.get("n",0),row.get("w",0)
    nonwins=max(0,n-w)
    if "l" in row and "flat" in row:
        row.setdefault("unknown_nonwins",max(0,nonwins-row["l"]-row["flat"]))
        return
    global_results=b.get("results",{})
    all_count=sum(global_results.get(k,0) for k in ("w","l","flat"))
    # A complete global ledger with zero flats certifies all engine non-wins as losses.
    if row.get("loss",0.)==0:
        l,f,u=0,nonwins,0
    elif (all_count==b.get("closed") and all_count>=n and "flat" in global_results
          and global_results["flat"]==0):
        l,f,u=nonwins,0,0
    else:
        l=sum(r["net"]<0 for r in history if classic_row(r,key))
        f=sum(r["net"]==0 for r in history if classic_row(r,key))
        if l+f>nonwins:  # damaged or unmatched legacy attribution; don't fabricate counts
            l,f=0,0
        u=nonwins-l-f
        if not l and u==1 and row.get("loss",0.)>0:
            l,u=1,0
    row.update(l=l,flat=f,unknown_nonwins=u)


def ensure(b,engines):
    b.setdefault("engines",{})
    if b.get("engine_stats_schema")==SCHEMA:
        return
    history=b.get("history",[])
    journal={key:[dict(r) for r in history if classic_row(r,key)][:JOURNAL_LIMIT] for key in engines}
    for key,row in b["engines"].items():
        migrate_counts(b,key,row,history)
    b["engine_history"]=journal
    b["cap6_stats"]={}
    if b.get("six"):
        for row in history:
            key=row.get("engine")
            if key in engines and classic_row(row) and is_cap6(row,legacy=True):
                add(b["cap6_stats"].setdefault(key,blank()),row["net"])
    # The historic bounded journal may not cover all previous trades; cap6 scope
    # is explicitly labeled as retained history + new rounds, not an invented total.
    b["engine_stats_schema"]=SCHEMA


def record_engine(b,key,row):
    metrics=b["engines"].setdefault(key,blank())
    add(metrics,row["net"])
    recent=b["engine_history"].setdefault(key,[])
    recent.insert(0,dict(row))
    del recent[JOURNAL_LIMIT:]
    if is_cap6(row):
        add(b["cap6_stats"].setdefault(key,blank()),row["net"])


def counts(row):
    n,w=row.get("n",0),row.get("w",0)
    if row.get("loss",0.)==0:
        return n,w,0,n-w,0
    l,f=row.get("l",0),row.get("flat",0)
    u=row.get("unknown_nonwins",max(0,n-w-l-f))
    return n,w,l,f,u


def averages(row):
    n,w,l,f,u=counts(row)
    avg_win=row.get("gain",0.)/w if w else None
    # An unclassified old non-win might be a flat or a loss. Do not guess.
    avg_loss=-row.get("loss",0.)/l if l and not u else None
    return avg_win,avg_loss
