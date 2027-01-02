"""PAPER-only, archive-before-reset accounting epochs for Sentinel."""
import json
import os
import tempfile
from pathlib import Path

from .grid_engine_stats import ensure

STARTING_BALANCE=300.
RESET_EPOCH="sentinel-paper-2027-01-02-300"


def flat(book):
    return not book.get("legs") and not book.get("basket")


def archive(path,book,now):
    path=Path(path)
    dst=path.with_name(f"{path.stem}.archive-{int(now*1_000_000)}.json")
    # Never overwrite an earlier archive, even if a retry shares a timestamp.
    suffix=0
    while dst.exists():
        suffix+=1
        dst=path.with_name(f"{path.stem}.archive-{int(now*1_000_000)}-{suffix}.json")
    fd,tmp=tempfile.mkstemp(prefix=path.stem+".archive-",suffix=".tmp",dir=path.parent)
    try:
        with os.fdopen(fd,"w") as stream:
            json.dump(book,stream,allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp,dst)
        dfd=os.open(path.parent,os.O_DIRECTORY)
        try:os.fsync(dfd)
        finally:os.close(dfd)
        return dst
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def reset(grid,token,now,engines,*,six=True,epoch=RESET_EPOCH,used_bar=None):
    if grid.conn.paper is not True:
        raise RuntimeError("PAPER reset only")
    b=grid.book
    if not flat(b):
        raise RuntimeError("cannot restats an open basket")
    old_cash,old_closed=b.get("cash",STARTING_BALANCE),b.get("closed",0)
    applied=b.get("auto_reset_epoch")
    snapshot=archive(grid.path,b,now)
    # Only replace the active book once the previous full JSON is durable.
    fresh=dict(cash=STARTING_BALANCE,starting_cash=STARTING_BALANCE,stats_since=now,
             legs={},basket=None,floating=0.,closed=0,cooldown=0,history=[],six=six,v2=True,
             entry_reason="WAIT_DATA",auto_reset_epoch=epoch if token==epoch else applied,
             previous_archive=snapshot.name)
    if used_bar is not None:fresh["used"]=used_bar
    ensure(fresh,engines)
    grid.book=fresh
    try:
        grid.save()
    except Exception:
        grid.book=b
        raise
    grid.signal=None
    grid.report_signal=None
    grid.candles=[]
    grid.bias_cache={}
    grid.summary="RESTATS complete | waiting for a fresh market scan"
    return (f"RESTATS | PAPER reset | previous_balance={old_cash:.4f} closed={old_closed} | "
            f"archive={snapshot.name} | balance={STARTING_BALANCE:.4f} closed=0")
