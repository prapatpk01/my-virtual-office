"""Separate immutable live state generation; never initializes from paper capital."""
from pathlib import Path
import math, time, tempfile, os, shutil
from .paper_account_epoch import _write, _sync_dir, read_required_json, LEDGER_NAME, STATS_NAME, ACCOUNT_NAME, MANIFEST_NAME
LIVE_EPOCH="bitget-live-council-v1"

def prepare_live_epoch(base_dir, equity):
    base=Path(base_dir);active=base/LIVE_EPOCH;created=False
    if not math.isfinite(equity) or equity<=0:raise ValueError("Valid exchange equity required")
    base.mkdir(parents=True,exist_ok=True)
    if not active.exists():
        at=time.time()
        stage=Path(tempfile.mkdtemp(prefix=".live-epoch-",dir=base))
        try:
            _write(stage/LEDGER_NAME,[])
            _write(stage/STATS_NAME,{"started_at":at})
            _write(stage/ACCOUNT_NAME,{"epoch":LIVE_EPOCH,"starting_balance":equity,"realized_pnl":0.,"v92_peak_equity":equity})
            _write(stage/MANIFEST_NAME,{"epoch":LIVE_EPOCH,"created_at":at,"archived_positions":[]})
            _sync_dir(stage);os.rename(stage,active);_sync_dir(base);created=True
        finally:
            if stage.exists():shutil.rmtree(stage)
    account=read_required_json(active/ACCOUNT_NAME,dict)
    meta=read_required_json(active/MANIFEST_NAME,dict)
    if account.get("epoch")!=LIVE_EPOCH or meta.get("epoch")!=LIVE_EPOCH:raise RuntimeError("Incorrect live state namespace")
    return active,account,read_required_json(active/LEDGER_NAME,list),read_required_json(active/STATS_NAME,dict),meta,created
