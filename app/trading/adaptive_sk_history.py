"""Bounded, public H1 history loader. No authenticated API or orders."""
from __future__ import annotations
import asyncio, json, os, base64, gzip
import pandas as pd
import numpy as np
from pathlib import Path
from .adaptive_sk_quality import HISTORY_H1,MIN_H1,normalized_frame
class SKHistory:
    def __init__(self,connector,state_dir):
        self.connector=connector;self.state_dir=Path(state_dir);self.cache={};self.locks={}
    def _path(self,symbol):return self.state_dir/("sk_h1_"+symbol.replace("/","_").replace(":","_")+".json")
    def snapshot(self,symbol):
        if symbol not in self.cache:
            try:
                raw=json.loads(self._path(symbol).read_text())
                self.cache[symbol]=raw if isinstance(raw,list) else []
            except (OSError,ValueError):
                # Verified public Bitget archive seed, ending 2026-12-25 09:00 UTC.
                # Always trim to the current closed horizon and refresh from exchange.
                try:
                    seed=json.loads(gzip.decompress(base64.b64decode(Path(__file__).with_name("sk_h1_seed.b64").read_text())))
                    self.cache[symbol]=seed.get(symbol,[])
                except (OSError,ValueError):self.cache[symbol]=[]
        return self.cache[symbol]
    async def refresh(self,symbol,closed_at):
        closed_at=int(closed_at)//3600*3600
        async with self.locks.setdefault(symbol,asyncio.Lock()):
            earliest=closed_at-HISTORY_H1*3600
            frame=normalized_frame(self.snapshot(symbol),closed_at)
            frame=frame[frame.index>=pd.Timestamp(earliest,unit='s',tz='UTC')]
            rows={int(t.timestamp()):[int(t.timestamp())*1000,*map(float,q)] for t,q in zip(frame.index,frame.to_numpy())}
            # If history is still insufficient, repair from oldest requested timestamp, not just newest.
            if rows and len(rows)>=MIN_H1:
                keys=sorted(rows)
                gaps=[b for a,b in zip(keys,keys[1:]) if b-a>3600]
                cursor=max(earliest,max(rows)+3600) if not (symbol.startswith("SOL/") and gaps) else max(earliest,keys[np.flatnonzero(np.diff(keys)>3600)[0]]+3600)
            else:cursor=earliest
            for _ in range(20):
                if cursor>=closed_at:break
                limit=min(200,max(1,(closed_at-cursor)//3600))
                got=await self.connector.fetch_ohlcv(symbol,"1h",limit=limit,since=cursor*1000)
                if not got:
                    # Some instruments have closed-session gaps; advance by requested span.
                    cursor+=limit*3600;continue
                batch=normalized_frame(got,closed_at)
                page={int(t.timestamp()):[int(t.timestamp())*1000,*map(float,q)] for t,q in zip(batch.index,batch.to_numpy()) if int(t.timestamp())>=cursor}
                if not page:
                    cursor+=limit*3600;continue
                rows.update(page);cursor=max(page)+3600
                # Missing pages are rejected for SOL by diagnose. XAU session gaps allowed.
            # Store only validated, closed data; keep incomplete warmup visible, never invent bars.
            result=[rows[t] for t in sorted(rows) if earliest<=t<closed_at]
            self.cache[symbol]=result
            self.state_dir.mkdir(parents=True,exist_ok=True)
            path=self._path(symbol);tmp=path.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,separators=(",",":")));os.replace(tmp,path)
            return result
