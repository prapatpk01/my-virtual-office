"""Offline fixture-driven order lifecycle; intentionally no exchange transport."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
import sqlite3

ENGINES = {"TH_V22", "EMA_V31B", "XAU_V11"}
ASSETS = {"BTC", "SOL", "CL", "XAU"}

class Blocked(RuntimeError):
    pass

def dec(x):
    try:
        n = Decimal(str(x))
    except (InvalidOperation, ValueError):
        raise Blocked("invalid number") from None
    if not n.is_finite():
        raise Blocked("nonfinite number")
    return n

@dataclass(frozen=True)
class Plan:
    engine: str
    asset: str
    side: str
    bar: str
    qty: str
    sl: str
    tp: str
    entry: str

    def validate(self):
        if self.engine not in ENGINES or self.asset not in ASSETS or self.side not in ("LONG", "SHORT") or not self.bar:
            raise Blocked("invalid plan identity")
        if (self.asset == "XAU") != (self.engine == "XAU_V11"):
            raise Blocked("strategy domain mismatch")
        q, sl, tp, entry = map(dec,(self.qty,self.sl,self.tp,self.entry))
        if min(q, sl, tp, entry) <= 0 or not (sl < entry < tp if self.side=="LONG" else tp < entry < sl):
            raise Blocked("invalid size or protective geometry")
        if self.engine == "XAU_V11" and abs(abs(tp-entry)/abs(entry-sl)-Decimal("1.35"))>Decimal("0.001"):
            raise Blocked("XAU single target not 1.35R")
        return self

    @property
    def key(self):
        return hashlib.sha256(("EMA_FIXTURE|"+self.asset+"|"+self.bar).encode()).hexdigest()[:24]

def choose(plans):
    """Accept already vetted strategy outputs, never generate a market signal."""
    valid = [p.validate() for p in plans]
    if not valid:
        return None
    if len({(p.asset,p.bar) for p in valid})!=1:
        raise Blocked("mixed scan")
    # First valid independent engine, V2.2 wins same closed-bar tie.
    return min(valid,key=lambda p: {"TH_V22":0,"EMA_V31B":1,"XAU_V11":2}[p.engine])

class Replay:
    """SQLite fixture journal: state update and deduplication are one transaction."""
    def __init__(self, path, *, max_slots=4):
        if max_slots < 1:
            raise Blocked("invalid test slots")
        self.slots=max_slots
        self.db=sqlite3.connect(path,isolation_level=None)
        self.db.row_factory=sqlite3.Row
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS positions(id TEXT PRIMARY KEY, asset TEXT NOT NULL,
          engine TEXT NOT NULL, side TEXT NOT NULL, requested TEXT NOT NULL, filled TEXT NOT NULL,
          remaining TEXT NOT NULL, protected TEXT NOT NULL, state TEXT NOT NULL,
          stop TEXT NOT NULL, target TEXT NOT NULL, realized TEXT);
        CREATE TABLE IF NOT EXISTS evidence(event_id TEXT PRIMARY KEY, payload TEXT NOT NULL);
        """)
    def close(self):
        self.db.close()
    def get(self, key):
        r=self.db.execute("SELECT * FROM positions WHERE id=?",(key,)).fetchone()
        return dict(r) if r else None
    def _apply(self, event_id, payload, change):
        if not isinstance(event_id,str) or not event_id:
            raise Blocked("missing evidence identity")
        raw=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)
        self.db.execute("BEGIN IMMEDIATE")
        try:
            old=self.db.execute("SELECT payload FROM evidence WHERE event_id=?",(event_id,)).fetchone()
            if old:
                if old[0]!=raw:
                    raise Blocked("evidence identity collision")
                self.db.execute("COMMIT")
                return False
            change()
            self.db.execute("INSERT INTO evidence VALUES(?,?)",(event_id,raw))
            self.db.execute("COMMIT")
            return True
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
    def reserve(self, p):
        p.validate()
        def change():
            if self.get(p.key):
                raise Blocked("one reservation per symbol and closed bar")
            active=self.db.execute("SELECT asset,state FROM positions WHERE state!='CLOSED'").fetchall()
            if len(active)>=self.slots or p.asset in {r["asset"] for r in active}:
                raise Blocked("slot or symbol already reserved")
            # An unresolved or unprotected entry prevents new commitments.
            if any(r["state"] in ("INTENT","ACK","UNPROTECTED","RECHECK") for r in active):
                raise Blocked("unresolved fixture exposure")
            self.db.execute("INSERT INTO positions VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (p.key,p.asset,p.engine,p.side,p.qty,"0","0","0","INTENT",p.sl,p.tp,None))
        self._apply("plan:"+p.key,p.__dict__,change)
        return p.key
    def apply(self,key,eid,kind,**fields):
        """Record synthetic evidence, not a broker command."""
        def change():
            r=self.get(key)
            if not r:
                raise Blocked("unknown position")
            state=r["state"]
            filled, remaining, protected = (dec(r[k]) for k in ("filled","remaining","protected"))
            requested=dec(r["requested"])
            realized=r["realized"]
            stop=r["stop"]
            if kind=="ACK":
                if state!="INTENT":raise Blocked("unexpected acknowledgement")
                state="ACK"
            elif kind=="ENTRY_FILL":
                q=dec(fields["qty"])
                if state not in ("INTENT","ACK","UNPROTECTED","PROTECTED") or q<=0 or filled+q>requested:
                    raise Blocked("invalid entry fill")
                filled+=q;remaining+=q;state="UNPROTECTED"
            elif kind=="PROTECTION":
                q=dec(fields["qty"])
                # Only explicit matching evidence counts, not a local stop plan.
                if state not in ("UNPROTECTED","RECHECK") or q!=remaining or q<=0 or dec(fields["sl"])!=dec(r["stop"]):
                    raise Blocked("protective evidence mismatch")
                protected=q;state="PROTECTED"
            elif kind=="LOCK_EVIDENCE":
                q=dec(fields["qty"]); new_stop=dec(fields["sl"])
                if (state!="RECHECK" or remaining<=0 or q!=remaining
                    or not (dec(stop)<new_stop<dec(r["target"]) if r["side"]=="LONG"
                            else dec(r["target"])<new_stop<dec(stop))):
                    raise Blocked("invalid tightened stop evidence")
                stop=str(new_stop);protected=q;state="PROTECTED"
            elif kind=="EXIT_FILL":
                q=dec(fields["qty"])
                if state!="PROTECTED" or q<=0 or q>remaining:
                    raise Blocked("invalid exit fill")
                if r["engine"]=="XAU_V11" and q!=remaining:
                    raise Blocked("XAU profile single exit only")
                remaining-=q;protected=Decimal(0);state="RECHECK"
            elif kind=="FLAT":
                if state!="RECHECK" or remaining!=0 or any(fields.get(k)!=0 for k in ("positions","orders","plans")):
                    raise Blocked("close not reconciled")
                # Realized is a fixture-provided verified net result, not inferred.
                n=dec(fields["net"]);realized=str(n);state="CLOSED"
            else:raise Blocked("unknown evidence type")
            self.db.execute("UPDATE positions SET filled=?,remaining=?,protected=?,state=?,stop=?,realized=? WHERE id=?",
                (str(filled),str(remaining),str(protected),state,stop,realized,key))
        return self._apply(eid,{"key":key,"kind":kind,"fields":fields},change)
    def summary(self):
        rows=self.db.execute("SELECT realized FROM positions WHERE state='CLOSED'").fetchall()
        return {"closed":len(rows),"net":str(sum((dec(r[0]) for r in rows),Decimal(0)))}
