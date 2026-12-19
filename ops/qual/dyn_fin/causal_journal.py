"""Read-only live observation of original signed physical-install journals.

A verified observation is immutable history, never current permission for a
mutation. The observer must see original native transcripts while fresh. It
cannot refresh/re-time them, synthesize a missing row or trust a success flag.
"""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3
import stat
import time

from mesh.node_supervisor.status_codes import FirstContactError
from mesh.runtime.accepted_cut_export import MAX_BYTES
from mesh.runtime.committed_reads import require
from mesh.wire import cbor,ids
from mesh.wire.status import DynError,DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle
from ops.qual.dyn_fin.causal_install import verify


class JournalPending(Exception):pass


def journal_read_pending(error):
    """A read-only observer must let the original writer recover a hot journal."""
    code = getattr(error, 'sqlite_errorcode', None)
    if code is None:
        return False
    return ((code & 0xff) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
            or code == sqlite3.SQLITE_READONLY_ROLLBACK)


@dataclass(frozen=True,init=False)
class ObservedInstall:
    checked: object
    signed: bytes
    state: bytes
    head: bytes
    source: bytes
    source_cid: bytes
    observed_ns: int

    def __init__(self,*args,**kwargs):
        raise DynError(D.REFUSED_AUTH,'use InstallObserver.poll')


@contextmanager
def journal_snapshot(path):
    """Read one committed supervisor snapshot without taking journal recovery ownership."""
    path=Path(path).absolute()
    try:meta=path.lstat()
    except FileNotFoundError as exc:raise JournalPending('supervisor journal not created') from exc
    require(stat.S_ISREG(meta.st_mode) and meta.st_size<=4<<30,D.REFUSED_LIMIT)
    if not meta.st_size:raise JournalPending('supervisor journal initialization incomplete')
    # mode=ro honors the real SQLite snapshot/WAL. immutable=1 would ignore
    # live WAL data and is deliberately not used. No private node key is read.
    db=None
    try:
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=.05)
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('BEGIN')
        yield db
        after=path.lstat()
        require(stat.S_ISREG(after.st_mode) and (after.st_dev,after.st_ino)==(meta.st_dev,meta.st_ino),D.REFUSED_AUTH)
    except sqlite3.OperationalError as exc:
        if journal_read_pending(exc):
            raise JournalPending('original supervisor commit is in progress') from exc
        raise
    finally:
        if db is not None:db.close()


def _read(path,run):
    with journal_snapshot(path) as db:
        tables=db.execute("SELECT name,type FROM sqlite_master WHERE name IN "
            "('trainer_cpu_installed_evidence','trainer_cpu_install_source')").fetchall()
        if len(tables)<2:raise JournalPending('original install evidence not committed')
        require(sorted(tables)==[('trainer_cpu_install_source','table'),
            ('trainer_cpu_installed_evidence','table')],D.RECORD_REJECTED)
        rows=db.execute('SELECT e.head_digest,length(e.signed),length(e.raw),s.export_cid,length(s.raw) '
            'FROM trainer_cpu_installed_evidence e LEFT JOIN trainer_cpu_install_source s '
            'ON e.head_digest=s.head_digest LIMIT 2').fetchall()
        # The sealed CPU recipe has exactly one trained E2 for block zero.
        require(len(rows)<=1,D.REFUSED_LIMIT)
        if not rows:raise JournalPending('original install observation absent')
        head,signed_size,state_size,cid,source_size=rows[0]
        require(type(head) is bytes and len(head)==32 and ids.is_cid(cid)
            and type(signed_size) is int and 0<signed_size<=64<<10
            and type(state_size) is int and 0<state_size<=run['state_paging']['max_state_bytes']
            and type(source_size) is int and 0<source_size<=MAX_BYTES,D.REFUSED_RECEIPT)
        result=db.execute('SELECT e.signed,e.raw,s.raw FROM trainer_cpu_installed_evidence e '
            'JOIN trainer_cpu_install_source s ON e.head_digest=s.head_digest '
            'WHERE e.head_digest=?',(head,)).fetchall()
        require(len(result)==1 and all(type(raw) is bytes for raw in result[0]),D.REFUSED_RECEIPT)
        signed,state,source=result[0]
        # The readback and source now belong to one immutable read snapshot.
        # Release SQLite before hashing so the supervisor can commit its next operation.
        db.rollback()
        require((len(signed),len(state),len(source))==(signed_size,state_size,source_size)
            and ids.cid(source)==cid,D.REFUSED_DIGEST)
        return head,cid,signed,state,source


class InstallObserver:
    def __init__(self,*,run_dir,journal,participant_id):
        self.oracle=external_oracle(run_dir)
        self.journal,self.pid=Path(journal),participant_id
        require(participant_id!=self.oracle.run['cpu_ownership']['initial_holder']
            and any(s['participant_id']==participant_id for s in self.oracle.run['cpu_execution']['subjects']),D.REFUSED_AUTH)
        self.observed=None

    def poll(self,*,deadline=None):
        # One original live installation observation consumes its native
        # source and complete physical state. Share only immutable byte
        # decoding/hashing; every signature, current source/fence and caller
        # deadline check below still runs, including remembered WAL forks.
        with cbor.decoding_scope():
            return self._poll(deadline=deadline)

    def _poll(self,*,deadline=None):
        end=time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None:end=min(end,deadline)
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        head,cid,signed,state,source=_read(self.journal,self.oracle.run)
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        old=self.observed
        if old is not None:
            require((cid,signed,state,source,head)==
                (old.source_cid,old.signed,old.state,old.source,ids.sha256(old.head)),D.PAYLOAD_FORK)
            # Keep a fact that THIS observer verified live. This path does
            # not call it current, adopt a head or authorize any operation.
            return old
        checked=self.oracle.verify_attested(source,deadline=end)
        fact=verify(self.oracle,checked,signed,state,participant_id=self.pid,deadline=end)
        require(ids.sha256(fact['head'])==head,D.REFUSED_DIGEST)
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        observed=object.__new__(ObservedInstall)
        for name,value in dict(checked=checked,signed=signed,state=fact['state'],head=fact['head'],
                source=source,source_cid=cid,observed_ns=time.monotonic_ns()).items():
            object.__setattr__(observed,name,value)
        self.observed=observed
        return observed

    def wait(self,*,timeout_s):
        require(type(timeout_s) in (int,float) and math.isfinite(timeout_s) and 0<timeout_s<=600,D.REFUSED_DEADLINE)
        end=time.monotonic()+timeout_s
        while True:
            require(time.monotonic()<end,D.REFUSED_DEADLINE)
            try:return self.poll(deadline=end)
            except JournalPending:
                time.sleep(min(.05,max(0,end-time.monotonic())))


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--participant-id',required=True)
    parser.add_argument('--timeout-s',type=float,default=5)
    args=parser.parse_args(argv)
    try:
        observed=InstallObserver(run_dir=args.run_dir,journal=args.journal,
            participant_id=args.participant_id).wait(timeout_s=args.timeout_s)
    except (DynError,FirstContactError,OSError,sqlite3.Error,ValueError) as exc:
        print(json.dumps(dict(component_verified=False,acceptance_pass=False,refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(component_verified=True,acceptance_pass=False,
        source_head_cid=observed.checked.head_cid.hex(),state_sha256=ids.sha256(observed.state).hex())))
    return 0


if __name__=='__main__':raise SystemExit(main())
