"""Read-only live independent observation of an original FAA1 install.

Each named kernel is a component, never whole M1 acceptance. Native source
proofs must be observed live; remembered facts cannot renew authorization.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3
import stat
import time

from mesh.control import schema as S
from mesh.node_supervisor.status_codes import FirstContactError
from mesh.runtime.accepted_cut_export import MAX_BYTES
from mesh.runtime.committed_reads import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError,DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle
from ops.qual.dyn_fin.causal_faa import verify
from ops.qual.dyn_fin.causal_journal import JournalPending, journal_read_pending


class FaaInstallAbsent(JournalPending):
    """The journal has no committed readback for this kernel."""


@dataclass(frozen=True,init=False)
class ObservedFaaInstall:
    name: str
    checked: object
    signed: bytes
    metadata: bytes
    state: bytes
    record: bytes
    source: bytes
    source_cid: bytes
    observed_ns: int

    def __init__(self,*args,**kwargs):
        raise DynError(D.REFUSED_AUTH,'use FaaInstallObserver.poll')


def _read(path,*,name):
    require(name in ('indexer','router'),D.REFUSED_BINDING)
    path=Path(path).absolute()
    try:meta=path.lstat()
    except FileNotFoundError as exc:raise FaaInstallAbsent('supervisor journal not created') from exc
    require(stat.S_ISREG(meta.st_mode) and meta.st_size<=4<<30,D.REFUSED_LIMIT)
    if not meta.st_size:raise FaaInstallAbsent('supervisor journal initialization incomplete')
    db=None
    try:
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=.05)
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('BEGIN')
        tables=db.execute("SELECT name,type FROM sqlite_master WHERE name IN "
            "('trainer_cpu_faa_installed_evidence','trainer_cpu_faa_install_source')").fetchall()
        if len(tables)<2:raise FaaInstallAbsent('original FAA install evidence not committed')
        require(sorted(tables)==[('trainer_cpu_faa_install_source','table'),
            ('trainer_cpu_faa_installed_evidence','table')],D.RECORD_REJECTED)
        rows=db.execute('SELECT e.name,length(e.signed),length(e.metadata),length(e.raw),'
            's.export_cid,length(s.raw) FROM trainer_cpu_faa_installed_evidence e '
            'LEFT JOIN trainer_cpu_faa_install_source s ON e.name=s.name LIMIT 3').fetchall()
        require(len(rows)<=2 and len({row[0] for row in rows})==len(rows),D.REFUSED_LIMIT)
        for kernel,sig_size,meta_size,state_size,cid,source_size in rows:
            require(kernel in ('indexer','router') and ids.is_cid(cid)
                and type(sig_size) is int and 0<sig_size<=64<<10
                and type(meta_size) is int and 0<meta_size<=64<<10
                and type(state_size) is int and 0<state_size<=S.BULK_BYTES
                and type(source_size) is int and 0<source_size<=MAX_BYTES,D.REFUSED_RECEIPT)
        selected=[row for row in rows if row[0]==name]
        if not selected:raise FaaInstallAbsent('original named FAA install absent')
        _,sig_size,meta_size,state_size,cid,source_size=selected[0]
        result=db.execute('SELECT e.signed,e.metadata,e.raw,s.raw FROM trainer_cpu_faa_installed_evidence e '
            'JOIN trainer_cpu_faa_install_source s ON e.name=s.name WHERE e.name=?',(name,)).fetchall()
        require(len(result)==1 and all(type(raw) is bytes for raw in result[0]),D.REFUSED_RECEIPT)
        signed,metadata,state,source=result[0]
        # The readback and source now belong to one immutable read snapshot.
        # Release SQLite before hashing so the supervisor can commit its next operation.
        db.rollback()
        require(tuple(map(len,result[0]))==(sig_size,meta_size,state_size,source_size)
            and ids.cid(source)==cid,D.REFUSED_DIGEST)
        after=path.lstat()
        require(stat.S_ISREG(after.st_mode) and (after.st_dev,after.st_ino)==(meta.st_dev,meta.st_ino),D.REFUSED_AUTH)
        return cid,signed,metadata,state,source
    except sqlite3.OperationalError as exc:
        if journal_read_pending(exc):
            raise JournalPending('original supervisor commit is in progress') from exc
        raise
    finally:
        if db is not None:db.close()


class FaaInstallObserver:
    def __init__(self,*,run_dir,journal,participant_id,name):
        self.oracle=external_oracle(run_dir)
        self.journal,self.pid,self.name=Path(journal),participant_id,name
        require(name in ('indexer','router') and
            any(s['participant_id']==participant_id for s in self.oracle.run['cpu_execution']['subjects']),D.REFUSED_AUTH)
        self.observed=None

    def poll(self,*,deadline=None):
        # Native-source and full FAA consumers inspect the same immutable
        # cut in this ONE observation. Reuse bounded byte decoding/hashing;
        # all original signatures, source, lease/fence and deadline checks
        # still run. Remembered facts below still re-read their WAL bytes.
        with cbor.decoding_scope():
            return self._poll(deadline=deadline)

    def _poll(self,*,deadline=None):
        end=time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None:end=min(end,deadline)
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        try:
            cid,signed,metadata,state,source=_read(self.journal,name=self.name)
        except FaaInstallAbsent as exc:
            if self.observed is not None:
                raise DynError(D.PAYLOAD_FORK, 'previously verified FAA install disappeared') from exc
            raise
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        old=self.observed
        if old is not None:
            require((cid,signed,metadata,state,source)==
                (old.source_cid,old.signed,old.metadata,old.state,old.source),D.PAYLOAD_FORK)
            return old  # Immutable fact THIS observer verified while fresh.
        checked=self.oracle.verify_attested(source,deadline=end)
        fact=verify(self.oracle,checked,signed,metadata,state,participant_id=self.pid,deadline=end)
        require(fact['name']==self.name,D.REFUSED_BINDING)
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        observed=object.__new__(ObservedFaaInstall)
        for key,value in dict(name=self.name,checked=checked,signed=signed,metadata=metadata,
                state=fact['state'],record=fact['record'],source=source,source_cid=cid,
                observed_ns=time.monotonic_ns()).items():object.__setattr__(observed,key,value)
        self.observed=observed
        return observed

    def wait(self,*,timeout_s):
        require(type(timeout_s) in (int,float) and math.isfinite(timeout_s) and 0<timeout_s<=600,D.REFUSED_DEADLINE)
        end=time.monotonic()+timeout_s
        while True:
            require(time.monotonic()<end,D.REFUSED_DEADLINE)
            try:return self.poll(deadline=end)
            except JournalPending:time.sleep(min(.05,max(0,end-time.monotonic())))


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--participant-id',required=True)
    parser.add_argument('--name',choices=('indexer','router'),required=True)
    parser.add_argument('--timeout-s',type=float,default=5)
    args=parser.parse_args(argv)
    try:
        observed=FaaInstallObserver(run_dir=args.run_dir,journal=args.journal,
            participant_id=args.participant_id,name=args.name).wait(timeout_s=args.timeout_s)
    except (DynError,FirstContactError,OSError,sqlite3.Error,ValueError) as exc:
        print(json.dumps(dict(component_verified=False,acceptance_pass=False,refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(component_verified=True,acceptance_pass=False,name=observed.name,
        source_head_cid=observed.checked.head_cid.hex(),state_sha256=ids.sha256(observed.state).hex())))
    return 0


if __name__=='__main__':raise SystemExit(main())
