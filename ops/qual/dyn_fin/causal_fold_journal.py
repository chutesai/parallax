"""Independent process: observe the live signed input, then its real E2 fold.

The same process owns the external trust anchors and verified input history.
No serialized verified flag supplies that history, and every new native cut
still runs the original validators with this observer's current clock.
"""
import argparse
import json
import math
from pathlib import Path
import sqlite3
import stat
import time

from mesh.node_supervisor.status_codes import FirstContactError
from mesh.runtime.accepted_cut_export import MAX_BYTES
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.wire import cbor,ids
from mesh.wire.status import DynError,DynStatus as D
from ops.qual.dyn_fin.causal_contribution_journal import ContributionObserver
from ops.qual.dyn_fin.causal_journal import JournalPending, journal_read_pending
from ops.qual.dyn_fin.causal_fold import verify


class NativeExportAbsent(JournalPending):
    """The read snapshot contains no generic native checkpoint."""


def _native(path,*,limit,anchor_head=None,anchor_cid=None,after=None,pending_source=None):
    path=Path(path).absolute()
    try:meta=path.lstat()
    except FileNotFoundError as exc:raise JournalPending('supervisor journal not created') from exc
    require(stat.S_ISREG(meta.st_mode) and meta.st_size<=4<<30,D.REFUSED_LIMIT)
    if not meta.st_size:raise JournalPending('supervisor journal initialization incomplete')
    db=None
    try:
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=.05)
        db.execute('PRAGMA query_only=ON');db.execute('PRAGMA trusted_schema=OFF');db.execute('BEGIN')
        tables=db.execute("SELECT name,type FROM sqlite_master WHERE name='trainer_causal_native'").fetchall()
        if not tables:raise NativeExportAbsent('original native export not committed')
        require(tables==[('trainer_causal_native','table')],D.RECORD_REJECTED)
        require(db.execute('SELECT COUNT(*) FROM trainer_causal_native').fetchone()[0]<=limit,D.REFUSED_LIMIT)
        columns='rowid,export_cid,head_cid,length(raw)'
        snapshots = []
        if anchor_head is None:
            require(after is None,D.REFUSED_BINDING)
            row=db.execute(f'SELECT {columns} FROM trainer_causal_native ORDER BY rowid DESC LIMIT 1').fetchone()
        elif after is None:
            require(ids.is_cid(anchor_head),D.REFUSED_BINDING)
            # The input already pins this head in the SAME monotone oracle.
            # Older generic checkpoints cannot select a different floor.
            require(ids.is_cid(anchor_cid),D.REFUSED_BINDING)
            row=db.execute(f'SELECT {columns} FROM trainer_causal_native WHERE export_cid=?',
                (anchor_cid,)).fetchone()
            require(row is not None and row[2]==anchor_head,D.REFUSED_RECEIPT,
                'original signed input checkpoint missing or rebound')
        else:
            require(ids.is_cid(anchor_head) and ids.is_cid(after),D.REFUSED_BINDING)
            prior=db.execute(f'SELECT {columns} FROM trainer_causal_native WHERE export_cid=?',(after,)).fetchone()
            require(prior is not None,D.PAYLOAD_FORK,'observed native checkpoint disappeared')
            row=db.execute(f'SELECT {columns} FROM trainer_causal_native WHERE rowid>? '
                'ORDER BY rowid LIMIT 1',(prior[0],)).fetchone()
            if row is None:
                row=prior  # The common validation below rechecks its complete bytes.
            else:
                snapshots.append(_native_row(db, prior))
        if row is None:raise NativeExportAbsent('original native export absent')
        result=_native_row(db,row)
        snapshots.append(result)
        # Both byte strings are owned by this reader. Release its SQLite
        # snapshot so hashing them cannot block the supervisor's next commit.
        db.rollback()
        same_export = anchor_head is None and pending_source is not None and result[0] == pending_source[0]
        if same_export:
            # A previously authenticated absence permits only another pending
            # result. Compare the full row after releasing the SQLite snapshot.
            require(result[1] == pending_source[1], D.REFUSED_BINDING)
            require(result[2] == pending_source[2], D.REFUSED_DIGEST)
        else:
            for cid, _, raw in snapshots:
                require(ids.cid(raw) == cid, D.REFUSED_DIGEST)
        after=path.lstat()
        require(stat.S_ISREG(after.st_mode) and (after.st_dev,after.st_ino)==(meta.st_dev,meta.st_ino),D.REFUSED_AUTH)
        if same_export:
            raise JournalPending('unchanged native checkpoint')
        return result
    except sqlite3.OperationalError as exc:
        if journal_read_pending(exc):
            raise JournalPending('original supervisor commit is in progress') from exc
        raise
    finally:
        if db is not None:db.close()


def _native_row(db,row):
    sequence,cid,head,size=row
    require(ids.is_cid(cid) and ids.is_cid(head) and type(size) is int and 0<size<=MAX_BYTES,D.REFUSED_RECEIPT)
    raw=db.execute('SELECT raw FROM trainer_causal_native WHERE rowid=?',(sequence,)).fetchone()[0]
    require(type(raw) is bytes and len(raw)==size,D.REFUSED_DIGEST)
    return cid,head,raw


def _latest(path,*,limit,pending_source=None):
    return _native(path,limit=limit,pending_source=pending_source)


def _next(path,*,limit,anchor_head,after,anchor_cid):
    """Select one retained source in order; selection grants no permission."""
    return _native(path,limit=limit,anchor_head=anchor_head,anchor_cid=anchor_cid,after=after)


class FoldObserver:
    def __init__(self,*,run_dir,journal,participant_id):
        self.input=ContributionObserver(run_dir=run_dir,journal=journal,participant_id=participant_id)
        self.oracle,self.journal,self.pid=self.input.oracle,Path(journal),participant_id
        require(participant_id==self.oracle.run['cpu_ownership']['initial_holder'],D.REFUSED_AUTH)
        self.last_source=None

    def poll(self,*,deadline=None):
        """Inspect one current input without waiting for a different actor.

        A multi-stage observer must continue watching the other original
        journals while this stage has no E2. Only a fully checked E1's CID is
        remembered as absence history; it cannot refresh native permission.
        """
        end=time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None:end=min(end,deadline)
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        observed=self.input.poll(deadline=end)
        original=cbor.decode(observed.request)
        require(type(original) is dict,D.REFUSED_BINDING)
        cid,head,raw=_next(self.journal,limit=self.oracle.run['retained_head_window'],
            anchor_head=observed.checked.head_cid,anchor_cid=original.get('source_export_cid', observed.source_cid),
            after=self.last_source)
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        if cid==self.last_source:
            raise JournalPending('no new original E2 source observed')
        checked=self.oracle.verify_attested(raw,deadline=end)
        require(checked.head_cid==head,D.REFUSED_BINDING)
        if self.last_source is None:
            require(checked.native_reads == observed.checked.native_reads, D.REFUSED_RECEIPT,
                'first fold checkpoint differs from the original contribution native reads')
        cut=self.oracle.committed_cut(checked,participant_id=self.pid,incarnation=1,deadline=end)
        _live_cut(cut)
        if cut.head(0).value['fold_seq']!=1:
            fact=verify(self.oracle,checked,observed,deadline=end)
            return dict(fact,checked=checked,source=raw)
        self.last_source=cid
        raise JournalPending('original current E1 has no committed E2')

    def wait(self,*,timeout_s):
        require(type(timeout_s) in (int,float) and math.isfinite(timeout_s) and 0<timeout_s<=600,D.REFUSED_DEADLINE)
        end=time.monotonic()+timeout_s
        while True:
            require(time.monotonic()<end,D.REFUSED_DEADLINE)
            try:return self.poll(deadline=end)
            except JournalPending:pass
            time.sleep(min(.01,max(0,end-time.monotonic())))


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--participant-id',required=True)
    parser.add_argument('--timeout-s',type=float,default=30)
    args=parser.parse_args(argv)
    try:
        fact=FoldObserver(run_dir=args.run_dir,journal=args.journal,
            participant_id=args.participant_id).wait(timeout_s=args.timeout_s)
    except (DynError,FirstContactError,OSError,sqlite3.Error,ValueError) as exc:
        print(json.dumps(dict(component_verified=False,acceptance_pass=False,refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(component_verified=True,acceptance_pass=False,weight=fact['weight'],
        source_head_cid=fact['source_head_cid'].hex(),state_sha256=ids.sha256(fact['state']).hex(),
        payload_sha256=ids.sha256(fact['payload']).hex())))
    return 0


if __name__=='__main__':raise SystemExit(main())
