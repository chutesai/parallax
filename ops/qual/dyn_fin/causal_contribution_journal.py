"""Read-only live observation of the original five-second signed CPU input.

The observer authenticates the exact native source and full captured state
while both original lifetimes hold. Retained history never grants permission
for a fold, a later request or an independently restarted observer.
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
from mesh.wire import cbor,ids
from mesh.wire.status import DynError,DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle
from ops.qual.dyn_fin.causal_contribution import verify
from ops.qual.dyn_fin.causal_journal import JournalPending, journal_read_pending


MAX_REPLY=2*S.CPU_TRAINED_CONTRIBUTION.max_size+S.CONTROL_BYTES


class ContributionJournalBusy(JournalPending):
    """SQLite could not open the read snapshot to determine whether the input exists."""


@dataclass(frozen=True,init=False)
class ObservedContribution:
    checked: object
    request: bytes
    reply: bytes
    signed: bytes
    payload: bytes
    source: bytes
    source_cid: bytes
    observed_ns: int

    def __init__(self,*args,**kwargs):
        raise DynError(D.REFUSED_AUTH,'use ContributionObserver.poll')


def _read(path):
    path=Path(path).absolute()
    try:meta=path.lstat()
    except FileNotFoundError as exc:raise JournalPending('supervisor journal not created') from exc
    require(stat.S_ISREG(meta.st_mode) and meta.st_size<=4<<30,D.REFUSED_LIMIT)
    if not meta.st_size:raise JournalPending('supervisor journal initialization incomplete')
    db=None
    try:
        db=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True,timeout=.05)
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('BEGIN')
        tables=db.execute("SELECT name,type FROM sqlite_master WHERE name IN "
            "('trainer_cpu_contribution','trainer_cpu_contribution_source')").fetchall()
        if len(tables)<2:raise JournalPending('original signed contribution not committed')
        require(sorted(tables)==[('trainer_cpu_contribution','table'),
            ('trainer_cpu_contribution_source','table')],D.RECORD_REJECTED)
        rows=db.execute('SELECT e.sequence,length(e.request),length(e.reply),s.export_cid,length(s.raw) '
            'FROM trainer_cpu_contribution e LEFT JOIN trainer_cpu_contribution_source s '
            'ON e.sequence=s.sequence LIMIT 2').fetchall()
        require(len(rows)<=1,D.REFUSED_LIMIT)
        if not rows:raise JournalPending('original contribution absent')
        sequence,request_size,reply_size,cid,source_size=rows[0]
        require(sequence==1 and ids.is_cid(cid)
            and type(request_size) is int and 0<request_size<=MAX_REPLY
            and type(reply_size) is int and 0<reply_size<=MAX_REPLY
            and type(source_size) is int and 0<source_size<=MAX_BYTES,D.REFUSED_RECEIPT)
        result=db.execute('SELECT e.request,e.reply,s.raw FROM trainer_cpu_contribution e '
            'JOIN trainer_cpu_contribution_source s ON e.sequence=s.sequence WHERE e.sequence=1').fetchall()
        require(len(result)==1 and all(type(raw) is bytes for raw in result[0]),D.REFUSED_RECEIPT)
        request,reply,source=result[0]
        # All three bytestrings came from the same committed snapshot. Let
        # the donor write its fold checkpoint while we hash the upload source.
        db.rollback()
        require(tuple(map(len,result[0]))==(request_size,reply_size,source_size)
            and ids.cid(source)==cid,D.REFUSED_DIGEST)
        after=path.lstat()
        require(stat.S_ISREG(after.st_mode) and (after.st_dev,after.st_ino)==(meta.st_dev,meta.st_ino),D.REFUSED_AUTH)
        return cid,request,reply,source
    except sqlite3.OperationalError as exc:
        if journal_read_pending(exc):
            raise ContributionJournalBusy('original supervisor commit is in progress') from exc
        raise
    finally:
        if db is not None:db.close()


class ContributionObserver:
    def __init__(self,*,run_dir,journal,participant_id):
        self.oracle=external_oracle(run_dir)
        self.journal,self.pid=Path(journal),participant_id
        require(any(s['participant_id']==participant_id for s in self.oracle.run['cpu_execution']['subjects']),D.REFUSED_AUTH)
        self.observed=None

    def poll(self,*,deadline=None,expected_input=None):
        end=time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None:end=min(end,deadline)
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        old=self.observed
        try:
            cid,request,reply,source=_read(self.journal)
        except JournalPending as exc:
            if old is None or isinstance(exc, ContributionJournalBusy):
                raise
            raise DynError(D.PAYLOAD_FORK, 'previously verified signed contribution disappeared') from exc
        require(time.monotonic()<end,D.REFUSED_DEADLINE)
        if expected_input is not None:
            require((cid, request, reply, source) == expected_input, D.PAYLOAD_FORK,
                'original signed input changed during observation')
        if old is not None:
            require((cid,request,reply,source)==(old.source_cid,old.request,old.reply,old.source),D.PAYLOAD_FORK)
            return old  # Only history that THIS observer actually verified live.
        # The unsigned local capture report is deliberately not a premise.
        packet=cbor.decode(reply,max_size=MAX_REPLY)
        require(type(packet) is dict and set(packet)=={'signed','payload','capture'}
            and all(type(packet[k]) is bytes for k in ('signed','payload')),D.RECORD_REJECTED)
        with cbor.decoding_scope():
            preparation = cbor.decode(request, max_size=MAX_REPLY)
            payload = S.CPU_TRAINED_CONTRIBUTION.decode(packet['payload'])
            fields = ('model', 'range_ids', 'original_deadline_unix_ms')
            required = {*fields, 'deadline'}
            require(type(preparation) is dict and preparation.keys() in (required, required | {'source_export_cid'})
                and all(preparation[field] == payload[field] for field in fields)
                and ('source_export_cid' not in preparation or ids.is_cid(preparation['source_export_cid'])),
                D.REFUSED_BINDING, 'original preparation request differs from the contribution payload')
            # The rank and this local observer share a monotonic clock. Neither
            # a fresh read budget nor a wall-clock adjustment renews the request.
            end = min(end, cbor.from_f64be(preparation['deadline']))
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            checked=self.oracle.verify_attested(source,deadline=end)
            fact=verify(self.oracle,checked,packet['signed'],packet['payload'],participant_id=self.pid,deadline=end)
        require(time.monotonic()<end and time.time_ns()//1_000_000 < payload['original_deadline_unix_ms'],
            D.REFUSED_DEADLINE)
        observed=object.__new__(ObservedContribution)
        for key,value in dict(checked=checked,request=request,reply=reply,signed=fact['signed'],payload=fact['payload'],
                source=source,source_cid=cid,observed_ns=time.monotonic_ns()).items():object.__setattr__(observed,key,value)
        self.observed=observed
        return observed

    def wait(self,*,timeout_s):
        require(type(timeout_s) in (int,float) and math.isfinite(timeout_s) and 0<timeout_s<=600,D.REFUSED_DEADLINE)
        end=time.monotonic()+timeout_s
        while True:
            require(time.monotonic()<end,D.REFUSED_DEADLINE)
            try:return self.poll(deadline=end)
            except JournalPending:time.sleep(min(.01,max(0,end-time.monotonic())))


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False,description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--journal',type=Path,required=True)
    parser.add_argument('--participant-id',required=True)
    parser.add_argument('--timeout-s',type=float,default=5)
    args=parser.parse_args(argv)
    try:
        observed=ContributionObserver(run_dir=args.run_dir,journal=args.journal,
            participant_id=args.participant_id).wait(timeout_s=args.timeout_s)
    except (DynError,FirstContactError,OSError,sqlite3.Error,ValueError) as exc:
        print(json.dumps(dict(component_verified=False,acceptance_pass=False,refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(component_verified=True,acceptance_pass=False,
        source_head_cid=observed.checked.head_cid.hex(),payload_sha256=ids.sha256(observed.payload).hex())))
    return 0


if __name__=='__main__':raise SystemExit(main())
