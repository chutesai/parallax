"""Live keyless observation of the original productive I/READY checkpoint.

An initial E1 handoff is a useful component but cannot supply this M1 premise.
All native, complete-state, donor/target signature and two-domain receipt
validators remain the original consumers. Departure is a separate premise.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3
import time

from mesh.control import schema as S
from mesh.node_supervisor.status_codes import FirstContactError
from mesh.runtime import fleet_cpu_state as C
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle
from ops.qual.dyn_fin.causal_fold_journal import _latest
from ops.qual.dyn_fin.causal_handoff import verify
from ops.qual.dyn_fin.causal_journal import JournalPending, journal_snapshot


@dataclass(frozen=True, init=False)
class ObservedHandoff:
    checked: object
    source: bytes
    state: bytes
    donor_pid: str
    target_pid: str
    attempt_id: str
    manifest: bytes
    ready: bytes
    receipt_sets: tuple
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use HandoffObserver.poll')


class HandoffObserver:
    def __init__(self, *, run_dir, journal, participant_id):
        self.oracle = external_oracle(run_dir)
        run = self.oracle.run
        targets = [s['participant_id'] for s in run['cpu_execution']['subjects']
            if s['participant_id'] != run['cpu_ownership']['initial_holder']]
        require(targets == [participant_id], D.REFUSED_AUTH)
        self.journal, self.pid = Path(journal), participant_id
        self.pending_source = self.observed = None

    def poll(self, *, deadline=None):
        # One original I observation repeats the full native and retained
        # donor/READY/state consumers. Reuse only immutable byte work; every
        # current source, signature, receipt, floor and deadline check remains.
        with cbor.decoding_scope():
            return self._poll(deadline=deadline)

    def _poll(self, *, deadline=None):
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        if self.observed is not None: return self.observed
        cid, head, raw = _latest(self.journal, limit=self.oracle.run['retained_head_window'],
            pending_source=self.pending_source)
        checked = self.oracle.verify_attested(raw, deadline=end)
        require(checked.head_cid == head and (self.pid, 1) in checked.native_subjects, D.REFUSED_AUTH)
        cut = self.oracle.committed_cut(checked, participant_id=self.pid, incarnation=1, deadline=end)
        _live_cut(cut)
        source = checked.rows.get(('ownership', '0', 'xfer/0'))
        if source is None or S.ownership_schema('xfer', self.oracle.run).decode(source)['status'] == 'OPEN':
            # Only authenticated absence is remembered; it grants no current
            # native proof, completed handoff or effect permission.
            self.pending_source = (cid, head, raw)
            raise JournalPending('original I has not completed')
        fact = verify(checked)
        require(fact['cut_fold_seq'] == 2 and fact['target_pid'] == self.pid, D.REFUSED_PREDECESSOR,
            'M1 handoff requires the original productive E2')
        state = load_block(fact['state'], geometry=C.geometry(self.oracle.run), block=0,
            expected_digest=fact['state_digest'], state_type=BlockInstallState)
        values, _ = C.validate(state, self.oracle.run)
        require(all(row['optimizer_steps']['steps'] == S.cpu_qualification_steps(self.oracle.run) for row in values.values()), D.REFUSED_STATE)
        # CpuHandoffInstalled commits this signature before returning it to
        # the rank. At a completed T16 the receiver must already have it.
        with journal_snapshot(self.journal) as db:
            table = db.execute("SELECT type FROM sqlite_master WHERE name='trainer_cpu_handoff_install'").fetchall()
            require(table == [('table',)], D.REFUSED_RECEIPT, 'receiver installation journal absent')
            retained = db.execute('SELECT identity = ?, ready = ? FROM trainer_cpu_handoff_install '
                'WHERE attempt=? LIMIT 2', (fact['install_identity'], fact['ready'], fact['attempt_id'])).fetchall()
            require(retained == [(1, 1)], D.REFUSED_RECEIPT,
                'receiver installation journal differs from the sealed input or committed READY')
        cut._participant_fences(); cut._check_current()
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        observed = object.__new__(ObservedHandoff)
        for key, value in dict(checked=checked, source=raw, state=fact['state'],
                donor_pid=fact['donor_pid'], target_pid=fact['target_pid'], attempt_id=fact['attempt_id'],
                manifest=fact['manifest'], ready=fact['ready'], receipt_sets=tuple(fact['receipt_sets']),
                observed_ns=time.monotonic_ns()).items(): object.__setattr__(observed, key, value)
        self.pending_source = None
        self.observed = observed
        return observed


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    for flag in ('run-dir', 'journal'): parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--participant-id', required=True)
    parser.add_argument('--timeout-s', type=float, default=30)
    args = parser.parse_args(argv)
    try:
        require(math.isfinite(args.timeout_s) and 0 < args.timeout_s <= 600, D.REFUSED_DEADLINE)
        observer = HandoffObserver(run_dir=args.run_dir, journal=args.journal, participant_id=args.participant_id)
        end = time.monotonic()+args.timeout_s
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try: fact = observer.poll(deadline=end)
            except JournalPending:
                time.sleep(min(.01, max(0, end-time.monotonic())))
                continue
            break
    except (DynError, FirstContactError, OSError, sqlite3.Error, ValueError) as exc:
        print(json.dumps(dict(stage='handoff', component_verified=False, acceptance_pass=False, refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(stage='handoff', component_verified=True, acceptance_pass=False,
        participant_id=fact.target_pid, attempt_id=fact.attempt_id,
        source_head_cid=fact.checked.head_cid.hex(), state_sha256=ids.sha256(fact.state).hex())))
    return 0


if __name__ == '__main__': raise SystemExit(main())
