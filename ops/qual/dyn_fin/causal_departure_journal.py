"""Keyless live target observation of original T03/T06 and the exit signature.

This checks the signed declared PIDs against the real kernel. Independent
registration of the supervisor's actual process tree and the original real
post-departure request denial remain separate whole-M1 premises.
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
from mesh.runtime import cpu_departure as P, fleet_cpu_state as C
from mesh.runtime.cpu_drain_order import FILENAME as DRAIN_INTENT
from mesh.runtime.accepted_cut_oracle import CheckedCut
from mesh.runtime.committed_reads import require
from mesh.runtime.cpu_departure_evidence import verify, verify_exit_record
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.runtime.fleet_formats.adapters import load_block
from mesh.runtime.promotion_adoption import BlockInstallState
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle, read_bytes
from ops.qual.dyn_fin.causal_departure import verify_operator_order, verify_retirement_projections
from ops.qual.dyn_fin.causal_fold_journal import _latest
from ops.qual.dyn_fin.causal_handoff import verify as verify_handoff
from ops.qual.dyn_fin.causal_journal import JournalPending
from ops.qual.dyn_fin.m1 import _process_identity, CleanupIncomplete


@dataclass(frozen=True, init=False)
class ObservedDeparture:
    checked: object
    source: bytes
    final: bytes
    proof: bytes
    operator_intent: bytes
    state: bytes
    donor_pid: str
    target_pid: str
    revoke_id: str
    declared_pids: tuple
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use DepartureObserver.poll')


class DepartureObserver:
    def __init__(self, *, run_dir, journal, final, participant_id):
        self.oracle = external_oracle(run_dir)
        self.operator_intent = read_bytes(Path(run_dir)/DRAIN_INTENT, S.CONTROL_BYTES)
        run = self.oracle.run
        self.donor = run['cpu_ownership']['initial_holder']
        self.subjects = {s['participant_id']: s for s in run['cpu_execution']['subjects']}
        require([pid for pid in self.subjects if pid != self.donor] == [participant_id], D.REFUSED_AUTH)
        self.pid, self.journal, self.final = participant_id, Path(journal), Path(final)
        self.pending_source = self.observed = None
        self._signed_exit = None

    def follow_handoff(self, checked, source):
        """Remember a verified target checkpoint that cannot contain this donor's proof."""
        require(type(checked) is CheckedCut and checked.anchors == self.oracle.anchors
            and checked.run_env == self.oracle.run_env and (self.pid, 1) in checked.native_subjects,
            D.REFUSED_AUTH)
        cid = ids.cid(source)
        require(cid == ids.CID_PREFIX + checked.native_source_digest, D.REFUSED_DIGEST)
        prefix = 'cpu-departure-proof/' + self.donor + '/'
        if not any(domain == 'members' and partition == '0' and key.startswith(prefix)
                   for domain, partition, key in checked.rows):
            # The target may still be writing its T06 checkpoint at donor exit.
            # _latest compares the original bytes and head before returning pending.
            self.pending_source = (cid, checked.head_cid, source)

    def _original_exit(self):
        try:
            final = read_bytes(self.final, 64 << 10)
        except FileNotFoundError as exc:
            if self._signed_exit is None:
                raise JournalPending('original PID-owner exit signature absent') from exc
            raise DynError(D.PAYLOAD_FORK, 'observed donor exit record disappeared') from exc
        body, target = verify_exit_record(self.oracle.run, final, participant_id=self.donor, incarnation=1)
        require(target == self.pid, D.REFUSED_AUTH)
        if self._signed_exit is None:
            self._signed_exit = final
        require(final == self._signed_exit, D.PAYLOAD_FORK, 'observed donor exit record changed')
        return final, body

    def poll(self, *, deadline=None):
        # The independent native, retirement and complete handoff consumers
        # inspect the same immutable bytes during this ONE observation.
        # Share only bounded byte arithmetic, as the install/I readers do;
        # every signature, source, lease/fence and original budget check runs.
        with cbor.decoding_scope():
            return self._poll(deadline=deadline)

    def _poll(self, *, deadline=None):
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        if self.observed is not None: return self.observed
        final, body = self._original_exit()
        cid, head, raw = _latest(self.journal, limit=self.oracle.run['retained_head_window'],
            pending_source=self.pending_source)
        checked = self.oracle.verify_attested(raw, deadline=end)
        require(checked.head_cid == head and (self.pid, 1) in checked.native_subjects, D.REFUSED_AUTH)
        cut = self.oracle.committed_cut(checked, participant_id=self.pid, incarnation=1, deadline=end)
        _live_cut(cut)
        proof = P.PROOF.decode(envelope.verify('cpu-departure-proof', body['proof'],
            self.subjects[self.pid]['node_pubkey']).body_bytes)
        request = P.verify_request(proof['request'], self.oracle.run)
        require(S.binding_of(proof) == S.binding_of(self.oracle.run)
            and (proof['participant_id'], proof['incarnation'], proof['observer_pid'], proof['observer_inc']) ==
            (self.donor, 1, self.pid, 1), D.REFUSED_BINDING)
        current = checked.rows.get(('members', '0', P.proof_key(request)))
        if current is None:
            self.pending_source = (cid, head, raw)
            raise JournalPending('original target source has not committed this T06 proof')
        require(current == body['proof'], D.PAYLOAD_FORK)
        verify_retirement_projections(self.oracle.run, proof, checked.rows, cut._sources)
        verify_operator_order(self.oracle, self.operator_intent, request['order'], checked.rows)
        body, complete = verify(self.oracle, checked, final, participant_id=self.donor, incarnation=1, deadline=end)
        handoff = verify_handoff(checked)
        require(handoff['cut_fold_seq'] == 2 and (handoff['donor_pid'], handoff['target_pid']) ==
            (self.donor, self.pid), D.REFUSED_PREDECESSOR)
        state = load_block(handoff['state'], geometry=C.geometry(self.oracle.run), block=0,
            expected_digest=handoff['state_digest'], state_type=BlockInstallState)
        values, _ = C.validate(state, self.oracle.run)
        require(all(row['optimizer_steps']['steps'] == S.cpu_qualification_steps(self.oracle.run) for row in values.values()), D.REFUSED_STATE)
        for pid in body['pids']:
            require(1 < pid < 1 << 31, D.REFUSED_BINDING)
            try: _process_identity(pid)
            except ProcessLookupError: continue
            raise DynError(D.REFUSED_STATE, 'a declared original PID still exists in the kernel')
        cut._participant_fences(); cut._check_current()
        self._original_exit()
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        observed = object.__new__(ObservedDeparture)
        for key, value in dict(checked=checked, source=raw, final=final, proof=body['proof'],
                operator_intent=self.operator_intent, state=handoff['state'],
                donor_pid=self.donor, target_pid=self.pid, revoke_id=complete['revoke_id'],
                declared_pids=tuple(body['pids']), observed_ns=time.monotonic_ns()).items():
            object.__setattr__(observed, key, value)
        self.pending_source = None
        self.observed = observed
        return observed


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    for flag in ('run-dir', 'journal', 'final'): parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--participant-id', required=True)
    parser.add_argument('--timeout-s', type=float, default=30)
    args = parser.parse_args(argv)
    try:
        require(math.isfinite(args.timeout_s) and 0 < args.timeout_s <= 600, D.REFUSED_DEADLINE)
        observer = DepartureObserver(run_dir=args.run_dir, journal=args.journal,
            final=args.final, participant_id=args.participant_id)
        end = time.monotonic()+args.timeout_s
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try: fact = observer.poll(deadline=end)
            except JournalPending:
                time.sleep(min(.01, max(0, end-time.monotonic())))
                continue
            break
    except (DynError, FirstContactError, OSError, sqlite3.Error, ValueError, CleanupIncomplete) as exc:
        print(json.dumps(dict(stage='departure', component_verified=False, acceptance_pass=False, refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(stage='departure', component_verified=True, acceptance_pass=False,
        donor_pid=fact.donor_pid, target_pid=fact.target_pid, revoke_id=fact.revoke_id,
        source_head_cid=fact.checked.head_cid.hex(), state_sha256=ids.sha256(fact.state).hex(),
        declared_pids=list(fact.declared_pids), external_process_tree_closed=False)))
    return 0


if __name__ == '__main__': raise SystemExit(main())
