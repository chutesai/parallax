"""Independent original R1 observations, including a pre-G3 stopped subject.

A signed acknowledged heartbeat proves declared liveness counters, never
numerical work. In particular, repeated acknowledgments cannot move the
original signed TRAINING/progress deadline. Real stop actuation, elapsed
T_rank, watchdog exit and healthy-relay renewal refusal remain separate
premises of the stopped-trainer control.
"""
from dataclasses import dataclass
import time

from mesh.control import members as M, schema as S
from mesh.runtime.committed_reads import require
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.wire import cbor, envelope
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle
from ops.qual.dyn_fin.causal_collect import _before
from ops.qual.dyn_fin.causal_heartbeat import verify_progress_ack


@dataclass(frozen=True, init=False)
class ObservedLiveness:
    participant_id: str
    checked: object
    source: bytes
    heartbeat: bytes
    heartbeat_sequence: int
    rank_progress: tuple
    rank_baseline: tuple
    rank_progress_at: tuple
    training_entitled: bool
    training_started_unix_ms: int
    original_rank_deadline_unix_ms: int
    fresh_until: int
    observed_ns: int
    observed_unix_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use LivenessObserver.observe')


class LivenessObserver:
    def __init__(self, *, run_dir, participant_id):
        self.oracle = external_oracle(run_dir)
        run = self.oracle.run
        require(run['v'] == 2 and run['execution_profile'] in ('cpu', 'sim')
            and run['rank_count'] == 1 and run.get('cpu_lifecycle', {}).get('v') == 2,
            D.REFUSED_POLICY)
        self.subject = next((s for s in run['cpu_execution']['subjects']
            if s['participant_id'] == participant_id), None)
        require(self.subject is not None, D.REFUSED_AUTH)
        self.pid = participant_id

    def observe(self, source, heartbeat, *, observer_id, deadline=None):
        run = self.oracle.run
        end = time.monotonic()+run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        require(type(source) is bytes and type(heartbeat) is bytes, D.RECORD_REJECTED)
        with cbor.decoding_scope():
            checked = self.oracle.verify_attested(source, deadline=end)
            return self._from_checked(checked, source, heartbeat, observer_id=observer_id, end=end)

    def _from_checked(self, checked, source, heartbeat, *, observer_id, end):
        # Called immediately after this SAME oracle's original full native
        # verification, within one query. committed_cut repeats its current
        # accepted floor, run/source/lease/fence and clock guards below.
        run = self.oracle.run
        require((observer_id, 1) in checked.native_subjects, D.REFUSED_AUTH)
        cut = self.oracle.committed_cut(checked, participant_id=observer_id, incarnation=1, deadline=end)
        _live_cut(cut)
        head = S.CONTROL_HEAD.decode(envelope.open_envelope(checked.head_env)['body'])
        policy = S.POLICY_COPIES.decode(checked.blob(head['policy_cid']))
        require(policy['run_status'] in ('TRAINING', 'DRAINING'), D.REFUSED_STATE)
        started = policy.get('training_started_unix_ms')
        require(type(started) is int and 0 < started <= head['time_unix_ms'], D.REFUSED_DEADLINE)
        member = M.PARTICIPANT_RECORD.decode(checked.row('members', '0', 'part/'+self.pid,
            M.PARTICIPANT_RECORD))
        session = M.SESSION_RECORD.decode(checked.row('members', '0', 'sess/'+self.pid,
            M.SESSION_RECORD))
        require((member['participant_id'], member['incarnation'], member['status'], member['node_pubkey']) ==
            (self.pid, 1, 'live', self.subject['node_pubkey']) and not member.get('pending_revoke_id')
            and session['incarnation'] == 1 and int(session['lease_id']) > 0
            and not any(key == f'fence/{self.pid}/1' for _, _, key in checked.rows), D.REFUSED_AUTH)
        body = verify_progress_ack(run, self.subject, checked.rows, session, heartbeat)
        now = time.time_ns()//1_000_000
        received = session['progress_observed_at']
        rank_at = session['rank_progress_at'][0]
        rank_deadline = max(rank_at, started)+run['timing']['T_rank']
        require(session['fresh_until'] > now and 0 < rank_at <= received
            and received <= head['time_unix_ms']+run['timing']['max_skew']
            and received <= rank_deadline
            and -run['timing']['max_skew'] <= now-body['time_unix_ms'] <=
                run['timing']['T_hb_max']+run['timing']['max_skew'], D.HEAD_STALE)
        _live_cut(cut)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        observed_unix_ns, observed_ns = time.time_ns(), time.monotonic_ns()
        observed = object.__new__(ObservedLiveness)
        for name, value in dict(participant_id=self.pid, checked=checked, source=source,
                heartbeat=heartbeat, heartbeat_sequence=body['sequence'],
                rank_progress=tuple(session['rank_progress']), rank_baseline=tuple(session['rank_baseline']),
                rank_progress_at=tuple(session['rank_progress_at']), training_entitled=session['training_entitled'],
                training_started_unix_ms=started, original_rank_deadline_unix_ms=rank_deadline,
                fresh_until=session['fresh_until'], observed_ns=observed_ns,
                observed_unix_ns=observed_unix_ns).items():
            object.__setattr__(observed, name, value)
        return observed


class JournalLivenessObserver(LivenessObserver):
    """Select exact original WAL/native/R1 bytes without caller verdict input."""
    def __init__(self, *, run_dir, participant_id, journal, boot_dir, observer_id):
        from pathlib import Path
        super().__init__(run_dir=run_dir, participant_id=participant_id)
        require(any(s['participant_id'] == observer_id for s in
            self.oracle.run['cpu_execution']['subjects']), D.REFUSED_AUTH)
        self.journal, self.boot, self.observer_id = Path(journal), Path(boot_dir), observer_id
        self.last_source = self.observed = None

    def poll(self, *, deadline=None):
        from mesh.participant.cpu_heartbeat_evidence import history, inventory
        from ops.qual.dyn_fin.causal_check import read_bytes
        from ops.qual.dyn_fin.causal_fold_journal import _latest
        from ops.qual.dyn_fin.causal_journal import JournalPending
        from ops.qual.dyn_fin.causal_progress_journal import _retained_ack
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        with cbor.decoding_scope():
            cid, head, source = _latest(self.journal, limit=self.oracle.run['retained_head_window'])
            if cid == self.last_source:
                raise JournalPending('no new original native liveness source')
            checked = self.oracle.verify_attested(source, deadline=end)
            require(checked.head_cid == head, D.REFUSED_BINDING)
            session = M.SESSION_RECORD.decode(checked.row('members', '0', 'sess/'+self.pid,
                M.SESSION_RECORD))
            sequence = session['heartbeat_seq']
            path = self.boot/'heartbeat.cbor'
            try: retained = inventory(history(path))
            except FileNotFoundError: retained = {}
            if sequence in retained:
                heartbeat = _retained_ack(retained[sequence])
            else:
                try: heartbeat = read_bytes(path, 64 << 10)
                except FileNotFoundError as exc:
                    raise JournalPending('original R1 acknowledgment not retained yet') from exc
                # Selection alone grants nothing. The original signature,
                # exact R1 body hash and current source checks still follow.
                body = M.HEARTBEAT.decode(envelope.verify('heartbeat', heartbeat,
                    self.subject['node_pubkey']).body_bytes)
                require(S.binding_of(body) == S.binding_of(self.oracle.run)
                    and (body['participant_id'], body['incarnation']) == (self.pid, 1), D.REFUSED_BINDING)
                if body['sequence'] != sequence:
                    raise JournalPending('exact original R1 acknowledgment not retained yet')
            observed = self._from_checked(checked, source, heartbeat,
                observer_id=self.observer_id, end=end)
            self.last_source, self.observed = cid, observed
            return observed


def unchanged_progress(earlier, later):
    """Link two actual R1 observations; this does not prove elapsed expiry."""
    require(type(earlier) is type(later) is ObservedLiveness, D.REFUSED_AUTH)
    require(earlier.checked.run_env == later.checked.run_env
        and earlier.participant_id == later.participant_id, D.WRONG_RUN)
    require(earlier.observed_ns < later.observed_ns
        and earlier.heartbeat_sequence < later.heartbeat_sequence, D.REFUSED_PREDECESSOR)
    _before(earlier.checked, later.checked)
    require((earlier.rank_progress, earlier.rank_baseline, earlier.rank_progress_at,
            earlier.training_entitled, earlier.training_started_unix_ms, earlier.original_rank_deadline_unix_ms) ==
        (later.rank_progress, later.rank_baseline, later.rank_progress_at,
            later.training_entitled, later.training_started_unix_ms, later.original_rank_deadline_unix_ms)
        and later.fresh_until >= earlier.fresh_until, D.REFUSED_RECEIPT,
        'R1 liveness cannot reset the original numerical progress deadline')
    return True


def unrenewed_session(earlier, later):
    """Compare two fully checked original cuts; no expiry/refusal credit.

    Zero numerical progress can coexist with real R1 renewal. This separate
    predicate requires the exact SAME original acknowledgment and complete
    SessionRecord under a genuine later signed head, rather than accepting
    an unchanged counter, a repeated export, or an unsigned refusal status.
    """
    require(type(earlier) is type(later) is ObservedLiveness, D.REFUSED_AUTH)
    require(earlier.checked.run_env == later.checked.run_env
        and earlier.participant_id == later.participant_id, D.WRONG_RUN)
    require(earlier.observed_ns < later.observed_ns
        and earlier.checked.head_cid != later.checked.head_cid, D.REFUSED_PREDECESSOR)
    _before(earlier.checked, later.checked)
    pid = earlier.participant_id
    require((earlier.heartbeat, earlier.heartbeat_sequence, earlier.rank_progress,
            earlier.rank_baseline, earlier.rank_progress_at, earlier.training_entitled,
            earlier.training_started_unix_ms, earlier.original_rank_deadline_unix_ms, earlier.fresh_until) ==
        (later.heartbeat, later.heartbeat_sequence, later.rank_progress,
            later.rank_baseline, later.rank_progress_at, later.training_entitled,
            later.training_started_unix_ms, later.original_rank_deadline_unix_ms, later.fresh_until)
        and earlier.checked.row('members', '0', 'sess/'+pid, M.SESSION_RECORD) ==
            later.checked.row('members', '0', 'sess/'+pid, M.SESSION_RECORD),
        D.REFUSED_RECEIPT, 'the original session or R1 acknowledgment was renewed or changed')
    return True


def main(argv=None):
    import argparse
    import json
    import sqlite3
    from pathlib import Path
    from mesh.node_supervisor.status_codes import FirstContactError
    from mesh.runtime.accepted_cut_export import MAX_BYTES
    from ops.qual.dyn_fin.causal_check import read_bytes
    from ops.qual.dyn_fin.causal_journal import JournalPending
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    original = parser.add_mutually_exclusive_group(required=True)
    original.add_argument('--export', type=Path)
    original.add_argument('--journal', type=Path)
    parser.add_argument('--heartbeat', type=Path)
    parser.add_argument('--boot-dir', type=Path)
    for flag in ('participant-id', 'observer-id'):
        parser.add_argument('--'+flag, required=True)
    args = parser.parse_args(argv)
    if args.export is not None:
        if args.heartbeat is None or args.boot_dir is not None:
            parser.error('--export requires --heartbeat and forbids --boot-dir')
    elif args.boot_dir is None or args.heartbeat is not None:
        parser.error('--journal requires --boot-dir and forbids --heartbeat')
    try:
        reader = (LivenessObserver(run_dir=args.run_dir, participant_id=args.participant_id)
            if args.export is not None else JournalLivenessObserver(run_dir=args.run_dir,
                participant_id=args.participant_id, journal=args.journal,
                boot_dir=args.boot_dir, observer_id=args.observer_id))
        # File IO belongs to this original observation's sealed budget too.
        end = time.monotonic()+reader.oracle.run['limits']['rpc_query_deadline_ms']/1000
        observed = (reader.observe(read_bytes(args.export, MAX_BYTES), read_bytes(args.heartbeat, 64 << 10),
            observer_id=args.observer_id, deadline=end) if args.export is not None else reader.poll(deadline=end))
    except (DynError, FirstContactError, OSError, ValueError, sqlite3.Error, JournalPending) as exc:
        print(json.dumps(dict(component_verified=False, work_verified=False, acceptance_pass=False,
            whole_process_control_qualified=False, refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(component_verified=True, work_verified=False, acceptance_pass=False,
        whole_process_control_qualified=False, participant_id=observed.participant_id,
        source_head_cid=observed.checked.head_cid.hex(), heartbeat_sequence=observed.heartbeat_sequence,
        rank_progress=observed.rank_progress, training_entitled=observed.training_entitled,
        original_rank_deadline_unix_ms=observed.original_rank_deadline_unix_ms)))
    return 0


if __name__ == '__main__': raise SystemExit(main())
