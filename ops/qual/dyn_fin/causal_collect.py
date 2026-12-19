"""Bounded live collection of the original CPU causal components.

Eight independent read-only workers keep a slow FAA replay from hiding the
original five-second signed upload. Each worker owns its original monotone
native verifier; no verifier's floor or clock is reset to consume history.
Only immutable observations verified in this process enter the final link.
External process ownership and a real post-departure denial are still owed;
this component never grants whole-M1 acceptance.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import queue
import sqlite3
import threading
import time
from types import MappingProxyType

from mesh.control import heads as H, schema as S
from mesh.node_supervisor.status_codes import FirstContactError
from mesh.participant.session import crl_trust
from mesh.runtime.committed_reads import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import external_oracle
from ops.qual.dyn_fin.causal_departure_journal import DepartureObserver
from ops.qual.dyn_fin.causal_faa_journal import FaaInstallObserver
from ops.qual.dyn_fin.causal_handoff_journal import HandoffObserver
from ops.qual.dyn_fin.causal_journal import InstallObserver, JournalPending
from ops.qual.dyn_fin.causal_owner_chain import OwnerFoldObserver
from ops.qual.dyn_fin.causal_progress_journal import ProgressObserver


@dataclass(frozen=True)
class ParticipantEvidence:
    journal: Path
    boot: Path


@dataclass(frozen=True, init=False)
class CollectedCausal:
    facts: object
    heads: object
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use CausalCollector.poll')


def _before(left, right):
    require(left.run_env == right.run_env, D.WRONG_RUN)
    return check_head_order(left.head_env, right.head_env)


def check_head_order(left_env, right_env):
    """Compare two independently authenticated control heads for the same run."""
    left_body = envelope.open_envelope(left_env)['body']
    a = S.CONTROL_HEAD.decode(left_body)
    b = S.CONTROL_HEAD.decode(envelope.open_envelope(right_env)['body'])
    require(a['seq'] <= b['seq'] and (a['seq'] != b['seq'] or left_env == right_env),
        D.HEAD_BELOW_FLOOR, 'original causal sources are out of order')
    if b['seq'] == a['seq'] + 1:
        require(b['predecessor_digest'] == ids.sha256(left_body), D.REFUSED_PREDECESSOR,
            'consecutive signed heads name different histories')
    return a, b


def _same_work(progress, checked):
    """Link immutable G bytes without inventing an order for later R1 reads."""
    from ops.qual.dyn_fin.causal_work import completed_work_history

    require(progress.checked.run_env == checked.run_env, D.WRONG_RUN)
    original = completed_work_history(progress.checked.rows, participant_id=progress.participant_id)
    ranges = [S.CPU_WORK_RESULT.decode(raw)['range_id'] for raw, _ in original.values()]
    require(set(ranges) == set(progress.range_ids) and len(ranges) == S.cpu_qualification_steps(checked.run),
        D.REFUSED_RECEIPT)
    require(completed_work_history(checked.rows, participant_id=progress.participant_id) == original,
        D.REFUSED_RECEIPT, 'FAA installation cut differs from the original completed work')
    for cid in progress.completion_cids:
        require(checked.blob(cid) == progress.checked.blob(cid), D.REFUSED_RECEIPT)


def check_departure_handoff(handoff, departure, attempt_id):
    """Retirement must retain the handoff this collector actually observed."""
    _before(handoff, departure)
    run = handoff.run
    home = S.ownership_home(run, cbor.decode(handoff.blob(run['route_map_cid'])), 0)
    require(home is not None, D.REFUSED_BINDING)
    committed_handoff_records(handoff.rows, departure.rows, home, attempt_id)


def committed_handoff_records(handoff_rows, departure_rows, home, attempt_id):
    """Return the exact safe point and READY retained with both receipt sets."""
    point = ('ownership', home, 'safe-point/0')
    original = handoff_rows.get(point)
    require(type(original) is bytes and ids.sha256(original)[:16].hex() == attempt_id
        and departure_rows.get(point) == original, D.REFUSED_ATTEMPT,
        'retirement cites another donor handoff attempt')
    for name in (S.rest('ready', 0, attempt_id), S.rest('receipt', 'manifest', 0, attempt_id),
            S.rest('receipt', 'ready', 0, attempt_id)):
        key = ('ownership', home, name)
        require(type(handoff_rows.get(key)) is bytes and departure_rows.get(key) == handoff_rows[key],
            D.REFUSED_RECEIPT, 'retirement differs from the observed handoff at '+name)
    return original, handoff_rows['ownership', home, S.rest('ready', 0, attempt_id)]


def check_observed_successor(earlier, later):
    """Return the later signed head after checking both readers share one history."""
    def vectors(checked, head):
        bundle = S.HEAD_BUNDLE.decode(checked.blob(head['head_bundle_cid']))
        return (cbor.decode(checked.blob(bundle['source_vector_cid'])),
            cbor.decode(checked.blob(bundle['dependency_vector_cid'])), bundle['snapshot_cid'])

    def exporters(checked, head, snapshot):
        run = checked.run
        fixed = [(head[field], record) for field, record in H.CITED_DOCS]
        return H.dependency_exporters(cbor.decode(checked.blob(snapshot)),
            fixed_documents=(*fixed, *S.run_policy_dependencies(run)),
            run_object=run, fetch=checked.blobs.get)

    with cbor.decoding_scope():
        previous, current = _before(earlier, later)
        require(earlier.anchors == later.anchors, D.WRONG_RUN)
        old_sources, old_deps, old_snapshot = vectors(earlier, previous)
        new_sources, new_deps, new_snapshot = vectors(later, current)
        require(H.compatible_successor(old_sources, new_sources),
            D.REFUSED_PREDECESSOR, 'signed source vector regressed across causal readers')
        # The readers independently authenticated these CRLs on first contact.
        # Check their succession in a fresh store to preserve both live floors.
        crl_trust(later.anchors, (earlier.blob(previous['crl_cid']), previous['time_unix_ms']),
            later.blob(current['crl_cid']), current['time_unix_ms'],
            clock=lambda: time.time_ns()//1_000_000, max_skew_ms=later.run['timing']['max_skew'])
        require(H.dependency_successor(old_deps, new_deps, prev_sources=old_sources,
            new_sources=new_sources, lineage_id=current['lineage_id'],
            previous_exporters=exporters(earlier, previous, old_snapshot),
            current_exporters=exporters(later, current, new_snapshot)),
            D.RECORD_REJECTED, 'signed dependency disappeared without its exporter advancing')
        return current


def check_observed_head(heads, cut):
    """Compare signed heads across independent workers in either arrival order."""
    seq = S.CONTROL_HEAD.decode(envelope.open_envelope(cut.head_env)['body'])['seq']
    if seq in heads:
        require(heads[seq].head_env == cut.head_env, D.HEAD_EQUIVOCATION,
            'independent causal readers observed different signed heads at one sequence')
        return seq

    # Workers have independent first-contact floors. Insert the new cut
    # between its actual neighbors, even when no worker sampled seq +/- 1.
    # Every vector has already passed its own signed snapshot cover.
    lower = max((n for n in heads if n < seq), default=None)
    upper = min((n for n in heads if n > seq), default=None)
    with cbor.decoding_scope():
        if lower is not None:
            check_observed_successor(heads[lower], cut)
        if upper is not None:
            check_observed_successor(cut, heads[upper])
    return seq


class CausalCollector:
    """Start before the real trainer; poll events without blocking other readers.

    Paths are only transport. Exact run/subject/signature/source checks stay
    inside the original component readers. Serialized verdicts are not input.
    The context must be closed, including on a caller's cancellation/error.
    """
    def __init__(self, *, run_dir, participants, final, timeout_s):
        require(type(timeout_s) in (int, float) and math.isfinite(timeout_s)
            and 0 < timeout_s <= 600, D.REFUSED_DEADLINE)
        # Public root authentication and all reader construction spend THIS
        # original allocation; completing startup cannot create another one.
        self.deadline = time.monotonic()+timeout_s
        self.oracle = external_oracle(run_dir)
        require(time.monotonic() < self.deadline, D.REFUSED_DEADLINE)
        run = self.oracle.run
        subjects = [s['participant_id'] for s in run['cpu_execution']['subjects']]
        require(len(subjects) == len(set(subjects)) == 2 and type(participants) is dict
            and set(participants) == set(subjects)
            and all(type(p) is ParticipantEvidence for p in participants.values()), D.REFUSED_AUTH)
        self.donor = run['cpu_ownership']['initial_holder']
        require(self.donor in subjects, D.REFUSED_AUTH)
        self.target = next(pid for pid in subjects if pid != self.donor)
        self.stop = threading.Event()
        self.events = queue.Queue(maxsize=16)
        self.facts = {}
        self.heads = {}
        self.observed = None
        self.pool = None
        self.futures = []
        donor, target = (participants[pid] for pid in (self.donor, self.target))
        self.owner = OwnerFoldObserver(run_dir=run_dir, journal=donor.journal,
            boot_dir=donor.boot, participant_id=self.donor)
        self.faa = {(pid, name): FaaInstallObserver(run_dir=run_dir, journal=paths.journal,
            participant_id=pid, name=name) for pid, paths in participants.items() for name in ('indexer', 'router')}
        self.progress = ProgressObserver(run_dir=run_dir, journal=target.journal,
            boot_dir=target.boot, participant_id=self.target,
            install_readers=(self.faa[self.target, 'indexer'], self.faa[self.target, 'router']))
        self.install = InstallObserver(run_dir=run_dir, journal=target.journal, participant_id=self.target)
        self.handoff = HandoffObserver(run_dir=run_dir, journal=target.journal, participant_id=self.target)
        self.departure = DepartureObserver(run_dir=run_dir, journal=target.journal,
            final=final, participant_id=self.target)
        for oracle in (self.owner.fold.oracle, self.progress.oracle,
                *(reader.oracle for reader in self.faa.values()),
                self.install.oracle, self.handoff.oracle, self.departure.oracle):
            require(oracle.run_env == self.oracle.run_env
                and oracle.anchors == self.oracle.anchors, D.WRONG_RUN)
        require(time.monotonic() < self.deadline, D.REFUSED_DEADLINE)

    def __enter__(self):
        require(self.pool is None and not self.stop.is_set(), D.REFUSED_REPLAY)
        require(time.monotonic() < self.deadline, D.REFUSED_DEADLINE)
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix='m1-causal')
        tasks = [(self._owner, ()), (self._one, ('progress/'+self.target, self.progress)),
            *((self._one, ('faa/'+pid+'/'+name, reader)) for (pid, name), reader in self.faa.items()),
            (self._one, ('install', self.install)), (self._tail, ())]
        try:
            for fn, args in tasks:
                self.futures.append(self.pool.submit(fn, *args))
        except BaseException:
            # A failed __enter__ never reaches the caller's __exit__. Stop
            # and join every original reader already started before letting
            # the startup failure escape; no fact/authority is synthesized.
            self.close()
            raise
        return self

    def close(self):
        self.stop.set()
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def __exit__(self, *exc):
        self.close()

    def _next(self, reader):
        while not self.stop.is_set():
            require(time.monotonic() < self.deadline, D.REFUSED_DEADLINE)
            try: return reader.poll(deadline=self.deadline)
            except JournalPending: self.stop.wait(min(.01, max(0, self.deadline-time.monotonic())))
        return None

    def _one(self, key, reader):
        fact = self._next(reader)
        if fact is not None: self.events.put_nowait((key, fact))

    def _owner(self):
        for expected in ('progress', 'upload', 'fold'):
            result = self._next(self.owner)
            if result is None: return
            stage, fact = result
            require(stage == expected, D.REFUSED_PREDECESSOR)
            key = 'progress/'+self.donor if stage == 'progress' else stage
            self.events.put_nowait((key, fact))

    def _tail(self):
        self._one('handoff', self.handoff)
        if not self.stop.is_set():
            handoff = self.handoff.observed
            self.departure.follow_handoff(handoff.checked, handoff.source)
            self._one('departure', self.departure)

    def poll(self):
        """Return new immutable facts and, only when all linked, the component."""
        require(self.pool is not None and not self.stop.is_set(), D.REFUSED_STATE)
        for future in self.futures:
            if future.done(): future.result()  # A real verifier refusal is terminal.
        require(time.monotonic() < self.deadline, D.REFUSED_DEADLINE)
        new = []
        while True:
            try: key, fact = self.events.get_nowait()
            except queue.Empty: break
            require(key not in self.facts, D.PAYLOAD_FORK)
            cut = fact.contribution.checked if key == 'upload' else fact.checked
            require(cut.run_env == self.oracle.run_env, D.WRONG_RUN)
            seq = check_observed_head(self.heads, cut)
            self.heads[seq] = cut
            self.facts[key] = fact
            new.append((key, fact))
        if len(self.facts) == 11 and self.observed is None:
            self.observed = self._link()
        return tuple(new), self.observed

    def _link(self):
        f = self.facts
        owner, installed, handoff, departure = (f[key] for key in ('fold', 'install', 'handoff', 'departure'))
        require(owner.upload is f['upload'] and owner.upload.progress is f['progress/'+self.donor]
            and owner.weight > 0 and owner.state == installed.state == handoff.state == departure.state
            and owner.head == installed.head
            and (handoff.donor_pid, handoff.target_pid) == (departure.donor_pid, departure.target_pid)
                == (self.donor, self.target), D.REFUSED_RECEIPT)
        _before(owner.upload.contribution.checked, installed.checked)
        _before(installed.checked, handoff.checked)
        check_departure_handoff(handoff.checked, departure.checked, handoff.attempt_id)
        for name in ('indexer', 'router'):
            a, b = (f['faa/'+pid+'/'+name] for pid in (self.donor, self.target))
            require((a.name, a.state, a.record, a.metadata) == (b.name, b.state, b.record, b.metadata), D.REFUSED_DIGEST)
            for pid, fact in ((self.donor, a), (self.target, b)):
                _same_work(f['progress/'+pid], fact.checked)
            _before(a.checked, owner.upload.contribution.checked)
            _before(b.checked, installed.checked)
        observed = object.__new__(CollectedCausal)
        object.__setattr__(observed, 'facts', MappingProxyType(dict(f)))
        object.__setattr__(observed, 'heads', MappingProxyType(dict(self.heads)))
        object.__setattr__(observed, 'observed_ns', time.monotonic_ns())
        return observed


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--participant', nargs=3, action='append', metavar=('ID', 'JOURNAL', 'BOOT'), required=True)
    parser.add_argument('--final', type=Path, required=True)
    parser.add_argument('--timeout-s', type=float, default=30)
    args = parser.parse_args(argv)
    try:
        require(len(args.participant) == 2 and len({r[0] for r in args.participant}) == 2, D.REFUSED_AUTH)
        paths = {pid: ParticipantEvidence(Path(journal), Path(boot)) for pid, journal, boot in args.participant}
        with CausalCollector(run_dir=args.run_dir, participants=paths, final=args.final, timeout_s=args.timeout_s) as collector:
            print(json.dumps(dict(stage='watching', component_verified=False, acceptance_pass=False)), flush=True)
            while True:
                events, observed = collector.poll()
                for stage, _ in events:
                    print(json.dumps(dict(stage=stage, component_verified=True, acceptance_pass=False)), flush=True)
                if observed is not None:
                    print(json.dumps(dict(stage='causal-components', component_verified=True, acceptance_pass=False,
                        state_sha256=ids.sha256(observed.facts['fold'].state).hex(),
                        external_process_tree_closed=False, post_departure_denial_observed=False)), flush=True)
                    return 0
                collector.stop.wait(.01)
    except (DynError, FirstContactError, OSError, sqlite3.Error, ValueError) as exc:
        print(json.dumps(dict(stage='causal-components', component_verified=False, acceptance_pass=False,
            refusal=str(exc)[:240])), flush=True)
        return 3


if __name__ == '__main__': raise SystemExit(main())
