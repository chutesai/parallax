"""One keyless process observes Join/G3/R1 -> signed upload -> productive E2.

Every stage uses its original verifier and this process's monotone native
oracle. Historical input cannot be loaded from a caller's success flag. FAA,
receiver installation, handoff and departure remain separate M1 premises.
"""
import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sqlite3
import time

from mesh.node_supervisor.status_codes import FirstContactError
from mesh.runtime.committed_reads import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_fold_journal import FoldObserver
from ops.qual.dyn_fin.causal_contribution_journal import MAX_REPLY, ContributionJournalBusy, _read as input_bytes
from ops.qual.dyn_fin.causal_journal import JournalPending
from ops.qual.dyn_fin.causal_grant_probe import IssueNotRetained
from ops.qual.dyn_fin.causal_progress_journal import ProgressObserver
from ops.qual.dyn_fin.causal_upload import link


@dataclass(frozen=True, init=False)
class OwnerFoldObservation:
    upload: object
    state: bytes
    head: bytes
    receipts: bytes
    weight: int
    source_head_cid: bytes
    checked: object
    source: bytes
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use OwnerFoldObserver.poll')


class OwnerFoldObserver:
    def __init__(self, *, run_dir, journal, boot_dir, participant_id):
        self.fold = FoldObserver(run_dir=run_dir, journal=journal, participant_id=participant_id)
        self.progress_reader = ProgressObserver(run_dir=run_dir, journal=journal,
            boot_dir=boot_dir, participant_id=participant_id)
        require(self.fold.oracle.run_env == self.progress_reader.oracle.run_env
            and self.fold.oracle.anchors.root_pubkey == self.progress_reader.oracle.anchors.root_pubkey,
            D.WRONG_RUN)
        # All stages use ONE externally rooted acceptor/floor/CRL baseline.
        # Input.poll retains its own verified history and exact journal bytes.
        self.progress_reader.oracle = self.fold.oracle
        self.pid = participant_id
        self.progress = self.upload = self.observed = None
        self._input = None
        self._pending_input = None
        self.issue_probe = None

    def _observe_input(self, deadline):
        end = time.monotonic()+self.fold.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        if self._pending_input is not None:
            end = min(end, self._pending_input[1])
        require(time.monotonic() < end, D.REFUSED_DEADLINE)
        # Observe this ONE original signed input under one bounded pure-byte
        # scope. Both original consumers still repeat their own signatures,
        # native source, live authority and unchanged signed packet deadline.
        # No byte cache or current permission survives this observation.
        with cbor.decoding_scope():
            try:
                original = input_bytes(self.fold.journal)
            except JournalPending as exc:
                if self._pending_input is not None and not isinstance(exc, ContributionJournalBusy):
                    raise DynError(D.PAYLOAD_FORK, 'original signed input disappeared during observation') from exc
                # The donor's Issue is committed before training uses the range.
                # Remember it while waiting for the upload, without advancing
                # the native floor or repeatedly authenticating a pinned row.
                if self.issue_probe is not None and self.issue_probe.original_issue is None:
                    self.issue_probe.pin_issue(self.fold.journal, deadline=end)
                raise
            # The heartbeat files may lag this SQLite commit. Pin the source
            # CID (checked against its bytes by input_bytes), request and reply
            # before that wait. Only the live verifiers below can grant credit.
            if self._pending_input is None:
                request = cbor.decode(original[1], max_size=MAX_REPLY)
                require(type(request) is dict and 'deadline' in request, D.REFUSED_BINDING)
                end = min(end, cbor.from_f64be(request['deadline']))
                self._pending_input = original[:3], end
            else:
                require(original[:3] == self._pending_input[0], D.PAYLOAD_FORK,
                    'original signed input changed during observation')
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            if self.issue_probe is not None:
                # Observe the wrapper before authenticating the donor's live
                # pre-fold G3 cut. Component-only histories can lack that wire.
                try:
                    self.issue_probe.pin_issue(self.fold.journal, deadline=end)
                except IssueNotRetained:
                    pass
            progress = self.progress_reader.poll(deadline=end, native_source=original[3])
            while True:
                try:
                    contribution = self.fold.input.poll(deadline=end, expected_input=original)
                    break
                except ContributionJournalBusy:
                    # Keep the pinned bytes and original deadline across a busy read.
                    remaining = end - time.monotonic()
                    require(remaining > 0, D.REFUSED_DEADLINE)
                    time.sleep(min(.01, remaining))
                except JournalPending as exc:
                    raise DynError(D.PAYLOAD_FORK, 'original signed input disappeared during observation') from exc
            upload = link(progress, contribution)
            self._pending_input = None
            return upload

    def poll(self, *, deadline=None):
        """Verify at most one next stage, without blocking on missing rows."""
        if deadline is not None: require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        if self.progress is None:
            # Wait for the actual signed input to pin its original source.
            # Adopting a newer generic checkpoint first would irreversibly
            # advance this shared monotone oracle past that still-live input.
            # Reading selects bytes only: both original consumers below must
            # still verify them live, including the unchanged packet budget.
            self._input = self._observe_input(deadline)
            self.progress = self._input.progress
            return 'progress', self.progress
        if self.upload is None:
            # Both immutable facts were verified live in _observe_input.
            # Reporting the next event grants no new native/effect authority.
            require(self.fold.input.poll(deadline=deadline) is self._input.contribution, D.PAYLOAD_FORK)
            self.upload = self._input
            self._input = None
            return 'upload', self.upload
        if self.observed is None:
            fact = self.fold.poll(deadline=deadline)
            require(fact['participant_id'] == self.pid
                and fact['contribution'] == self.upload.contribution.signed
                and fact['payload'] == self.upload.contribution.payload
                and fact['weight'] > 0, D.REFUSED_RECEIPT)
            observed = object.__new__(OwnerFoldObservation)
            for key, value in dict(upload=self.upload, state=fact['state'], head=fact['head'],
                    receipts=fact['receipts'], weight=fact['weight'], source_head_cid=fact['source_head_cid'],
                    checked=fact['checked'],source=fact['source'],
                    observed_ns=time.monotonic_ns()).items():
                object.__setattr__(observed, key, value)
            require(observed.upload.progress.observed_ns <= observed.upload.contribution.observed_ns
                <= observed.observed_ns, D.REFUSED_RECEIPT)
            self.observed = observed
        return 'fold', self.observed


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    for flag in ('run-dir', 'journal', 'boot-dir'):
        parser.add_argument('--'+flag, type=Path, required=True)
    parser.add_argument('--participant-id', required=True)
    parser.add_argument('--timeout-s', type=float, default=30)
    args = parser.parse_args(argv)
    stage = 'progress'
    try:
        require(math.isfinite(args.timeout_s) and 0 < args.timeout_s <= 600, D.REFUSED_DEADLINE)
        observer = OwnerFoldObserver(run_dir=args.run_dir, journal=args.journal,
            boot_dir=args.boot_dir, participant_id=args.participant_id)
        end = time.monotonic()+args.timeout_s
        print(json.dumps(dict(stage='watching', component_verified=False, acceptance_pass=False)), flush=True)
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try: stage, fact = observer.poll(deadline=end)
            except JournalPending:
                time.sleep(min(.01, max(0, end-time.monotonic())))
                continue
            if stage == 'fold':
                print(json.dumps(dict(stage=stage, component_verified=True, acceptance_pass=False,
                    participant_id=observer.pid, weight=fact.weight,
                    progress_source_head_cid=fact.upload.progress.checked.head_cid.hex(),
                    upload_source_head_cid=fact.upload.contribution.checked.head_cid.hex(),
                    source_head_cid=fact.source_head_cid.hex(), signed_cid=ids.cid(fact.upload.contribution.signed).hex(),
                    source_export_cid=ids.cid(fact.source).hex(),
                    state_sha256=ids.sha256(fact.state).hex(), head_sha256=ids.sha256(fact.head).hex())), flush=True)
                return 0
            print(json.dumps(dict(stage=stage, component_verified=True, acceptance_pass=False)), flush=True)
            stage = 'upload' if stage == 'progress' else 'fold'
    except (DynError, FirstContactError, OSError, sqlite3.Error, ValueError) as exc:
        print(json.dumps(dict(stage=stage, component_verified=False, acceptance_pass=False, refusal=str(exc)[:240])))
        return 3


if __name__ == '__main__': raise SystemExit(main())
