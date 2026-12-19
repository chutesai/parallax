"""One live process links original Join/G3/R1 history to its signed upload.

No serialized verified flag supplies history. Priming observes the original
progress proof live; polling then observes the original five-second input.
This proves a causal input link, never an E2, FAA or whole-run acceptance.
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
from mesh.runtime.accepted_cut_export import MAX_BYTES
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.committed_reads import require
from mesh.wire import envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_check import read_bytes
from ops.qual.dyn_fin.causal_contribution_journal import ContributionObserver, ObservedContribution, JournalPending
from ops.qual.dyn_fin.causal_progress import ProgressObservation, verify as verify_progress


@dataclass(frozen=True, init=False)
class UploadObservation:
    progress: object
    contribution: object
    participant_id: str

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use UploadObserver.poll')


def link(progress, contribution):
    require(type(progress) is ProgressObservation and type(contribution) is ObservedContribution,
        D.REFUSED_AUTH, 'original same-process observations required')
    require(progress.checked.run_env == contribution.checked.run_env, D.WRONG_RUN)
    run = progress.checked.run
    pid = progress.participant_id
    subject = next((s for s in run['cpu_execution']['subjects'] if s['participant_id'] == pid), None)
    require(subject is not None, D.REFUSED_AUTH)
    packet = CONTRIBUTION.decode(envelope.verify('trunk-contribution', contribution.signed,
        subject['node_pubkey']).body_bytes)
    payload = S.CPU_TRAINED_CONTRIBUTION.decode(contribution.payload)
    old = S.CONTROL_HEAD.decode(envelope.open_envelope(progress.checked.head_env)['body'])
    current = S.CONTROL_HEAD.decode(envelope.open_envelope(contribution.checked.head_env)['body'])
    require(S.binding_of(packet) == S.binding_of(payload) == S.binding_of(run)
        and (packet['participant_id'], packet['incarnation'], packet['sequence'], packet['actual_tokens']) == (pid, 1, 1, 7*S.cpu_qualification_steps(run))
        and packet['payload_cid'] == ids.cid(contribution.payload)
        and packet['payload_digest'] == ids.sha256(contribution.payload)
        and tuple(payload['range_ids']) == progress.range_ids
        and tuple(payload['completion_cids']) == progress.completion_cids
        and payload['numerical_digest'] == progress.numerical_digest
        and progress.observed_ns <= contribution.observed_ns
        and old['seq'] <= current['seq']
        and (old['seq'] != current['seq'] or progress.checked.head_cid == contribution.checked.head_cid),
        D.REFUSED_RECEIPT, 'signed upload differs from original observed Join/G3/R1 history')
    observed = object.__new__(UploadObservation)
    for name, value in dict(progress=progress, contribution=contribution, participant_id=pid).items():
        object.__setattr__(observed, name, value)
    return observed


class UploadObserver:
    def __init__(self, *, run_dir, journal, participant_id):
        self.input = ContributionObserver(run_dir=run_dir, journal=journal, participant_id=participant_id)
        self.oracle, self.pid, self.progress = self.input.oracle, participant_id, None

    def prime(self, source, *, request, reply, heartbeat, deadline=None):
        require(self.progress is None, D.REFUSED_REPLAY)
        end = time.monotonic()+self.oracle.run['limits']['rpc_query_deadline_ms']/1000
        if deadline is not None: end = min(end, deadline)
        checked = self.oracle.verify_attested(source, deadline=end)
        self.progress = verify_progress(self.oracle, checked, participant_id=self.pid,
            request=request, reply=reply, heartbeat=heartbeat, deadline=end, native_source=source)
        return self.progress

    def poll(self, *, deadline=None):
        require(type(self.progress) is ProgressObservation, D.REFUSED_RECEIPT)
        return link(self.progress, self.input.poll(deadline=deadline))

    def wait(self, *, timeout_s):
        require(type(timeout_s) in (int, float) and math.isfinite(timeout_s) and 0 < timeout_s <= 600, D.REFUSED_DEADLINE)
        end = time.monotonic()+timeout_s
        while True:
            require(time.monotonic() < end, D.REFUSED_DEADLINE)
            try: return self.poll(deadline=end)
            except JournalPending: time.sleep(min(.01, max(0, end-time.monotonic())))


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    for flag in ('run-dir', 'journal'):
        parser.add_argument('--'+flag, type=Path, required=True)
    for flag in ('progress-export', 'join-request', 'join-reply', 'heartbeat', 'boot-dir'):
        parser.add_argument('--'+flag, type=Path)
    parser.add_argument('--participant-id', required=True)
    parser.add_argument('--timeout-s', type=float, default=30)
    args = parser.parse_args(argv)
    manual = (args.progress_export, args.join_request, args.join_reply, args.heartbeat)
    if not ((args.boot_dir is not None and all(p is None for p in manual))
            or (args.boot_dir is None and all(p is not None for p in manual))):
        parser.error('supply --boot-dir or all four original progress evidence paths')
    try:
        observer = UploadObserver(run_dir=args.run_dir, journal=args.journal, participant_id=args.participant_id)
        if args.boot_dir is not None:
            from ops.qual.dyn_fin.causal_progress_journal import ProgressObserver
            progress = ProgressObserver(run_dir=args.run_dir, journal=args.journal,
                boot_dir=args.boot_dir, participant_id=args.participant_id)
            print(json.dumps(dict(stage='watching', component_verified=False, acceptance_pass=False)), flush=True)
            observer.progress = progress.wait(timeout_s=args.timeout_s)
        else:
            observer.prime(read_bytes(args.progress_export, MAX_BYTES), request=read_bytes(args.join_request, 64<<10),
                reply=read_bytes(args.join_reply, 64<<10), heartbeat=read_bytes(args.heartbeat, 64<<10))
        print(json.dumps(dict(stage='progress', component_verified=True, acceptance_pass=False)), flush=True)
        observed = observer.wait(timeout_s=args.timeout_s)
    except (DynError, FirstContactError, OSError, sqlite3.Error, ValueError) as exc:
        print(json.dumps(dict(stage='upload', component_verified=False, acceptance_pass=False, refusal=str(exc)[:240])))
        return 3
    print(json.dumps(dict(stage='upload', component_verified=True, acceptance_pass=False,
        participant_id=observed.participant_id, range_ids=list(observed.progress.range_ids),
        completion_cids=[cid.hex() for cid in observed.progress.completion_cids],
        progress_source_head_cid=observed.progress.checked.head_cid.hex(),
        upload_source_head_cid=observed.contribution.checked.head_cid.hex(),
        signed_cid=ids.cid(observed.contribution.signed).hex(), payload_cid=ids.cid(observed.contribution.payload).hex())))
    return 0


if __name__ == '__main__': raise SystemExit(main())
