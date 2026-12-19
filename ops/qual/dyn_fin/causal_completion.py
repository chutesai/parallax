"""Bind live causal history to original process closure and real RPC denial.

Only observations made by the independent readers in this process are input.
The serialized nine-row transcript is an output, never authorization input.
The ordinary CPU executor and three whole-process controls remain separate.
"""
from dataclasses import dataclass
from pathlib import Path
import time

from mesh.control import schema as S
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.committed_reads import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus as D
from ops.qual.dyn_fin.causal_collect import CollectedCausal, check_departure_handoff, check_observed_head
from ops.qual.dyn_fin.causal_fold import frame_served
from ops.qual.dyn_fin.causal_grant_probe import ObservedDepartureDenial
from ops.qual.dyn_fin.causal_process_exit import ObservedDepartureExit
from ops.qual.dyn_fin.causal_progress import ProgressObservation
from ops.qual.dyn_fin.m1 import CAUSAL_STEPS, verify_byte_consistency


@dataclass(frozen=True, init=False)
class CompletedCausal:
    collected: object
    exited: object
    denied: object
    observed_ns: int

    def __init__(self, *args, **kwargs):
        raise DynError(D.REFUSED_AUTH, 'use causal_completion.bind')


def probe_follows_exit(exit_observed_ns, issue_started_ns, health_verified_ns):
    """All three timestamps come from the original controller's monotonic clock."""
    return (all(type(value) is int for value in (exit_observed_ns, issue_started_ns, health_verified_ns))
        and 0 <= exit_observed_ns < issue_started_ns < health_verified_ns)


def bind(collected, exited, denied):
    """Join three independently verified premises without re-timing history."""
    require(type(collected) is CollectedCausal and type(exited) is ObservedDepartureExit
        and type(denied) is ObservedDepartureDenial, D.REFUSED_AUTH,
        'original causal, registered-process and real denial observations required')
    departure = collected.facts['departure']
    # Identity matters: a separately verified other run/subject/final cannot
    # substitute the actual observation this collector linked to its E2/I.
    require(exited.departure is denied.departure is departure, D.REFUSED_RECEIPT)
    probe = denied.probe
    require(probe.checked.run_env == departure.checked.run_env
        and probe.status in (D.INCARNATION_STALE, D.REFUSED_AUTH)
        and (departure.target_pid, 1) in probe.checked.native_subjects
        and departure.observed_ns <= exited.observed_ns
        and probe_follows_exit(exited.observed_ns, probe.issue_started_ns, probe.observed_ns)
        and probe.observed_ns <= denied.observed_ns,
        D.REFUSED_AUTH)
    check_departure_handoff(departure.checked, probe.checked, collected.facts['handoff'].attempt_id)
    check_observed_head(collected.heads, probe.checked)
    from ops.qual.dyn_fin.causal_work import completed_work_history
    history = {}
    for pid in (departure.donor_pid, departure.target_pid):
        progress = collected.facts['progress/'+pid]
        history.update(completed_work_history(progress.checked.rows, participant_id=pid))
    for cut in (collected.facts['handoff'].checked, departure.checked, probe.checked):
        require(completed_work_history(cut.rows) == history, D.REFUSED_RECEIPT,
            'completed work differs from the original participant observations')
    original = collected.facts['progress/'+departure.donor_pid]
    from ops.qual.dyn_fin.causal_departure import verify_fence_history
    verify_fence_history(departure.donor_pid, collected.facts['handoff'].checked.rows,
        departure.checked.rows, probe.checked.rows, progress_sequence=original.heartbeat_sequence)
    request = cbor.decode(probe.request)
    require((request['participant_id'], request['incarnation']) == (departure.donor_pid, 1), D.REFUSED_BINDING)
    ranges = []
    for (domain, _, key), raw in probe.checked.rows.items():
        if domain != 'grants' or not key.startswith('cpu-work/'): continue
        result = S.CPU_WORK_RESULT.decode(raw)
        if result['participant_id'] != departure.donor_pid: continue
        from mesh.data.grants import RANGE
        grant = RANGE.decode(result['grant_bytes'])
        if grant['request_seq'] == request['request_seq']: ranges.append(grant['range_id'])
    require(len(ranges) == 1 and ranges[0] in original.range_ids, D.REFUSED_RECEIPT)
    fact = object.__new__(CompletedCausal)
    for name, value in dict(collected=collected, exited=exited, denied=denied,
            observed_ns=time.monotonic_ns()).items(): object.__setattr__(fact, name, value)
    return fact


def _progress_evidence(progress, *, put):
    require(type(progress) is ProgressObservation and progress.native_source
        and ids.sha256(progress.native_source) == progress.checked.native_source_digest,
        D.REFUSED_DIGEST, 'original native progress export is required')
    work = []
    for (domain, _, key), raw in progress.checked.rows.items():
        if domain != 'grants' or not key.startswith('cpu-work/'): continue
        result = S.CPU_WORK_RESULT.decode(raw)
        if result['participant_id'] == progress.participant_id: work.append((result['capture_seq'], result, raw))
    work.sort(key=lambda row: row[0])
    steps = S.cpu_qualification_steps(progress.checked.run)
    require([seq for seq, _, _ in work] == list(range(1, steps+1)), D.REFUSED_RECEIPT)
    from mesh.data.grants import RANGE
    grants = [RANGE.decode(result['grant_bytes']) for _, result, _ in work]
    require(tuple(g['range_id'] for g in grants) == progress.range_ids, D.REFUSED_RECEIPT)
    reports = [S.CPU_WORK_REPORTS.decode(envelope.open_envelope(result['report'])['body'])
        for _, result, _ in work]
    productive = sum(report['productive_tokens'] for report in reports)
    require(productive == 7*steps, D.REFUSED_RECEIPT)
    return dict(native_source=put(progress.native_source), request=put(progress.request),
        reply=put(progress.reply), heartbeat=put(progress.heartbeat),
        certificate_cid=progress.certificate_cid.hex(), heartbeat_sequence=progress.heartbeat_sequence,
        before=put(progress.before_parameters), after=put(progress.after_parameters),
        numerical_digest=progress.numerical_digest.hex(), grant_ids=list(progress.range_ids),
        grants=[put(result['grant_bytes']) for _, result, _ in work],
        results=[put(raw) for _, _, raw in work],
        receipts=[put(progress.checked.blob(cid)) for cid in progress.completion_cids],
        productive_tokens=productive)


def write(out, completed):
    """Export exact original public evidence, then repeat necessary byte checks.

    This component does not claim the three independent whole-run controls.
    No signer, mutation client, clock override or serialized verdict is used.
    """
    require(type(completed) is CompletedCausal, D.REFUSED_AUTH)
    out = Path(out).absolute()
    require(out.is_dir() and not any(p.is_symlink() for p in (out, *out.parents)), D.REFUSED_AUTH)
    directory = out/'causal-bytes'
    directory.mkdir(mode=0o700)  # Never replace evidence from another invocation.
    total = 0
    saved = {}
    def put(raw):
        nonlocal total
        require(type(raw) is bytes and 0 < len(raw) <= 128 << 20, D.REFUSED_LIMIT)
        digest = ids.sha256(raw).hex()
        if digest not in saved:
            total += len(raw)
            require(total <= 1 << 30, D.REFUSED_LIMIT)
            with (directory/digest).open('xb') as handle: handle.write(raw)
            saved[digest] = dict(path='causal-bytes/'+digest, sha256=digest)
        return dict(saved[digest])

    facts = completed.collected.facts
    departed = facts['departure']
    participant_progress = {pid: _progress_evidence(facts['progress/'+pid], put=put)
        for pid in (departed.donor_pid, departed.target_pid)}
    progress = participant_progress[departed.donor_pid]
    uploaded, folded, installed, handoff = (facts[key] for key in ('upload', 'fold', 'install', 'handoff'))
    rows = {step.step_id: dict(step_id=step.step_id, verified=True) for step in CAUSAL_STEPS}
    rows['signed_join'].update(request=progress['request'], reply=progress['reply'],
        certificate_cid=progress['certificate_cid'], participant_id=departed.donor_pid)
    grant_ids = progress['grant_ids']
    rows['issued_grant'].update(grant_id=grant_ids[0], grant_ids=grant_ids, grants=progress['grants'])
    before, after = progress['before'], progress['after']
    rows['trained_parameter_change'].update(before=before, after=after,
        before_sha256=before['sha256'], after_sha256=after['sha256'])
    productive = progress['productive_tokens']
    rows['actual_token_complete'].update(grant_id=grant_ids[0], grant_ids=grant_ids,
        actual_tokens=productive, productive_tokens_observed=productive,
        results=progress['results'], receipts=progress['receipts'])
    rows['signed_upload'].update(signed=put(uploaded.contribution.signed),
        payload=put(uploaded.contribution.payload), source=put(uploaded.contribution.source))
    receipt_set = E.RECEIPT_SET.decode(folded.receipts)
    require(receipt_set['count'] == len(receipt_set['receipt_bytes']) == len(receipt_set['replica_ids']) == 2,
        D.REFUSED_RECEIPT)
    head = put(folded.head)
    donor = next(s for s in departed.checked.run['cpu_execution']['subjects']
        if s['participant_id'] == departed.donor_pid)
    payload = S.CPU_TRAINED_CONTRIBUTION.decode(uploaded.contribution.payload)
    def clock(checked, head_raw):
        block = E.HEAD.decode(head_raw)
        frame = checked.blob(block['frame_cids'][0])
        served = frame_served(block, frame, binding=S.binding_of(checked.run), signer=donor['node_pubkey'])
        return put(frame), served

    base_frame, before_g = clock(uploaded.contribution.checked, payload['base_head'])
    fold_frame, after_g = clock(installed.checked, folded.head)
    rows['two_copy_receipt_fold_head'].update(copies=2,
        receipt_relay_ids=[peer.hex() for peer in receipt_set['replica_ids']],
        receipts=[put(raw) for raw in receipt_set['receipt_bytes']], head=head, head_sha256=head['sha256'],
        native_source=put(folded.source),
        base_frame=base_frame, fold_frame=fold_frame, committed_G_before=before_g, committed_G_after=after_g)
    state = put(folded.state)
    rows['second_participant_sync_install'].update(installed_head_sha256=head['sha256'],
        committed_state=state, installed_state=put(installed.state), signed_readback=put(installed.signed),
        native_source=put(installed.source))
    rows['progress_heartbeat'].update(signed=progress['heartbeat'], sequence=progress['heartbeat_sequence'])
    drained, adopted = put(handoff.state), put(departed.state)
    rows['drain_handoff_leave'].update(drained_state=drained, adopted_state=adopted,
        drained_state_sha256=drained['sha256'], adopted_state_sha256=adopted['sha256'],
        session_closed=True, departure_committed=True, training_authorized_after_departure=False,
        manifest=put(handoff.manifest), ready=put(handoff.ready), final=put(departed.final),
        operator_intent=put(departed.operator_intent),
        proof=put(departed.proof), native_source=put(departed.source),
        handoff_native_source=put(handoff.source), denial_native_source=put(completed.denied.probe.source),
        registered_root_pid=completed.exited.processes.root_pid,
        registered_descendants=[pid for pid, _ in completed.exited.processes.descendants],
        original_issue=put(completed.denied.probe.request), original_rpc_auth=put(completed.denied.probe.auth),
        issue_response=put(completed.denied.probe.issue_response),
        denial_status=completed.denied.probe.status.name, relay_peer=completed.denied.probe.peer_id.hex(),
        relay_health_request=put(completed.denied.probe.native_request),
        relay_health_auth=put(completed.denied.probe.native_auth),
        relay_health_result=put(completed.denied.probe.native_result))
    faa = {key: dict(signed=put(fact.signed), metadata=put(fact.metadata),
        state=put(fact.state), record=put(fact.record), native_source=put(fact.source))
        for key, fact in facts.items() if key.startswith('faa/')}
    transcript = dict(causal_steps_observed=list(rows.values()), faa_installs=faa,
        participant_progress=participant_progress,
        component_verified=True, acceptance_pass=False,
        whole_process_controls_qualified=False)
    from ops.qual.dyn_fin.causal_artifacts import authorization, snapshot_evidence
    transcript['authorization'] = authorization(uploaded, put)
    transcript['authorization']['fold'] = dict(**snapshot_evidence(folded.checked, put),
        native_source_sha256=folded.checked.native_source_digest.hex(),
        routes=put(folded.checked.blob(folded.checked.run['route_map_cid'])))
    transcript['authorization']['install'] = dict(native_source_sha256=installed.checked.native_source_digest.hex(),
        signed_readback_sha256=ids.sha256(installed.signed).hex())
    verify_byte_consistency(out, transcript)
    return transcript
