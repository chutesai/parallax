"""Independently reproduce the first productive N state from an accepted FIFO and two-copy packets."""
from dataclasses import dataclass
import time

from mesh.control import schema as S
from mesh.control.native_faa_paging import accepted_work
from mesh.runtime.committed_reads import CommittedReadCut
from mesh.runtime.fleet_native_faa_verifier import ServiceRows
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class ReplayedRound:
    parent: bytes
    queue: bytes
    canonical: object
    state: bytes
    evidence: bytes
    expiry_ms: int


def replay(cut, name):
    from mesh.runtime.async_canonical_faa import FaaAsyncAdmission, canonical_async_set
    from mesh.runtime.cpu_faa_packets import verify_receipts
    from mesh.runtime.cpu_faa_work import measure_norm
    from mesh.runtime.fleet_faa_read import verify_copies
    from mesh.runtime.fleet_native_faa import accepted_version
    from mesh.runtime.fleet_screen import AuthenticatedContribution, load_aggregation_policy, screen_packets, snapshot_weight
    from mesh.runtime.native_faa_pages import assemble
    from mesh.runtime.native_faa_pending import authenticated
    from mesh.runtime.native_faa_round_math import update
    from mesh.runtime.native_faa_round_screen import vector
    from mesh.runtime.native_faa_work import window
    from mesh.runtime.native_faa_work_source import original_import
    from mesh.runtime.native_replay_jobs import _qualify
    from mesh.runtime.native_training_admission import NativeTrainingAdmission

    require(type(cut) is CommittedReadCut and name in S.FAA_NAMES and accepted_work(cut._run), D.REFUSED_POLICY)
    run = cut._run
    cut._participant_fences()
    require(cut.policy().value['run_status'] == 'TRAINING', D.REFUSED_STATE)
    rows = {k:v for (d,p,k), v in cut._rows.items() if (d,p) == ('services','0')}
    from mesh.runtime.native_faa_round_history import previous
    parent = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2)
    seen, reference = previous(cut, parent)
    accepted_version(cut, parent, name)
    raw = assemble(parent.value, run, cut.blob, boundary=cut._check_current)
    verify_copies(cut, parent.value, raw)
    queue = cut.record('services', 'faa-pending/'+name, S.FAA_PENDING_V2)
    entries = cbor.decode(cut.blob(queue.value['entries_cid']))
    requests = authenticated(run, rows, name, entries)[:run['limits']['faa_contributor_batch']]
    require(bool(requests), D.RETRY_UNAVAILABLE)
    policy = load_aggregation_policy(run)
    policy_cid = ids.cid(cbor.encode(policy))
    admissions, contributions, snapshots, evidence, deadlines = [], {}, {}, set(), []
    for request in requests:
        pid, inc = request['participant_id'], request['incarnation']
        subject = CommittedReadCut(cut.keeper, binding=cut.binding, participant_id=pid, incarnation=inc,
                                   budget=cut.budget, cache=cut.cache, fetch=cut._fetch)
        require(subject.head_cid == cut.head_cid, D.HEAD_BELOW_FLOOR)
        subject._participant_fences()
        work = S.PRODUCTIVE_WORK_EVIDENCE_V2.decode(cut.blob(request['work_cid']))
        wid = work['work_id'].hex()
        original, _, index = original_import(run, rows, wid, cut.blob)
        require(original == work, D.REFUSED_DIGEST)
        require(time.time_ns()//1_000_000 < work['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        history = window(subject, work['capture_seq'])
        origins = [item['origin'] for item in history]
        source = cbor.encode(dict(v=1, origins=origins))
        mask = b''.join(item['assignment']['mask'] for item in history)
        member, _, eligibility = _qualify(subject, cbor.decode(history[-1]['checkpoint']['request'])['join_certificate'])
        require(member['node_pubkey'] == work['producer_pubkey'] and eligibility.data_throughput(pid, inc) > 0,
                D.REFUSED_CAPACITY)
        require(origins[-1]['job'] == index['job'] and min(o['expires'] for o in origins) ==
                work['original_deadline_unix_ms'] and cut.blob(work['measurement_cid']) == mask and
                sum(mask) == work['productive_unmasked_tokens'] and
                dict((d['cid'], d['record']) for d in cbor.decode(cut.blob(work['dependencies']))).get(ids.cid(source)) ==
                'native-faa-update-inputs' and cut.blob(ids.cid(source)) == source, D.REFUSED_RECEIPT)
        cert = S.NATIVE_FAA_WORK_CERT_V2.decode(rows['native-faa-work-cert/'+wid])
        copies = rows[S.rest('receipt','faa-packet',wid,0)]
        verify_receipts(ServiceRows(cut), copies, cert['work'], cert['metadata'], binding=cut.binding, fetch=cut.blob)
        admitted = FaaAsyncAdmission.from_cut(cut, name=name, participant_id=pid, incarnation=inc,
            sequence=request['seq'], work_key='productive-work/'+wid, deadline=cut.budget.deadline)
        require(admitted.raw not in contributions, D.REFUSED_DUPLICATE)
        admissions.append(admitted)
        contributions[admitted.raw] = AuthenticatedContribution(pid, inc, request['seq'], admitted.packet,
            cbor.from_f64be(work['norm']), admitted.actual_tokens, admitted.staleness)
        snapshots[pid,inc] = NativeTrainingAdmission(run).from_cut(subject, domain='services')
        evidence.add(request['packet_cid'])
        deadlines.append(work['original_deadline_unix_ms'])
        subject._participant_fences()
        subject._check_current()

    def current():
        cut._participant_fences()
        cut._check_current()
        require(time.time_ns()//1_000_000 < min(deadlines), D.REFUSED_DEADLINE)

    def terminal_weights(unique):
        current()
        now = time.time_ns()//1_000_000
        return [(body, item, view, snapshot_weight(item, snapshots[item.participant_id,item.incarnation],
                run=run, policy_cid=policy_cid, now_ms=now)) for body, item, view in unique]

    current()
    if reference is None:
        reference = vector(name, admissions[0].packet)
    screened = screen_packets(tuple(contributions), run=run, policy=policy, original_seen=seen,
        authenticate=contributions.__getitem__, decode=lambda packet:vector(name, packet),
        payload_norm=lambda packet:measure_norm(name, packet), terminal_weights=terminal_weights, reference=lambda:reference)
    canonical = canonical_async_set(screened, tuple(admissions))
    state = update(run, parent.value, raw, canonical, boundary=current)
    current()
    return ReplayedRound(parent.raw, queue.raw, canonical, state, cbor.encode(sorted(evidence)), min(deadlines))


def candidate(initial, rows, measured, *, name, verifier_key):
    from mesh.runtime.fleet_proofs import CandidateInputs, FaaSnapshot
    from mesh.runtime.native_faa_round_assignment import issued, next_version
    from mesh.runtime.native_first_proof import IssuedAssignment

    version = next_version(initial.run, name, measured.parent)
    assignment, context = issued(rows, initial, name, measured.parent)
    entries = cbor.decode(measured.canonical.accepted_entries)
    consumed = cbor.encode(cbor.sorted_iarray([dict(stream_id=e['participant_id'], seq=e['seq'])
                                               for e in entries], ('stream_id',)))
    filtered = cbor.encode(sorted({ids.cid(body) for body in measured.canonical.payloads}))
    snapshot = FaaSnapshot(name, measured.state)
    state_cid = ids.cid(snapshot.raw)
    def matches(inputs, raw):
        value = S.CANDIDATE_PREIMAGE.decode(raw)
        return (inputs.parent_bytes == measured.parent and inputs.evidence_bytes == measured.evidence
                and inputs.consumed_vector_bytes == consumed and inputs.filtered_set_bytes == filtered
                and inputs.prepared.raw == measured.state and value['state_cid'] == state_cid
                and value['rank_digests'] == [ids.sha256(measured.state)])
    return CandidateInputs(initial.policy.raw, 'faa', name, version + 1, version, initial.run['standby_policy']['standby_generation'],
        measured.parent, measured.evidence, consumed, filtered, assignment, context, snapshot, verifier_key,
        IssuedAssignment(assignment, context), matches)
