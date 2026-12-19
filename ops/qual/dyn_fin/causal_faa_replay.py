"""Replay the first canonical CPU FAA round from its original signed inputs.

This is read-only arithmetic evidence. Retained CAS guard bytes identify the
original parent and screen source; they are never turned into etcd revisions,
leases or permission to repeat a historical effect. Every live check uses the
observer's current clock and its already authenticated native cut.
"""
from fractions import Fraction
from types import SimpleNamespace
import time

from mesh.control import members as M, schema as S, txn as T
from mesh.control.services.cpu_screen import KEY, verify as verify_screen
from mesh.control.services.cpu_ownership import CpuOwnership
from mesh.control.services.reputation import REPUTATION_RECORD, _reputation_factor
from mesh.runtime import cpu_faa_packets as F, cpu_faa_work as W, cpu_lifecycle as L
from mesh.runtime.aggregation.robust import ContributionView, RoundScreen, load_aggregation_policy, terminal_merge_weight
from mesh.runtime.async_canonical_faa import CanonicalAsyncSet, _faa_work_binding
from mesh.runtime.async_contrib import async_policy, sealed_staleness_weight, version_delta
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.committed_reads import require
from mesh.runtime.cpu_faa_apply import apply, vector
from mesh.runtime.cpu_faa_closure import work_source
from mesh.runtime.cpu_faa_import import cert_key, receipt_key
from mesh.runtime.cpu_trained_screen import CpuTrainedScreenSource
from mesh.runtime.fleet_cpu_capture import _live_cut
from mesh.runtime.fleet_screen import ScreenDecision
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D
from ops.qual.dyn_fin.causal import CheckedCut


def _guards(raw):
    values = cbor.decode(raw)
    require(type(values) is list and values, D.REFUSED_RECEIPT)
    result = {}
    for row in values:
        require(type(row) is dict and type(row.get('key')) is str
            and row['key'] not in result, D.REFUSED_RECEIPT)
        if 'absent' in row:
            require(set(row) == {'key', 'absent'} and row['absent'] is True, D.REFUSED_RECEIPT)
            value = None
        else:
            require(set(row) == {'key', 'value', 'revision', 'lease'} and type(row['value']) is bytes
                and type(row['revision']) is int and row['revision'] > 0
                and type(row['lease']) is int and row['lease'] >= 0,
                D.REFUSED_RECEIPT)
            value = row['value']
        result[row['key']] = value
    return result


def _policy(oracle, checked):
    run, anchors = oracle.run, oracle.anchors
    return E.OwnerPolicy.authenticate(oracle.run_env, cbor.decode(checked.blob(run['route_map_cid'])),
        root_pubkey=anchors.root_pubkey, cluster_genesis_env=anchors.cluster_genesis_env,
        control_service_cert_env=anchors.control_service_cert_env, now_ms=time.time_ns()//1_000_000,
        capability_limits=checked.blob(run['capability_limits']),
        cluster_map=cbor.decode(checked.blob(run['cluster_map_cid'])),
        cluster_geneses=checked.blob(run['cluster_geneses_cid']) if 'cluster_geneses_cid' in run else None)


def verify(oracle, checked, *, name, participant_id, deadline):
    require(type(checked) is CheckedCut and checked.run_env == oracle.run_env
        and (participant_id, 1) in checked.native_subjects, D.REFUSED_AUTH)
    run = oracle.run
    L.work_policy(run)
    require(name in W.KERNELS, D.REFUSED_BINDING)
    cut = oracle.committed_cut(checked, participant_id=participant_id, incarnation=1, deadline=deadline)
    _live_cut(cut)
    record = cut.record('services', 'faa/'+name, S.FAA_RECORD_V2).value
    require((record['name'], record['term'], record['version'], record['base'], record['round'], record['settlement'])
        == (name, 2, 1, 0, 1, 'canonical'), D.REFUSED_PREDECESSOR)
    proposal_raw = checked.blob(record['proposal_cid'])
    proposal = S.CPU_FAA_ROUND_PROPOSAL.decode(proposal_raw)
    require(ids.sha256(proposal_raw) == record['proposal_digest'] and S.binding_of(proposal) == S.binding_of(run)
        and (proposal['name'], proposal['version'], proposal['parent_cid'], proposal['state_cid'], proposal['accepted_set_cid'])
        == (name, 1, record['source_cid'], record['state_cid'], record['accepted_set_cid']), D.REFUSED_BINDING)
    parent_raw = cut.record('services', 'faa/'+name+'/0', S.FAA_RECORD_V2).raw
    parent = S.FAA_RECORD_V2.decode(parent_raw)
    require(ids.cid(parent_raw) == proposal['parent_cid'] and S.binding_of(parent) == S.binding_of(run)
        and (parent['name'], parent['term'], parent['version'], parent['settlement']) == (name, 1, 0, 'canonical'),
        D.REFUSED_PREDECESSOR)
    base = checked.blob(parent['state_cid'])
    require(ids.sha256(base) == parent['state_digest'] and base == L.faa_seed(run, name, checked.blob), D.REFUSED_DIGEST)
    aggregate_raw = cut.record('services', 'aggregation/'+name+'/1', S.FAA_AGGREGATION_SET).raw
    aggregate = S.FAA_AGGREGATION_SET.decode(aggregate_raw)
    require(ids.cid(aggregate_raw) == proposal['aggregation_cid'] and S.binding_of(aggregate) == S.binding_of(run)
        and (aggregate['object_id'], aggregate['term'], aggregate['round_id']) == (name, 2, 1), D.REFUSED_BINDING)
    guards = _guards(checked.blob(aggregate['dependencies']))
    require(guards.get('faa/'+name) == parent_raw and 'root/aggregation/'+name in guards
        and guards['root/aggregation/'+name] is None and guards.get(KEY) is not None
        and guards.get('policy') == cut.policy().raw, D.REFUSED_PREDECESSOR)
    subjects = sorted(s['participant_id'] for s in run['cpu_execution']['subjects'])
    pending = S.FAA_PENDING_V2.decode(guards.get('faa-pending/'+name))
    pending_raw = checked.blob(pending['entries_cid'])
    require(pending['name'] == name and pending['count'] == len(subjects)
        and cbor.decode(pending_raw) == sorted(S.rest('faa-admit', name, pid, 1, 1) for pid in subjects)
        and ids.sha256(pending_raw) == pending['entries_digest'], D.REFUSED_RECEIPT)
    pending_guard = next(row for row in cbor.decode(checked.blob(aggregate['dependencies']))
        if row['key'] == 'faa-pending/'+name)
    require(aggregate['source_revision'] == pending_guard['revision'], D.REFUSED_PREDECESSOR)
    policy = _policy(oracle, checked)
    policy.check(run, SimpleNamespace(value=guards['policy']), checked.blob)
    source, head, rows = verify_screen(guards[KEY], run=run, fetch=checked.blob, control_key=checked.control_pubkey)
    now_ms = time.time_ns()//1_000_000
    require(head['policy_cid'] == aggregate['policy_cid'] == ids.cid(guards['policy'])
        and 0 <= now_ms-head['time_unix_ms'] <= run['timing']['T_stale'], D.HEAD_STALE)
    cursor = M.PROJECTION_CURSOR.decode(guards.get('source/'+KEY))
    require((cursor['source_partition'], cursor['source_lineage'], cursor['source_generation'], cursor['floor_generation'],
        cursor['source_revision'], cursor['source_digest'], cursor['dependencies']) ==
        ('0', run['lineage_id'], source['source_generation'], source['source_generation'], source['source_revision'],
         source['source_digest'], source['dependencies']), D.REFUSED_PREDECESSOR)
    ownership = CpuOwnership(run, owner_policy=policy, read_blob=checked.blob)
    screen_source = CpuTrainedScreenSource(run, ownership=ownership, fetch=checked.blob)
    combined = cbor.sorted_iarray([dict(domain=d, partition=p, k=k, row=raw)
        for (d, p, k), raw in checked.rows.items()], ('domain', 'partition', 'k'))
    requests = [S.FAA_SUBMIT.decode(raw) for raw in proposal['requests']]
    require([r['participant_id'] for r in requests] == subjects, D.REFUSED_RECEIPT)
    admissions, payloads, views, weights, entries = [], [], [], [], []
    for request in requests:
        require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
        pid = request['participant_id']
        live = oracle.committed_cut(checked, participant_id=pid, incarnation=1, deadline=deadline)
        _live_cut(live)
        member_raw = rows.get(('members', '0', 'part/'+pid))
        require(member_raw is not None, D.REFUSED_AUTH)
        member = M.PARTICIPANT_RECORD.decode(member_raw)
        current = live.current_participant(pid).value
        require((member['participant_id'], member['incarnation'], member['status']) == (pid, 1, 'live')
            and not member.get('pending_revoke_id') and all(member[k] == current[k]
                for k in ('node_pubkey', 'admitted_unix_ms', 'package_digest', 'term'))
            and all(k != f'fence/{pid}/1' for _, _, k in rows), D.REFUSED_AUTH)
        member_source = M.SOURCE_MEMBER.decode(guards.get('src/member/'+pid))
        require(ids.sha256(member_raw) == member_source['source_digest'], D.REFUSED_PREDECESSOR)
        akey = S.rest('faa-admit', name, pid, 1, 1)
        # T25 consumes the live admission. Its ORIGINAL bytes remain in the
        # accepted aggregation's guarded inventory and original T24 receipt;
        # requiring a new live row here would reject every completed round.
        admission_raw = guards.get(akey)
        require(type(admission_raw) is bytes, D.REFUSED_RECEIPT)
        admission = S.FAA_ADMISSION_V2.decode(admission_raw)
        require(S.binding_of(admission) == S.binding_of(run)
            and (admission['name'], admission['term'], admission['contributor_pid'], admission['contributor_inc'], admission['seq'])
                == (name, 1, pid, 1, 1), D.REFUSED_BINDING)
        work_raw = checked.blob(request['work_cid'])
        work = work_source(work_raw, run=run, rows=combined)
        cert_raw = checked.row('services', '0', cert_key(work), S.CPU_FAA_WORK_CERT)
        cert, _, metadata = F.verify_certificate(cert_raw, run=run)
        require(request == S.FAA_SUBMIT.validate(dict(metadata, v=1))
            and all(admission[k] == request[k] for k in ('name', 'seq', 'base_version', 'round', 'packet_cid',
                'packet_digest', 'actual_tokens', 'grant_context', 'rng_context', 'work_cid', 'work_digest'))
            and all(request[k] == parent[k] for k in ('name', 'term', 'version', 'round',
                'cohort_digest', 'proposal_cid', 'proposal_digest')), D.REFUSED_BINDING)
        q = T.q_key('faa-admit', name, pid, 1, 1)
        receipt = cut.record('services', 'op/'+q, S.OPERATION_RECEIPT).value
        require(S.binding_of(receipt) == S.binding_of(run) and receipt['q'] == q
            and receipt['payload_hash'] == T.payload_hash(request) and receipt['result'] == 'OK'
            and {akey, 'faa-pending/'+name} <= set(receipt['affected_keys'])
            and receipt['decision_digest'] == T.payload_hash({k:receipt[k] for k in
                ('q', 'payload_hash', 'result', 'affected_keys')}), D.REFUSED_RECEIPT)
        _faa_work_binding(admission, work, policy_cid=aggregate['policy_cid'], binding=S.binding_of(run))
        packet = checked.blob(admission['packet_cid'])
        require(ids.sha256(packet) == admission['packet_digest'], D.REFUSED_DIGEST)
        replayed = W.verify_signed(cert['work'], run=run, fetch=checked.blob, control_key=checked.control_pubkey,
            policy_raw=guards['policy'], now_ms=time.time_ns()//1_000_000)
        require(replayed.packet == packet, D.REFUSED_DIGEST)
        class Copies:
            def get(self, key):
                raw = checked.rows.get(('services', '0', key))
                return None if raw is None else SimpleNamespace(value=raw)
        receipt_raw = checked.row('services', '0', receipt_key(work), E.RECEIPT_SET)
        F.verify_receipts(Copies(), receipt_raw, cert['work'], cert['metadata'], binding=S.binding_of(run), fetch=checked.blob)
        # Recompute age from the exact retained parent. The current FAA1 row
        # describes the RESULT and cannot be the original admission's base.
        stale = sealed_staleness_weight(version_delta(admission['base_version'], parent['version']),
            admission['base_version'], parent['version'], async_policy(run))
        snapshot = screen_source._decision(rows, head, member, cut.policy().value, time.time_ns()//1_000_000)
        probation = Fraction(int(snapshot.admission.eligible(time.time_ns()//1_000_000, run_object=run)), 1)
        reputation = _reputation_factor(run['weight_mode'], None, None) if run['weight_mode'] != 'reputation' else Fraction(0, 1)
        if run['weight_mode'] == 'reputation' and snapshot.reputation is not None:
            rep = REPUTATION_RECORD.decode(snapshot.reputation)
            require(rep['policy_cid'] == ids.cid(cbor.encode(load_aggregation_policy(run))), D.REFUSED_POLICY)
            reputation = _reputation_factor('reputation', rep['score_num'], rep['score_den'])
        if snapshot.ejected: reputation = Fraction(0, 1)
        weight = terminal_merge_weight(admission['actual_tokens'], stale, probation, reputation)
        entries.append(dict(participant_id=pid, incarnation=1, sequence=1, packet_digest=ids.sha256(packet),
            admission_digest=ids.sha256(admission_raw), actual_tokens=admission['actual_tokens'], weight=weight,
            staleness=[stale.numerator, stale.denominator], probation=[probation.numerator, probation.denominator],
            reputation=[reputation.numerator, reputation.denominator]))
        views.append(ContributionView(pid, 1, 1, vector(name, packet, hidden=S.cpu_model_width(run['model']['shape_cid'])), cbor.from_f64be(work['norm']), packet))
        admissions.append(admission_raw); payloads.append(packet); weights.append(weight)
    require(aggregate['entries'] == entries and any(weights), D.REFUSED_DIGEST)
    rounds = RoundScreen()
    kept, refused = rounds.screen(views, views[0].vector, load_aggregation_policy(run),
        zero_weight=frozenset((v.participant_id, ids.sha256(v.payload)) for v, w in zip(views, weights) if w == 0))
    require(not refused and len(kept) == len(subjects), D.REFUSED_RECEIPT)
    decisions = [ScreenDecision(ids.sha256(a), v.participant_id, 1, D.OK, w)
        for a, v, w in zip(admissions, views, weights, strict=True)]
    decisions.sort(key=lambda d: (d.participant_id, d.incarnation, d.packet_digest, d.status.value, d.weight))
    encoded_decisions = cbor.encode([dict(packet_digest=d.packet_digest, participant_id=d.participant_id,
        incarnation=d.incarnation, status=d.status.value, weight=d.weight) for d in decisions])
    accepted = cbor.encode([dict(participant_id=v.participant_id, incarnation=1, seq=1,
        packet_digest=ids.sha256(v.payload)) for v in views])
    filtered = cbor.encode(sorted({ids.cid(raw) for raw in payloads}))
    require(cbor.encode(aggregate['decisions']) == encoded_decisions
        and checked.blob(aggregate['replay_history_cid']) == cbor.encode([[pid, digest] for pid, digest in sorted(rounds.seen)])
        and checked.blob(aggregate['accepted_set_cid']) == filtered
        and ids.sha256(filtered) == aggregate['accepted_set_digest']
        and checked.blob(record['accepted_set_cid']) == accepted
        and ids.sha256(accepted) == record['accepted_set_digest'] and record['accepted_count'] == len(subjects),
        D.REFUSED_RECEIPT)
    # This is an arithmetic buffer, never an async admission/provenance stamp
    # or a candidate submitted to N. No historical CAS objects are invented.
    canonical = CanonicalAsyncSet(tuple(admissions), tuple(payloads), tuple(k.clipped for k in kept),
        accepted, tuple(weights), encoded_decisions, ())
    recomputed = apply(name, base, canonical, run=run, round_id='cpu-faa-1')
    require(checked.blob(record['state_cid']) == recomputed and ids.sha256(recomputed) == record['state_digest'],
        D.REFUSED_DIGEST, 'canonical FAA1 differs from original G/T2/T5/kernel replay')
    _live_cut(cut)
    require(time.monotonic() < deadline, D.REFUSED_DEADLINE)
    return dict(name=name, state=recomputed, weights=tuple(weights), parent_cid=ids.cid(parent_raw))
