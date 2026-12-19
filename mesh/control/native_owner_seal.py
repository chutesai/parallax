"""The members leader's original T-06.E transition under signed native history."""
import time

from mesh.control import members as M, native_training_source as N, schema as S, txn as T
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def receipt_key(run, pid, inc):
    return 'op/'+T.q_key('owner', pid, inc, run['capability_limits'][len(ids.CID_PREFIX):].hex())


SEAL = S.Schema('native-member-seal', (S.F('v', S.UINT), *S.context_fields(), S.F('participant_id', S.HEX64),
    S.POS_UINT('incarnation'), S.POS_UINT('participant_term'), S.F('before_digest', S.DIGEST),
    S.F('after_digest', S.DIGEST), S.F('dependencies', S.CID)), version=1)


def marker_key(pid, inc):
    return S.rest('native-member-seal', pid, inc)


def exports(run, domain, key):
    return N.destination(run, 'members') and domain == 'members' and key.startswith(('op/owner.', 'native-member-seal/'))


def predecessor(run, member, rows):
    """Recover exactly the membership term sealed in the original T-06.E."""
    pid, inc = member['participant_id'], member['incarnation']
    key, marker = receipt_key(run, pid, inc), marker_key(pid, inc)
    raw, effect = (rows.get(('members','0',k)) for k in (marker,key))
    require(member['owner_eligibility'] and raw is not None and effect is not None, D.REFUSED_RECEIPT)
    record = SEAL.decode(raw)
    old = dict(member, owner_eligibility=False, term=record['participant_term'])
    require(member['term'] == M.successor(old['term']) and record == dict(v=1, **S.binding_of(run),
        participant_id=pid, incarnation=inc, participant_term=old['term'],
        before_digest=ids.sha256(M.PARTICIPANT_RECORD.encode(old)),
        after_digest=ids.sha256(M.PARTICIPANT_RECORD.encode(member)), dependencies=record['dependencies']), D.REFUSED_PREDECESSOR)
    value = S.OPERATION_RECEIPT.decode(effect)
    digest = run['capability_limits'][len(ids.CID_PREFIX):]
    require(value['q'] == key[3:] and value['result'] == 'OK' and S.binding_of(value) == S.binding_of(run) and
        value['payload_hash'] == T.payload_hash(dict(pid=pid, inc=inc, capability_policy_digest=digest)) and
        value['decision_digest'] == T.payload_hash({k:value[k] for k in ('q','payload_hash','result','affected_keys')}) and
        {'part/'+pid, 'pterm/'+pid, 'owner-evidence/'+pid, marker} <= set(value['affected_keys']), D.REFUSED_RECEIPT)
    return old


def prior_training_term(cut, member, snapshot):
    old = predecessor(cut._run, member, cut._rows)
    prior = [e['row'] for e in snapshot if (e['domain'], e['partition'], e['k']) ==
        ('members', '0', 'part/'+member['participant_id'])]
    require(len(prior) == 1 and prior[0] in (M.PARTICIPANT_RECORD.encode(old), M.PARTICIPANT_RECORD.encode(member)),
            D.REFUSED_PREDECESSOR)
    return old['term']


def conjoin(history, tx, reads, member, following, next_term, digest):
    from mesh.control.services.native_execution import for_runtime
    from mesh.runtime.native_replay_jobs import _qualify, _pin
    from mesh.runtime.fleet_native_registry import inventory
    from mesh.control.native_departure_policy import new_work
    runtime, pid, inc = history.runtime, member['participant_id'], member['incarnation']
    run = runtime.ro
    require(ids.CID_PREFIX+digest == run['capability_limits'], D.REFUSED_POLICY)
    execution = for_runtime(runtime, runtime.composition.owner_policy)
    end = time.monotonic()+run['limits']['rpc_query_deadline_ms']/1000
    with runtime.store.request_deadline(end):
        cut = execution.reads._cut(binding=runtime.binding, participant_id=pid, incarnation=inc,
            deadline=end, cancel=getattr(runtime, '_stop', None))
        with cut.budget.locked(cut._lock):
            policy = execution.owner_policy.check(run, reads.get('policy'), cut.blob)
            require(policy['run_status'] == 'TRAINING' and reads.get('policy').value == cut.policy().raw and
                cut.current_participant(pid).value == member, D.REFUSED_PREDECESSOR)
            new_work(run, policy, cut.blob, ((pid,inc),))
            exports = inventory(cut.blob(run['native_exports_cid']), run)['exports']
            require(any((entry['participant_id'],entry['incarnation'],entry['capacity_class']) ==
                (pid,inc,member['capacity_class']) for entry in exports), D.REFUSED_ROLE)
            if 'native_initialization' in run:
                require(any((entry['participant_id'],entry['incarnation']) == (pid,inc)
                    for entry in run['native_initialization']['owners']), D.REFUSED_ROLE)
            execution._head(tx, cut, reads.revision)
            join, home, joins = execution._join(cut, reads.revision)
            execution._pin(tx, joins, home)
            _, row, assessment = _qualify(cut, join)
            require(assessment.owner_eligible is True, D.REFUSED_CAPACITY)
            _pin(runtime.store, tx, reads.revision, (cut,), ((row, assessment),))
            name = S.rest('owner-evidence', pid)
            evidence = cut.owner_evidence(pid, inc)
            prior = reads.get(name)
            require(prior is not None and prior.lease == 0 and prior.value == evidence.raw and
                prior.mod_revision <= evidence.proof.revision, D.REFUSED_PREDECESSOR)
            require(str(reads.get('sess/'+pid).lease) == cut.session(pid, inc).value['lease_id'], D.REFUSED_AUTH)
            # Only the member and its term advance. The independently signed
            # hardware, benchmark, issuer, CRL references and expiry stay pinned.
            updated = dict(evidence.value, participant_term=following['term'],
                member_digest=next_term['source_digest'], source_generation=next_term['source_generation'],
                source_revision=reads.revision)
            marker = marker_key(pid, inc)
            tx.absent(marker).put(marker, SEAL.encode(dict(v=1, **S.binding_of(run), participant_id=pid,
                incarnation=inc, participant_term=member['term'], before_digest=ids.sha256(M.PARTICIPANT_RECORD.encode(member)),
                after_digest=next_term['source_digest'], dependencies=evidence.value['dependencies'])))
            tx.row(name, prior).put(name, S.OWNER_CAPABILITY_SOURCE.encode(updated))
            cut._participant_fences()
            cut._check_current()


def poll(runtime, members):
    """One scheduled member per leader turn. The actual effect rechecks every input."""
    from mesh.control.native_member_history import NativeMemberHistory
    reader = getattr(members.admission_reader, 'proven_source', None)
    if type(reader) is not NativeMemberHistory:
        return
    end = time.monotonic()+runtime.ro['limits']['rpc_query_deadline_ms']/1000
    with runtime.store.request_deadline(end):
        head = runtime.current_head()
        if head is None:
            return
        token = ids.cid(head.head_env)
        if getattr(members, '_native_seal_head', None) != token:
            bundle_raw = runtime.sink.required_get(head.head['head_bundle_cid'])
            require(isinstance(bundle_raw, bytes) and ids.cid(bundle_raw) == head.head['head_bundle_cid'], D.REFUSED_DIGEST)
            bundle = S.HEAD_BUNDLE.decode(bundle_raw)
            raw = runtime.sink.required_get(bundle['snapshot_cid'])
            require(isinstance(raw, bytes) and ids.cid(raw) == bundle['snapshot_cid'], D.REFUSED_DIGEST)
            snapshot = cbor.decode(raw)
            require(S.snapshot_bytes(snapshot) == raw, D.REFUSED_DIGEST)
            settings = members.admission_settings
            age = settings.probation_ms+settings.proven_windows*settings.probation_window_s*1000
            proven = set()
            candidates = set()
            for row in snapshot:
                if (row['domain'],row['partition']) != ('members','0'):continue
                if row['k'].startswith(N.PREFIX):
                    source = N.SOURCE.decode(row['row'])
                    proven.add((source['participant_id'], source['incarnation']))
                elif row['k'].startswith('part/'):
                    member = M.PARTICIPANT_RECORD.decode(row['row'])
                    if (member['status'] == 'live' and not member['owner_eligibility'] and
                            member['admitted_unix_ms']+age <= head.head['time_unix_ms']):
                        candidates.add((member['participant_id'], member['incarnation']))
            available = sorted(proven & candidates)
            # Cycle across subjects even when a new head arrives on every tick.
            previous = getattr(members, '_native_seal_last', None)
            if previous is not None:
                available = [p for p in available if p > previous] + [p for p in available if p <= previous]
            members._native_seal_candidates = list(reversed(available))
            members._native_seal_head = token
        if members._native_seal_candidates:
            pid, inc = members._native_seal_last = members._native_seal_candidates.pop()
            out = members.seal_owner(pid, inc, capability_policy_digest=runtime.ro['capability_limits'][len(ids.CID_PREFIX):])
            if not out.ok:
                runtime.composition.projection_refusals['members/0', 'owner/'+pid] = (out.status.name, out.detail)
