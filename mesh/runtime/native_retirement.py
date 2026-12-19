"""Original members retirement effects for the signed native departure policy.

The original T03/T06 must already have committed before proof publication.
T58 terminal copies grant no retirement, capacity release or clean reap.
"""
import time

from mesh.control import controls, members as M, schema as S, txn as T
from mesh.control.native_departure_policy import validate
from mesh.runtime import native_departure as P
from mesh.runtime.committed_reads import CommittedReads, ReadBudget
from mesh.runtime.join_control_pack import require
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


def relay_cut(r, pid, inc, deadline):
    from mesh.runtime.backbone.dyn_relay.composition import RelayReadKeeper
    from mesh.runtime.cpu_trunk_seed import same_cluster
    validate(r.ro)
    same_cluster(r)
    return CommittedReads(RelayReadKeeper(r), fetch=r.sink.required_get)._cut(
        binding=r.binding, participant_id=pid, incarnation=inc, deadline=deadline)


def _helpers():
    # These are the original host's CAS/source/lease checks, without its CPU
    # ownership, lifecycle, bootstrap or numerical authority.
    from mesh.runtime import cpu_departure
    return cpu_departure


def pin_handoff(cut, runtime, tx, keys, *, block, attempt):
    """Close the native manifest, READY and both original replica proofs at the effect."""
    from mesh.control.native_departure_policy import BOUNDED_POLICY
    from mesh.control.native_source_clock import conjoin
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    home = cut._home(block)
    ownership = ('ownership', home)
    handoff_rows = {S.rest('own', block), S.rest('xfer', block), S.rest('ready', block, attempt)}
    replica_rows = set()
    for kind in ('manifest', 'ready'):
        suffix = S.rest('receipt', kind, block, attempt)
        receipt = cut.record('ownership', suffix, RECEIPT_SET, partition=home).value
        require(receipt.get('attempt_id') == attempt and receipt['count'] == 2 and not receipt['single_copy']
                and len(set(receipt['replica_ids'])) == len(set(receipt['failure_domains'])) == 2,
                D.REFUSED_RECEIPT)
        handoff_rows.add(suffix)
        replica_rows.update(S.rest('relay-copy', peer) for peer in receipt['replica_ids'])
    require(all(isinstance(cut._rows.get((*ownership, key)), bytes)
                for key in handoff_rows | replica_rows), D.REFUSED_RECEIPT)
    if validate(runtime.ro) == BOUNDED_POLICY:
        # The native clock already pins all own/xfer/ready/receipt rows.
        conjoin(tx, runtime, cut)
    else:
        replica_rows.update(handoff_rows)
    keys = dict.fromkeys([*keys, *((*ownership, key) for key in sorted(replica_rows))])
    revisions = {(s['domain'], s['partition']): s['revision'] for s in cut._sources}
    paths = {key: S.Partition(runtime.ro['run_id'], *key[:2]).key(key[2]) for key in keys}
    pointer = runtime.services_partition.key('heads/current')
    actual, _ = runtime.store.get_many([*paths.values(), pointer])
    require(actual.keys() == {*paths.values(), pointer}, D.RETRY_UNAVAILABLE)
    for (domain, part, suffix), path in paths.items():
        row = actual[path]
        original = cut._rows.get((domain, part, suffix))
        require((row is None and original is None) or (row is not None and row.value == original
                and row.mod_revision <= revisions[domain, part]), D.HEAD_BELOW_FLOOR)
        compare = T.Txn(S.Partition(runtime.ro['run_id'], domain, part)).row(suffix, row)
        if suffix.startswith('auth/') and row is not None:
            require(row.lease > 0, D.REFUSED_AUTH)
            compare.lease(suffix, row.lease)
        tx.compares.extend(compare.compares)
    current = actual[pointer]
    require(current is not None and S.HEADS_CURRENT.decode(current.value)['body_cid'] ==
            ids.cid(S.CONTROL_HEAD.encode(cut._head)), D.HEAD_BELOW_FLOOR)
    tx.compares.extend(T.Txn(runtime.services_partition).row('heads/current', current).compares)
    tx.compares[:] = list(dict.fromkeys(tx.compares))
    cut._participant_fences()
    cut._check_current()


def _policy(r, cut, policy):
    validate(r.ro)
    require(policy == cut.policy().value and policy['run_status'] == 'TRAINING' and
        policy['run_object_cid'] == ids.cid(r.plan.run_object_env), D.REFUSED_POLICY)


class NativeCapacityReleaseGuard:
    def __init__(self, runtime, signed, *, deadline, cancel=None):
        from mesh.control.native_departure_policy import BOUNDED_POLICY
        require(validate(runtime.ro) == BOUNDED_POLICY, D.REFUSED_POLICY)
        self.r, self.signed = runtime, signed
        self.budget = ReadBudget(deadline, cancel)
        self.request = P.RETIRE.decode(envelope.open_envelope(signed)['body'])

    def keys(self):
        b = self.request
        return [*_helpers().member_keys(b['participant_id'], b['incarnation']),
            *_helpers().member_keys(b['observer_pid'], b['observer_inc'])]

    def conjoin(self, tx, reads, policy):
        r, b, H = self.r, self.request, _helpers()
        self.budget.check()
        require(r.clock() < b['original_deadline_unix_ms'], D.REFUSED_DEADLINE)
        with self.budget.locked(r._head_lock):
            cut = relay_cut(r, b['participant_id'], b['incarnation'], self.budget.deadline)
            _policy(r, cut, policy)
            require(P.verify_request(self.signed, cut) == b, D.PAYLOAD_FORK)
            _, x = P.completion(cut, b['order'])
            require((x['block'], x['attempt_id'], x['state_digest'], x['to_pid'], x['to_inc']) ==
                (b['block'], b['attempt_id'], b['state_digest'], b['observer_pid'], b['observer_inc']), D.PAYLOAD_FORK)
            P.settled(cut, b['participant_id'], b['incarnation'])
            H.current_order(r, tx, b['order'])
            for pid, inc in ((b['participant_id'], b['incarnation']), (b['observer_pid'], b['observer_inc'])):
                H.live_member(tx, reads, pid, inc, now=r.clock())
            # All mutable source rows were checked above. Live authorizations
            # can additionally disappear through lease expiry without a write.
            pin_handoff(cut, r, tx, [(s['domain'], s['partition'], S.rest('auth', pid, inc))
                for s in cut._sources if s['domain'] in ('ownership', 'grants', 'services')
                for pid, inc in ((b['participant_id'], b['incarnation']), (b['observer_pid'], b['observer_inc']))] +
                [('ownership', cut._home(b['block']), prefix+pid)
                    for prefix in ('src/member/', 'source/member/')
                    for pid in (b['participant_id'], b['observer_pid'])], block=b['block'], attempt=b['attempt_id'])
            self.budget.check()


class NativeRetirementGuard(NativeCapacityReleaseGuard):
    def keys(self):
        return [P.request_key(self.request), *super().keys()]

    def conjoin(self, tx, reads, policy):
        super().conjoin(tx, reads, policy)
        r, b = self.r, self.request
        for role, pid, inc in (('donor', b['participant_id'], b['incarnation']),
                ('target', b['observer_pid'], b['observer_inc'])):
            key = S.rest('capacity-reservation', pid, role+'-'+b['attempt_id'])
            row, _ = r.store.get(r.members_partition.key(key))
            require(row is not None, D.RETRY_UNAVAILABLE)
            value = M.CAPACITY_RESERVATION.decode(row.value)
            require((value['participant_id'], value['incarnation'], value['block'], value['workflow_id'], value['state']) ==
                (pid, inc, b['block'], b['attempt_id'], 'RELEASED'), D.RETRY_UNAVAILABLE,
                'original native global handoff reservation remains live')
            tx.compares.extend(T.Txn(r.members_partition).row(key, row).compares)
        key = P.request_key(b)
        require(reads.get(key) is None, D.PAYLOAD_FORK)
        tx.absent(key).put(key, self.signed)
        self.budget.check()


def release_capacity(guard):
    r, b = guard.r, guard.request
    with guard.budget.locked(r._head_lock):
        cut = relay_cut(r, b['participant_id'], b['incarnation'], guard.budget.deadline)
        P.verify_request(guard.signed, cut)
        _, x = P.completion(cut, b['order'])
        for role, pid, inc in (('donor', x['from_pid'], x['from_inc']), ('target', x['to_pid'], x['to_inc'])):
            rid = role+'-'+x['attempt_id']
            original = cut.record('ownership', 'terminal-slot/'+rid, M.TERMINAL_SLOT).raw
            imported, _ = r.store.get(r.members_partition.key('terminal-slot/'+rid))
            require(imported is not None and imported.value == original, D.RETRY_UNAVAILABLE,
                'original native terminal-slot T58 import not yet committed')
            row, _ = r.store.get(r.members_partition.key(S.rest('capacity-reservation', pid, rid)))
            require(row is not None, D.REFUSED_CAPACITY)
            value = M.CAPACITY_RESERVATION.decode(row.value)
            require((value['participant_id'], value['incarnation'], value['workflow_id'], value['block']) ==
                (pid, inc, x['attempt_id'], x['block']), D.REFUSED_RECEIPT)
            terminal = M.TERMINAL_SLOT.decode(original)
            if value['state'] == 'RELEASED':
                require(value['terminal_ack_digest'] == terminal['decision_digest'], D.REFUSED_RECEIPT)
                continue
            value = dict(value, state='RELEASED', term=value['term']+1,
                terminal_ack_digest=terminal['decision_digest'])
            out = r.members_service.members.capacity(value, release=True,
                verify=lambda v,p:v == value and p['native_departure'] == r.ro['native_departure'], native_guard=guard)
            if not out.ok:
                return out
    return T.Outcome(D.OK)


def retire_ingress(ctx, request):
    require(type(request) is dict and set(request) == {'v', 'kind', 'request'} and
        type(request['v']) is int and request['v'] == 2 and request['kind'] == 'native-drain-retire', D.REFUSED_BINDING)
    r = getattr(ctx.context, 'relay_runtime', None)
    require(r is not None and r.members_service is not None, D.RETRY_NOT_LEADER)
    signed = request['request']
    b = P.RETIRE.decode(envelope.verify(P.REQUEST, signed, ctx.signer_key).body_bytes)
    require(S.binding_of(b) == S.binding_of(r.binding) and (ctx.participant_id, ctx.incarnation) ==
        (b['participant_id'], b['incarnation']) and ids.participant_id(ctx.signer_key) == ctx.participant_id, D.REFUSED_AUTH)
    guard = NativeCapacityReleaseGuard(r, signed, deadline=ctx.deadline, cancel=getattr(ctx, 'cancel', None))
    guard.budget.check()
    order = controls.ORDER.decode(b['order'])
    payload = dict(participant_id=b['participant_id'], incarnation=b['incarnation'], signed_request=signed)
    rid = M.digest(dict(pid=b['participant_id'], reason='retire', seq=order['order_seq'], incarnation=b['incarnation']))[:16].hex()
    with r.store.request_deadline(ctx.deadline), r.store.request_cancellation(guard.budget.cancel):
        # Original receipt resolution precedes ALL live-source/lease checks and
        # prior side effects, including after the donor session has disappeared.
        row, revision = T.get_receipt(r.store, r.members_partition, T.q_key('fence', rid))
        if row is not None:
            return T._receipt_outcome(row, T.payload_hash(payload), revision)
        out = release_capacity(guard)
        if not out.ok:
            return out
        final = NativeRetirementGuard(r, signed, deadline=ctx.deadline, cancel=getattr(ctx, 'cancel', None))
        return r.members_service.members.retire(b['participant_id'], b['incarnation'], order['order_seq'],
            self_request=payload, native_guard=final)


def proof_ingress(ctx, request):
    require(type(request) is dict and set(request) == {'v', 'kind', 'proof'} and
        type(request['v']) is int and request['v'] == 1 and request['kind'] == 'native-drain-proof',
        D.REFUSED_BINDING)
    r = getattr(ctx.context, 'relay_runtime', None)
    require(r is not None and r.members_service is not None, D.RETRY_NOT_LEADER)
    validate(r.ro)
    ReadBudget(ctx.deadline, getattr(ctx, 'cancel', None)).check()
    signed = request['proof']
    body = P.PROOF.decode(envelope.open_envelope(signed)['body'])
    original = P.RETIRE.decode(envelope.open_envelope(body['request'])['body'])
    require((body['observer_pid'], body['observer_inc']) == (ctx.participant_id, ctx.incarnation) and
        ids.participant_id(ctx.signer_key) == ctx.participant_id, D.REFUSED_AUTH)
    key = P.proof_key(original)
    def build(tx, reads, policy):
        budget = ReadBudget(ctx.deadline, getattr(ctx, 'cancel', None))
        with budget.locked(r._head_lock):
            cut = relay_cut(r, ctx.participant_id, ctx.incarnation, ctx.deadline)
            _policy(r, cut, policy)
            P.verify_proof(signed, cut)
            H = _helpers()
            H.current_order(r, tx, original['order'])
            H.live_member(tx, reads, ctx.participant_id, ctx.incarnation, now=r.clock())
            pin_handoff(cut, r, tx, [('members', '0', P.request_key(original)),
                ('members', '0', 'revoke/' + body['revoke_id']),
                *[(s['domain'], s['partition'], S.rest('fence', body['participant_id'], body['incarnation']))
                    for s in cut._sources if s['domain'] != 'relays']], block=original['block'], attempt=original['attempt_id'])
            tx.absent(key).put(key, signed)
            budget.check()
    with r.store.request_deadline(ctx.deadline):
        return r.members_service.members.effect(T.q_key('native-departure-proof', original['participant_id'],
            original['incarnation'], controls.ORDER.decode(original['order'])['order_id']), dict(signed=signed),
            [key, *_helpers().member_keys(ctx.participant_id, ctx.incarnation)], build, pid=ctx.participant_id)


def project_terminals(r, leader):
    """Import exact original I terminal rows through T58 before releasing slots."""
    from mesh.control.heads import CommittedCopies
    validate(r.ro)
    deadline = time.monotonic() + r.ro['limits']['rpc_query_deadline_ms'] / 1000
    with ReadBudget(deadline).locked(r._head_lock):
        # The accepted original policy supplies the donor, never a fabricated
        # roster or a CPU bootstrap authorization.
        accepted = r.current_head()
        require(accepted is not None, D.HEAD_STALE)
        from mesh.runtime.fleet_native_objects import checked
        bundle = S.HEAD_BUNDLE.decode(checked(r.sink.required_get, accepted.head['head_bundle_cid']))
        rows = cbor.decode(checked(r.sink.required_get, bundle['snapshot_cid']))
        orders = cbor.decode(checked(r.sink.required_get, accepted.policy['orders_cid']))
        for order in orders:
            if order['action'] != 'drain':
                continue
            # Discovery only. A retired donor cannot acquire an own cut. The
            # live target must repeat the full original proof below, including
            # after a completed terminal import is revisited by the scheduler.
            matches = [S.ownership_schema('xfer', r.ro).decode(e['row']) for e in rows
                if e['domain'] == 'ownership' and e['k'].startswith('xfer/')]
            exact = [x for x in matches if (x['from_pid'], x['from_inc'], x['source_term']) ==
                (order['participant_id'], order['incarnation'], order['participant_term']) and
                x['status'] == 'DONE' and not x['attempt_active']]
            if not exact:
                continue
            require(len(exact) == 1, D.REFUSED_BINDING)
            x, = exact
            cut = relay_cut(r, x['to_pid'], x['to_inc'], deadline)
            _, x = P.completion(cut, controls.ORDER.encode(order))
            home = cut._home(x['block'])
            src = cut._source('ownership', home)
            origin = dict(domain='ownership', partition=home, lineage_id=r.ro['lineage_id'], generation=1,
                revision=src['revision'], decision_digest=src['digest'],
                dependencies=cut._bundle['dependency_vector_cid'])
            for role, pid, inc in (('donor', x['from_pid'], x['from_inc']), ('target', x['to_pid'], x['to_inc'])):
                key = 'terminal-slot/' + role + '-' + x['attempt_id']
                raw = cut.record('ownership', key, M.TERMINAL_SLOT, partition=home).raw
                terminal = M.TERMINAL_SLOT.decode(raw)
                require((terminal['participant_id'], terminal['incarnation'], terminal['workflow_id'],
                    terminal['attempt_id'], terminal['state']) == (pid, inc, x['attempt_id'], x['attempt_id'], 'RELEASED') and
                    terminal['decision_digest'] == M.digest({k: v for k, v in terminal.items()
                        if k != 'decision_digest'}), D.REFUSED_RECEIPT)
                current, _ = r.store.get(r.members_partition.key(key))
                if current is not None:
                    require(current.value == raw, D.PAYLOAD_FORK)
                    continue
                def verify(payload):
                    cut._check_current()
                    return payload['key'] == key and payload['value'] == raw and payload['source'] == origin
                copies = CommittedCopies(r.store, r.members_partition, r.binding, r.ro, leader=leader,
                    verify_source=verify, read_blob=cut.blob, supported_run_versions=(2,))
                def conjoin(reads, tx, value, source):
                    require(value == raw and source == origin, D.REFUSED_BINDING)
                    _helpers().current_order(r, tx, controls.ORDER.encode(order))
                    pin_handoff(cut, r, tx, [('ownership', home, key),
                        ('ownership', home, S.rest('xfer', x['block'])), ('ownership', home, S.rest('own', x['block']))],
                        block=x['block'], attempt=x['attempt_id'])
                result = copies._import(key, raw, origin, [], conjoin, immutable=True)
                require(result.ok, result.status, result.detail)
