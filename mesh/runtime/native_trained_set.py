"""Native block inputs through E's original whole-set T2/T5 consumer.

This is the input half of a canonical native fold. It neither computes an
output from G's checkpoint nor promotes that checkpoint to an E head. The
numerical publisher still needs its independent W6 execution, both bridge
observations, original durability and the ordinary publication CAS.
"""
from dataclasses import dataclass
from fractions import Fraction
import math
import time

from mesh.control import schema as S, txn as T
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.fleet_native_block_contribution import certified, manifest
from mesh.runtime.fleet_native_verified_base import read as read_base
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_trained_async import NativeTrainedAsyncSource
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


@dataclass(frozen=True)
class NativeAcceptedBlock:
    """Original numerical operands, never a candidate or install capability."""
    base: object
    trained: object
    assignment: object
    evidence: dict
    source_step: int
    actual_tokens: int
    original_expiry_unix_ms: int
    set_identity: bytes


class NativeTrainedSet:
    """One original relay read/effect allocation; no cross-request decisions.

    The first native T5 source supports the actual first owner input only.
    Positive scalar weighting cancels for that single contributor. Clipping,
    zero terminal weight and other cohorts refuse before native staging;
    their signed FHE must never be silently replaced with different factors.
    """
    def __init__(self, runtime, publication, cut, *, block):
        self.source = NativeTrainedAsyncSource(runtime, publication, cut, block=block, input_blob=self.blob)
        self.service, self.cut, self.run, self.block = publication, cut, cut._run, block
        self._objects = {}
        from mesh.runtime.fleet_async import FleetAsync
        from mesh.runtime.fleet_owner import OwnerSetConsumer
        from mesh.runtime.native_aggregation_blobs import NativeAggregationBlobs
        from mesh.runtime.fleet_screen import FleetScreen
        screen = FleetScreen(self.run, owner_policy=publication.owner_policy,
            fetch_blob=self.blob, authenticate=self.authenticate, decode=self.decode,
            payload_norm=self.norm, reference=self.reference, source=self.source.screen)
        asynchronous = FleetAsync(self.run, owner_policy=publication.owner_policy,
            fetch_blob=self.blob, source=self.source)
        self.consumer = OwnerSetConsumer(screen,
            blobs=NativeAggregationBlobs(publication, cut, block), asynchronous=asynchronous)
        self._plan = self._identity = None
        self._tx = self._reads = None
        self._planned_tx = self._planned_reads = None
        self._compares = ()

    def check(self):
        self.cut.budget.check()
        self.cut._participant_fences()
        self.cut._check_current()

    def blob(self, cid):
        self.check()
        raw = self._objects.get(cid)
        # Canonical FHE is generated locally, under its existing 2 MiB row
        # cap. It is never sent through an oversized bulk response here.
        from mesh.runtime.fleet_native_contribution import MAX_PAYLOAD
        limit = MAX_PAYLOAD if raw is not None else S.BULK_BYTES
        if raw is None:
            raw = self.service._cpu_source_blob(cid, budget=self.cut.budget)
        require(type(raw) is bytes and ids.cid(raw) == cid and len(raw) <= limit,
            D.REFUSED_DIGEST)
        self.check()
        return raw

    def _rows(self, raw):
        from mesh.runtime.federated_relora_evidence import FederatedHeadEvidence
        value = manifest(raw, self.run)
        require(value['block'] == self.block, D.REFUSED_BINDING)
        result = []
        for row in value['rows']:
            payload = self.blob(row['cid'])
            require(len(payload) == row['size'], D.REFUSED_DIGEST)
            artifact = FederatedHeadEvidence.from_bytes(payload)
            require((artifact.manifest.key.layer_index, artifact.manifest.key.expert_id) ==
                (row['layer'], row['expert']), D.REFUSED_BINDING)
            result.append((row, payload, artifact))
        self.check()
        return value, tuple(result)

    def decode(self, raw):
        from mesh.runtime.fleet_owner import factor_values
        _, rows = self._rows(raw)
        return tuple(x for _, _, artifact in rows for x in factor_values(artifact))

    def norm(self, raw):
        from mesh.runtime.fleet_owner import factor_norm, factor_values
        _, rows = self._rows(raw)
        value = math.sqrt(math.fsum(factor_norm(factor_values(artifact))**2 for _, _, artifact in rows))
        require(math.isfinite(value), D.REFUSED_DIGEST)
        return value

    def authenticate(self, raw, reads):
        from mesh.runtime.fleet_screen import AuthenticatedContribution
        body = self.source._body(raw)
        sender = self.source.screen._cut(body['participant_id'], body['incarnation'])
        # G's independently certified full checkpoint already supplies every
        # canonical operand. Reconstruct the ORIGINAL sent input bytes rather
        # than require an unmounted claimant blob upload. Only immutable bytes
        # live in this request-local table; T5 rechecks their original G/T58
        # authority and complete byte equality again below.
        generated = certified(sender, block=self.block, sequence=body['sequence'])
        member = sender.current_participant(body['participant_id']).value
        require(CONTRIBUTION.decode(envelope.verify('trunk-contribution', raw,
            member['node_pubkey']).body_bytes) == body == generated['metadata'], D.REFUSED_DIGEST)
        root = generated['payload']
        objects = dict(generated['objects'])
        objects[ids.cid(root)] = root
        require(not self._objects or self._objects == objects, D.PAYLOAD_FORK)
        self._objects = objects
        root = self.blob(body['payload_cid'])
        self.check()
        return AuthenticatedContribution(body['participant_id'], body['incarnation'],
            body['sequence'], root, cbor.from_f64be(body['norm']), body['actual_tokens'], Fraction(1, 1))

    def _base(self, tx, reads):
        own = self.cut.ownership(self.block).value
        member = self.source.screen._cut(own['holder_pid'], own['holder_inc']).current_participant(
            own['holder_pid']).value
        return read_base(self.service, tx, reads, self.source._head().raw,
            publisher_pubkey=member['node_pubkey'])

    def reference(self, reads):
        from mesh.runtime.fleet_formats import adapters as A
        from mesh.runtime.fleet_native_contribution import _tensor
        require(self._tx is not None and reads is self._reads, D.REFUSED_STATE)
        base = self._base(self._tx, reads).state
        # Original accepted full E bytes choose this direction. A received
        # packet, G output or claimant norm cannot choose its own reference.
        values = []
        read_slot = A.block_slot_reader(base)
        for b, layer, expert in base.geometry.slots:
            if b != self.block:continue
            row = read_slot(layer, expert)
            for name in ('a_up', 'b_up', 'a_dn', 'b_dn'):
                self.check()
                values.extend(_tensor(row['adapter_weights'][name]).float().reshape(-1).tolist())
        self.check()
        return tuple(values)

    def read_keys(self, packets):
        return self.consumer.read_keys(packets, str(self.block))

    def plan(self, packets, *, tx, reads, now_ms):
        require(self._plan is None and self._tx is None and type(tx) is T.Txn and
            type(reads) is T.Reads and tx.p == reads.partition == self.service.p,
            D.REFUSED_STATE)
        require(type(packets) in (tuple, list) and packets, D.REFUSED_STATE)
        self.check()
        self._tx, self._reads = tx, reads
        try:
            from mesh.runtime.fleet_formats import tensors as V
            # Share detached immutable parsing within this ONE original
            # effect. Every source/proof/qualification/lease check still runs.
            with V.unpacking_scope(), cbor.decoding_scope():
                result = self.consumer.plan(packets, tx=tx, reads=reads, object_id=str(self.block),
                    round_id=2, now_ms=now_ms)
            self.check()
            self._plan, self._identity = result, result.identity
            self._planned_tx, self._planned_reads = tx, reads
            self._compares = tuple(tx.compares)
            return result
        finally:
            self._tx = self._reads = None

    def numerical_inputs(self, plan, *, tx, reads):
        """Join positive original screening to complete native fold operands.

        The caller keeps this transaction's original compare set for E. No
        new deadline, admission decision, packet signature or intake is issued.
        """
        require(plan is self._plan and plan is not None and plan.identity == self._identity and
            tx is self._planned_tx and reads is self._planned_reads and
            all(c in tx.compares for c in self._compares), D.REFUSED_BINDING)
        self.check()
        require(len(plan.result.accepted) == 1 and plan.result.quorum_weight > 0,
            D.REFUSED_CAPACITY, 'native first fold requires one positively admitted owner input')
        item, = plan.result.accepted
        require(type(item.weight) is int and item.weight > 0, D.REFUSED_CAPACITY,
            'equal-node quorum does not supply positive native admission weight')
        require(item.clipped == self.decode(item.contribution.payload), D.REFUSED_POLICY,
            'native absolute FHE cannot replace a screened clipped vector')
        body = self.source._body(item.raw)
        own = self.cut.ownership(self.block).value
        require((body['participant_id'], body['incarnation']) ==
            (own['holder_pid'], own['holder_inc']), D.REFUSED_TERM)
        # Recheck original T5, current admission, qualification, FIFO, source,
        # leases and fences at the numerical boundary. They may only compare.
        before = tuple(tx.success)
        now = time.time_ns()//1_000_000
        require(self.consumer.screen._weight(item.contribution, reads, tx, now) == item.weight,
            D.REFUSED_CAPACITY, 'original native terminal weight changed before numerical staging')
        # The closing T5 authentication reads and compares the full W6 parent,
        # original G packet, owner checkpoint and every FHE row at this cut.
        # Consume those exact operands after its guards join THIS transaction.
        acceptance, sender, base, original = self.source.authenticate_inputs(
            self.consumer.asynchronous, item.raw, tx=tx, reads=reads, now_ms=now)
        snapshot = acceptance.stamp.snapshot
        require(acceptance.staleness == item.contribution.staleness and
                original['payload'] == item.contribution.payload, D.REFUSED_PREDECESSOR)
        from mesh.runtime.fleet_native_recompute_source import assignment_for
        assignment = assignment_for(sender)
        composer, = assignment.composer_map[body['participant_id'], body['incarnation']]
        value, rows = self._rows(item.contribution.payload)
        evidence = {}
        steps = set()
        for row, _, artifact in rows:
            m = artifact.manifest
            require(m.composer_id == composer and m.snapshot_sequence == body['sequence'],
                D.REFUSED_BINDING)
            steps.add(m.source_step)
            evidence[row['layer'], row['expert']] = tuple(artifact if c == composer else None for c in range(128))
        require(len(steps) == 1 and snapshot.state_digest == original['owner_state'].state_digest and
            value['block'] == base.state.block == self.block and tuple(tx.success) == before,
            D.REFUSED_DIGEST)
        self.check()
        require(time.time_ns()//1_000_000 < original['original_expiry_unix_ms'], D.REFUSED_DEADLINE)
        return NativeAcceptedBlock(base, original['owner_state'], assignment, evidence,
            steps.pop(), body['actual_tokens'], original['original_expiry_unix_ms'], plan.identity)

    def captured_publication_state(self, plan, *, tx, reads, numerical):
        """Original screened input plus both actual native staging ledgers."""
        from mesh.runtime.native_fold_intake import block_vectors
        original = self.numerical_inputs(plan, tx=tx, reads=reads)
        item, = plan.result.accepted
        vectors = block_vectors(self.run, numerical=numerical, assignment=original.assignment,
            packet=item.raw, payload=item.contribution.payload, parent=original.base.head,
            boundary=self.cut.budget.check)
        return self.publication_state(plan, tx=tx, reads=reads, numerical=numerical, original_vectors=vectors)

    def fold_inputs(self, plan, original, *, activation_step=None, update_id=None):
        """Project the screened plan and numerical inputs from the same E cut."""
        from mesh.runtime.fleet_native_fold_recompute import NativeFoldInputs
        from mesh.runtime.fleet_native_state import pin
        item, = plan.result.accepted
        if 'native_fold_round' in self.run:
            from mesh.control.native_fold_round import coordinates
            require(activation_step is None and update_id is None, D.REFUSED_BINDING)
            activation_step, update_id = coordinates(self.run, parent=original.base.head,
                aggregation=plan.record, packet=item.raw, source_step=original.source_step)
        result = NativeFoldInputs(S.RUN_OBJECTS.encode(self.run), original.assignment.to_bytes(),
            original.base.head, pin(original.trained, self.run, original.base.head).to_bytes(),
            item.raw, item.contribution.payload, plan.record,
            tuple((key, next(a for a in cohort if a is not None).to_bytes())
                for key, cohort in sorted(original.evidence.items())),
            original.source_step, activation_step, update_id, original.original_expiry_unix_ms)
        result.operands(self.cut.budget.check)
        return result

    def canonical_inputs(self, plan, *, tx, reads, activation_step=None, update_id=None):
        """Repeat original T2/T5 reads around the independent recipient's operands."""
        original = self.numerical_inputs(plan, tx=tx, reads=reads)
        effects = tuple(tx.success)
        result = self.fold_inputs(plan, original, activation_step=activation_step, update_id=update_id)
        closing = self.numerical_inputs(plan, tx=tx, reads=reads)
        require(closing.base.head == original.base.head and
            closing.trained.to_bytes() == original.trained.to_bytes() and
            closing.assignment.to_bytes() == original.assignment.to_bytes() and
            closing.set_identity == original.set_identity and tuple(tx.success) == effects,
            D.REFUSED_PREDECESSOR)
        self.check()
        return result

    def canonical_source(self, plan, *, tx, reads, activation_step=None, update_id=None,
                         replay_manifest, replay_read):
        """Retain this original effect while streaming its immutable operands.

        The independently authenticated replay job remains input data here.
        This creates neither a worker assignment nor a fold certificate.
        """
        from mesh.runtime.fleet_native_fold_transport import NativeFoldInputSource
        inputs = self.canonical_inputs(plan, tx=tx, reads=reads,
            activation_step=activation_step, update_id=update_id)
        compares, effects = tuple(tx.compares), tuple(tx.success)
        def recheck():
            current = self.numerical_inputs(plan, tx=tx, reads=reads)
            from mesh.runtime.fleet_native_state import pin
            require(current.base.head == inputs.parent and
                current.assignment.to_bytes() == inputs.assignment and
                pin(current.trained, self.run, current.base.head).to_bytes() == inputs.trained and
                current.source_step == inputs.source_step and
                current.original_expiry_unix_ms == inputs.original_expiry_unix_ms and
                all(c in tx.compares for c in compares) and tuple(tx.success) == effects,
                D.REFUSED_PREDECESSOR)
        return NativeFoldInputSource(inputs, replay_manifest, read=replay_read, recheck=recheck,
            deadline=self.cut.budget.deadline, cancel=self.cut.budget.cancel)

    def publication_state(self, plan, *, tx, reads, numerical, original_vectors):
        """Check a whole-block candidate against the ORIGINAL T2/T5 effect.

        Numerical execution and W6 remain independent prerequisites. This
        bridge neither executes device math in the relay nor issues a proof.
        Every actual source/qualification/CAS predicate is repeated before
        and after the complete original stream/ledger comparison.
        """
        from mesh.runtime.fleet_native_block_fold import PreparedBlockFold
        from mesh.runtime.fleet_native_state import pin
        from mesh.runtime.native_trained_intake import publication_state
        require(type(numerical) is PreparedBlockFold, D.REFUSED_BINDING)
        original = self.numerical_inputs(plan, tx=tx, reads=reads)
        require(numerical.source.to_bytes() ==
            pin(original.trained, self.run, original.base.head).to_bytes(), D.REFUSED_DIGEST,
            'native fold source must equal every original G byte at its accepted E parent')
        item, = plan.result.accepted
        effects = tuple(tx.success)
        result = publication_state(self.run, numerical=numerical, assignment=original.assignment,
            packet=item.raw, payload=item.contribution.payload, evidence=original.evidence,
            aggregation=plan.record, parent=original.base.head, original_vectors=original_vectors,
            boundary=self.cut.budget.check)
        closing = self.numerical_inputs(plan, tx=tx, reads=reads)
        require(closing.base.head == original.base.head and
            closing.trained.to_bytes() == original.trained.to_bytes() and
            closing.assignment.to_bytes() == original.assignment.to_bytes() and
            closing.set_identity == original.set_identity and tuple(tx.success) == effects,
            D.REFUSED_PREDECESSOR)
        self.check()
        return result


def ingress(ctx, body):
    """Installed authenticated Ack query for the original native input plan.

    This preview commits nothing. E must repeat its entire read/compare chain
    when publishing; the response cannot authorize work, folding or install.
    """
    if type(body) is dict and body.get('kind') == 'native-trained-set' and 'v' in body:
        from mesh.runtime.native_fold_source import request
        return request(ctx, body)
    from mesh.runtime.backbone.dyn_handlers.publication import _service
    from mesh.control.services.native_execution import for_runtime
    from mesh.runtime.committed_reads import ReadBudget
    from mesh.runtime.native_fold_source import scope
    require(type(body) is dict and (set(body) == {'kind', 'block', 'packet'} or
        (set(body) == {'kind', 'block', 'packet', 'v'} and type(body['v']) is int and body['v'] == 2
         and body['kind'] == 'native-productive-observation')) and
        body['kind'] in ('native-trained-set', 'native-productive-observation') and type(body['block']) is int and
        0 <= body['block'] < 128 and type(body['packet']) is bytes and
        0 < len(body['packet']) <= S.CONTROL_BYTES, D.REFUSED_BINDING)
    packet = envelope.open_envelope(body['packet'])['_body']
    CONTRIBUTION.validate(packet)
    require(packet['frag'] == body['block'], D.REFUSED_BINDING)
    require(getattr(ctx, 'context', None) is not None, D.REFUSED_AUTH)
    service = _service(ctx)
    runtime = getattr(ctx.context, 'relay_runtime', None)
    require(runtime is not None and runtime.store is service.store and
        service.owner_policy is not None and service.owner_policy.raw == S.RUN_OBJECTS.encode(runtime.ro),
        D.RETRY_UNAVAILABLE)
    require(callable(getattr(service.clock, 'sample', None)), D.RETRY_UNAVAILABLE,
        'native set preview requires the original committed package clock')
    budget = ReadBudget(ctx.deadline, getattr(ctx, 'cancel', None))
    budget.check()
    with service.store.read_only_request(), scope(ctx, service):
        native_reads = for_runtime(runtime, service.owner_policy).reads
        cut = native_reads._cut(binding=S.binding_of(runtime.ro), participant_id=ctx.participant_id,
            incarnation=ctx.incarnation, deadline=budget.deadline, cancel=budget.cancel)
        native = NativeTrainedSet(runtime, service, cut, block=body['block'])
        selected = native.source._body(body['packet'])
        require((selected['participant_id'], selected['incarnation']) ==
            (ctx.participant_id, ctx.incarnation), D.WRONG_INCARNATION)
        member = cut.current_participant(ctx.participant_id).value
        require(member['node_pubkey'] == ctx.signer_key, D.REFUSED_AUTH)
        keys = tuple(dict.fromkeys((*service.auth_keys(ctx.participant_id, ctx.incarnation),
            *native.read_keys((body['packet'],)))))
        reads = service._read(service.p, keys)
        tx = service._base(reads, service.p)
        service.authorize(tx, reads, ctx.participant_id, ctx.incarnation)
        service._package(reads, ctx.package_digest)
        if body['kind'] == 'native-productive-observation':
            packet = body['packet']
            native.authenticate(packet, reads)
            accepted, _, _, _ = native.source.authenticate_inputs(native.consumer.asynchronous, packet,
                tx=tx, reads=reads, now_ms=time.time_ns()//1_000_000)
            result = dict(v=1, source_head_cid=cut.head_cid, stamp=accepted.stamp_bytes())
            if 'v' in body:
                from mesh.runtime.fleet_native_training_receipt import accepted_optimizer_window
                from mesh.control import native_training_source as training
                from mesh.runtime.native_training_reads import read_rows
                window = accepted_optimizer_window(cut, selected['sequence'])['window']
                suffixes = []
                for seq in range(window['first'], window['last'] + 1):
                    name = training.key_for(cut.participant_id, cut.incarnation, seq)
                    suffixes.extend((name, 'source/'+name))
                physical = read_rows(service.store, [service.p.key(k) for k in suffixes],
                                     revision=reads.revision, budget=budget)
                floor = cut._source('ownership', service.p.partition)['revision']
                for key in suffixes:
                    row = physical[service.p.key(key)]
                    require(row is not None and row.lease == 0 and 0 < row.mod_revision <= floor and
                            row.value == cut._rows['ownership', service.p.partition, key], D.HEAD_STALE)
                    tx.mod(key, row.mod_revision)
                result.update(v=2, window=window)
        else:
            plan = native.plan((body['packet'],), tx=tx, reads=reads, now_ms=time.time_ns()//1_000_000)
            if any(item.weight > 0 for item in plan.result.accepted):
                native.numerical_inputs(plan, tx=tx, reads=reads)
            result = dict(v=1, source_head_cid=cut.head_cid, set_identity=plan.identity, record=plan.record)
        require(not tx.success, D.REFUSED_AUTH)
        # Check bytes at the original MVCC revision before using their
        # modification revisions to close the preview in one transaction.
        from mesh.runtime.native_training_reads import pin_checked_versions
        pin_checked_versions(service.store, tx, revision=reads.revision, budget=budget)
        tx.check_budget()
        require(service.store.txn(tx.compares, []).succeeded, D.REFUSED_PREDECESSOR)
        raw = cbor.encode(result)
        require(len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        native.check()
        budget.check()
        return raw
