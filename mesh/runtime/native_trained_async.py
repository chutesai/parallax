"""Original T5 source for a native first trained whole-owner input.

The original G/T58 checkpoint proves the sent rows; E's independent retained
W6 source proves the current numerical base. Current qualification, original
Join, leases, fences and immutable source cursors join the SAME effect CAS.
T2 still decides admission weight. This source neither folds nor installs.
"""
import time
from contextvars import ContextVar
from functools import partial

from mesh.control import members as M, schema as S, txn as T
from mesh.control import native_training_source as N
from mesh.control.native_training_policy import BLOCK_POLICY, validate
from mesh.runtime.backbone.dyn_handlers import publication as E
from mesh.runtime.backbone.dyn_handlers.trunk import CONTRIBUTION
from mesh.runtime.fleet_async import AsyncSnapshot
from mesh.runtime.fleet_native_block_contribution import manifest, verify_packet
from mesh.runtime.fleet_native_verified_base import keys as base_keys, read as read_base
from mesh.runtime.join_control_pack import require
from mesh.runtime.native_training_screen import NativeTrainingScreenSource
from mesh.runtime.promotion_adoption import BLOCK_COMPONENTS
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynStatus as D


# Only the synchronous closing T5 call may return its numerical operands.
# Requests on other threads or independent nested effects have their own slot.
_numerical_call = ContextVar('native_trained_numerical_call', default=None)


class NativeTrainedAsyncSource:
    """One original relay effect/cut, no retained authorization decisions.

    The initial version deliberately requires the original ACTIVE first head
    and the complete signed initial checkpoint. Later terms, reset lineages,
    and stale numerical bases need their own original source; none falls back
    to a fresh checkpoint or a caller-selected publication round here.
    """
    def __init__(self, runtime, publication, cut, *, block, input_blob=None):
        require(type(publication) is E.PublicationService and
            validate(publication.ro) == BLOCK_POLICY and 'async_policy' in publication.ro,
            D.REFUSED_POLICY)
        self.screen = NativeTrainingScreenSource(runtime, publication, cut, block=block)
        self.service, self.cut, self.run, self.block = publication, cut, cut._run, block
        require(input_blob is None or callable(input_blob), D.REFUSED_BINDING)
        self.input_blob = partial(publication._cpu_source_blob, budget=cut.budget) if input_blob is None else input_blob

    def _body(self, raw):
        require(type(raw) is bytes and 0 < len(raw) <= S.CONTROL_BYTES, D.REFUSED_LIMIT)
        body = CONTRIBUTION.decode(envelope.open_envelope(raw)['body'])
        require(S.binding_of(body) == self.cut.binding and body['frag'] == self.block and
            (body['participant_id'], body['incarnation']) in self.screen.subjects and
            0 < body['sequence'] <= self.run['replay_window_keys'], D.REFUSED_BINDING)
        return body

    def _head(self):
        # record() proves source membership. E's original full historical W6
        # gate in snapshot is mandatory before this becomes a numerical base.
        return self.cut.record('ownership', f'head/{self.block}', E.HEAD,
            partition=self.cut._home(self.block))

    def keys(self, raw):
        body = self._body(raw)
        head = self._head().value
        key = N.key_for(body['participant_id'], body['incarnation'], body['sequence'])
        own = self.cut.ownership(self.block).value
        return tuple(dict.fromkeys((*self.screen.keys(), key, 'source/'+key,
            *self.service.auth_keys(own['holder_pid'], own['holder_inc']),
            *base_keys(self.service, head))))

    def authenticate_inputs(self, gate, raw, *, tx, reads, now_ms):
        from mesh.runtime.fleet_async import FleetAsync
        require(type(gate) is FleetAsync and gate.source is self, D.REFUSED_BINDING)
        outputs = []
        token = _numerical_call.set((self, raw, reads, outputs))
        try:
            accepted = gate.authenticate(raw, tx=tx, reads=reads, now_ms=now_ms)
        finally:
            _numerical_call.reset(token)
        require(len(outputs) == 1, D.REFUSED_RECEIPT)
        snapshot, sender, base, prepared = outputs[0]
        require(snapshot is accepted.stamp.snapshot and snapshot.base_digest == ids.sha256(base.head)
                and snapshot.state_digest == prepared['owner_state'].state_digest, D.REFUSED_DIGEST)
        return accepted, sender, base, prepared

    def snapshot(self, raw, body, reads, guards):
        measured = self._measure(raw, body, reads, guards)
        call = _numerical_call.get()
        if call is not None and self is call[0] and raw == call[1] and reads is call[2]:
            call[3].append(measured)
        return measured[0]

    def _measure(self, raw, body, reads, guards):
        require(type(guards) is T.Txn and type(reads) is T.Reads and
            reads.partition == guards.p == self.service.p and self._body(raw) == body,
            D.REFUSED_BINDING)
        before = tuple(guards.success)
        require(reads.decoded('policy', S.POLICY_COPIES)['run_status'] == 'TRAINING', D.REFUSED_STATE)
        for key in self.keys(raw):
            require(self.service.p.key(key) in reads.rows, D.RETRY_UNAVAILABLE)
            guards.row(key, reads.get(key))
        pid, inc, seq = body['participant_id'], body['incarnation'], body['sequence']
        sender = self.screen._cut(pid, inc)
        # Reuse the real native T2 source only for its original qualification,
        # Join, current source/head, lease/fence and FIFO compare chain. T5 does
        # not infer positive admission weight from the returned observation.
        self.screen.snapshot(guards, reads, pid, inc, now_ms=time.time_ns()//1_000_000)
        own = self.cut.ownership(self.block).value
        require((own['holder_pid'], own['holder_inc']) == (pid, inc), D.REFUSED_TERM,
            'this original native input is the actual owner share')
        self.service.authorize(guards, reads, pid, inc)
        member = sender.current_participant(pid).value
        current = self._head()
        verified = read_base(self.service, guards, reads, current.raw,
            publisher_pubkey=member['node_pubkey'])
        head = current.value
        require((head['term'], head['fold_seq']) == (1, 1), D.REFUSED_PREDECESSOR)
        root = self.input_blob(body['payload_cid'])
        selected = manifest(root, self.run)
        require((selected['block'], selected['sequence']) == (self.block, seq), D.REFUSED_BINDING)
        prepared = verify_packet(sender, raw, root, self.input_blob)

        # verify_packet reconstructed both owners from the signed original
        # export and this G checkpoint, including physical CID reads on a
        # decode-cache hit. Compare E to that same original within this call.
        original = prepared['initial_owner']
        # E publishes its exact initial bytes and then pins only the global
        # head lineage. Every physical slot and BOTH intake vectors must still
        # equal this original checkpoint. Numerical G cannot supply a new base.
        for name in BLOCK_COMPONENTS:
            expected, actual = original.component(name), verified.state.component(name)
            if name == 'publication_lineage':
                expected = [(l,e,v) for l,e,v in original._rows(expected) if l is not None]
                actual = [(l,e,v) for l,e,v in verified.state._rows(actual) if l is not None]
            require(expected == actual, D.REFUSED_PREDECESSOR, 'native T5 original base differs: '+name)
        from mesh.runtime.fleet_formats import adapters as A
        from mesh.runtime.fleet_native_contribution import _integer
        read_slot = A.block_slot_reader(verified.state)
        base_versions = {_integer(read_slot(row['layer'], row['expert'])
            ['fold_cadence']['base_versions']) for row in selected['rows']}
        # Native FHE versions count numerical expert rounds. The first E head
        # stores round zero; its publication sequence is one. Never substitute
        # E's publication index for the original main numerical version.
        require(base_versions == {0} and (body['base_version'], body['version'], body['staleness']) == (0,1,0),
            D.REFUSED_PREDECESSOR)
        imported = sender.record('ownership', N.key_for(pid,inc,seq), N.SOURCE)
        require(reads.get(N.key_for(pid,inc,seq)).value == imported.raw, D.REFUSED_PREDECESSOR)
        N.cursor_matches(reads.decoded('source/'+N.key_for(pid,inc,seq), M.PROJECTION_CURSOR),
            imported.value, self.run)
        consumed = cbor.encode(head['consumed_vector'])
        for name in ('consumed_sequences','evidence_watermarks'):
            rows = verified.state._rows(verified.state.component(name))
            require([(l,e,v) for l,e,v in rows if l is None] == [(None,None,consumed)], D.REFUSED_REPLAY)
        expiry = prepared['original_expiry_unix_ms']
        sender._participant_fences(); sender._check_current(); sender.budget.check()
        require(tuple(guards.success) == before, D.REFUSED_AUTH)
        require(time.time_ns()//1_000_000 < expiry, D.REFUSED_DEADLINE)
        snapshot = AsyncSnapshot(binding_bytes=cbor.encode(sender.binding), packet_digest=ids.sha256(raw),
            head_cid=imported.value['source_head_cid'], source_vector_cid=imported.value['source_vector_cid'],
            dependency_vector_cid=imported.value['dependencies'], policy_cid=ids.cid(reads.get('policy').value),
            participant_pubkey=member['node_pubkey'], participant_id=pid, incarnation=inc,
            frag=self.block, version=1, base_version=0, base_digest=ids.sha256(current.raw), head_version=0,
            grant_id=body['grant_id'], actual_tokens=body['actual_tokens'], capacity_class=member['capacity_class'],
            capability_limits_cid=self.run['capability_limits'], deadline_unix_ms=expiry,
            state_digest=prepared['owner_state'].state_digest, consumed_vector=consumed, stream_id=pid)
        return snapshot, sender, verified, prepared
