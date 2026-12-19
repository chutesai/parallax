"""Exact warm-state consumer for participant-owned L4 safe-point hooks.

This module has no control-store connection, signing key or release timer.
Participant mounts supply accepted reads and real router/intake hooks. Schema,
services and publication still own authenticated transitions and durability.
"""
from copy import deepcopy
from mesh.runtime.fleet_geometry import validate_geometry

import torch

from mesh.control import schema as S
from mesh.runtime.fleet_formats import adapters as F, tensors as V
from mesh.runtime.dyn_ownership.handoff import (
    HandoffAttempt, gather_donor_cut, install_exact_slice, prepare_handoff_ready,
    runtime_index, validate_exact_state,
)
from mesh.runtime.dyn_ownership.state import export_slot, pack, unpack, preflight_slot, require
from mesh.runtime.promotion_adoption import BlockInstallState, HEAD_RECORD
from mesh.runtime.owner_assignment import OWN_ROW
from mesh.wire import cbor, ids
from mesh.wire.status import DynStatus as D


def conjoin_install_window(gate, acceptances, *, tx, reads, now_ms, state_digest,
                           prior_consumed_vector, new_consumed_vector):
    """I's batch T5 preflight: stage only compares, before any model mutation.

    Services attaches these guards to the original candidate transaction. A
    batch may consume contiguous prefixes on independent streams, and cannot
    advance any other vector entry. Every packet is reauthenticated at the
    identical original source/state/policy cut; failed batches leave tx intact.
    """
    from mesh.control import txn as T
    from mesh.runtime.fleet_async import FleetAsync, AsyncAcceptance
    from mesh.runtime.backbone.dyn_handlers.publication import vector
    require(type(gate) is FleetAsync and type(acceptances) is tuple and bool(acceptances)
            and all(type(a) is AsyncAcceptance for a in acceptances), 'full async install window required', D.REFUSED_AUTH)
    prior, new = vector(cbor.decode(prior_consumed_vector)), vector(cbor.decode(new_consumed_vector))
    expected, sequences = dict(prior), {}
    staged = T.Txn(tx.p)
    for acceptance in acceptances:
        snap = acceptance.stamp.snapshot
        seq = acceptance.identity[2]
        seen = sequences.setdefault(snap.stream_id, [])
        require(seq not in seen, 'duplicate async install evidence', D.REFUSED_REPLAY)
        seen.append(seq)
        gate.require_install(acceptance, tx=staged, reads=reads, now_ms=now_ms,
            state_digest=state_digest, prior_consumed_vector=prior_consumed_vector,
            new_consumed_vector=cbor.encode([dict(stream_id=k, seq=v) for k, v in
                sorted({**prior, snap.stream_id: seq}.items())]))
        expected[snap.stream_id] = max(expected.get(snap.stream_id, 0), seq)
    for stream, values in sequences.items():
        start = prior.get(stream, 0) + 1
        require(sorted(values) == list(range(start, start + len(values))),
                'async install must consume a contiguous evidence prefix', D.REFUSED_BINDING)
    require(new == expected, 'async batch advances an unrelated or incomplete stream', D.REFUSED_BINDING)
    tx.policy(reads.get('policy'), supported_versions=(2,))
    FleetAsync._conjoin(tx, staged)
    return acceptances


class FleetHandoffProvider:
    """Configured once by a backend, before reading a donor's state.

    slot_templates maps (layer, expert) to FF-HANDOFF layout templates, including
    all lazy moment/counter/restart names. versions pins per-slot cadence values
    from the accepted expert cut, not the target's stale resident versions.
    source_specs and receiver_specs map (layer, expert, *typed path) to TensorSpec;
    these trusted backend declarations pin names and axis meaning independently
    of tensor bytes. Received state cannot select templates or dtypes.
    """
    def __init__(self, coordinator, *, geometry, binding, run_object, slot_templates,
                 router_template, versions, source_specs, receiver_specs,
                 install_router, read_router, install_intake, read_intake, bridge=None):
        self.run = S.RUN_OBJECTS.validate(run_object)
        self.binding = S.binding_of(binding)
        validate_geometry(geometry, self.run)
        require(S.binding_of(self.run) == self.binding and geometry.rank_count == self.run['rank_count'],
                'handoff geometry/run binding differs', D.REFUSED_BINDING)
        require(all(callable(h) for h in (install_router, read_router, install_intake, read_intake)),
                'handoff requires live install/readback hooks', D.REFUSED_STATE)
        slots = {(l, e) for _, l, e in geometry.slots}
        require(set(slot_templates) == set(versions) == slots, 'receiver templates must pin complete geometry')
        require(set(source_specs) == set(receiver_specs) and bool(source_specs), 'named tensor specifications required')
        for path in source_specs:
            V.require_spec(source_specs[path], receiver_specs[path])
        tensor_layouts = {}
        def layouts(value, path):
            if isinstance(value, V.TensorLayout):
                tensor_layouts[path] = value
            elif type(value) is dict:
                for key, item in value.items():
                    layouts(item, (*path, key))
            elif type(value) in (tuple, list):
                for i, item in enumerate(value):
                    layouts(item, (*path, i))
        for slot, template in slot_templates.items():
            layouts(template, slot)
        layouts(router_template, (None, None, 'router_balancing'))
        require(set(tensor_layouts) == set(receiver_specs), 'specifications must cover every receiver tensor')
        for path, layout in tensor_layouts.items():
            spec = receiver_specs[path]
            require((spec.name, spec.dtype, spec.shape) ==
                    ('/'.join(map(str, path[2:])), layout.dtype, layout.shape),
                    'receiver tensor specification differs from layout', D.REFUSED_BINDING)
        require(all(set(v) == {'base_versions', 'scale_versions', 'head_epochs', 'epochs'}
                    and all(type(n) is int and n >= 0 for n in v.values()) for v in versions.values()),
                'accepted per-expert version pins required')
        self.coordinator, self.geometry, self.bridge = coordinator, geometry, bridge
        self.templates, self.router_template = deepcopy(slot_templates), deepcopy(router_template)
        self.versions, self.specs = deepcopy(versions), deepcopy(receiver_specs)
        self._prepared = {}
        self.install_router, self.read_router = install_router, read_router
        self.install_intake, self.read_intake = install_intake, read_intake

    def _capture_specs(self, slot, value):
        seen = set()
        def visit(v, path):
            if isinstance(v, torch.Tensor):
                key = (*slot, *path)
                require(key in self.specs, 'unconfigured tensor in donor inventory')
                spec = self.specs[key]
                # Names/axes describe these explicitly selected runtime fields;
                # no transpose, dtype conversion or float materialization occurs.
                actual = V.TensorSpec('/'.join(map(str, path)), str(v.dtype).removeprefix('torch.'),
                                      tuple(v.shape), spec.axes)
                V.require_spec(actual, spec)
                require(v.is_contiguous(), 'donor raw tensor layout must be C contiguous')
                captured = V.capture(spec, v.detach().cpu().reshape(-1).view(torch.uint8).numpy(),
                                     byteorder='little', layout='C', raw_byte_view=True)
                require(captured.data == V.unpack(pack(v)).data, 'raw capture differs', D.REFUSED_DIGEST)
                seen.add(key)
            elif type(v) is dict:
                for key, item in v.items():
                    visit(item, (*path, key))
            elif type(v) in (tuple, list):
                for i, item in enumerate(v):
                    visit(item, (*path, i))
        visit(value, ())
        require(seen == {key for key in self.specs if key[:2] == slot}, 'tensor specification inventory differs')

    def preflight(self, state, *, head_bytes, expected_digest, expected_rank_digests):
        require(state.geometry == self.geometry, 'receiver geometry differs', D.REFUSED_BINDING)
        # Load outer canonical bytes under the authenticated state digest, then
        # check all twelve components on every rank before any target mutation.
        loaded = F.load_block(state.to_bytes(), geometry=self.geometry, block=state.block,
                              expected_digest=expected_digest, state_type=BlockInstallState)
        validate_exact_state(loaded, head_bytes=head_bytes, binding=self.binding, run_object=self.run)
        require(tuple(expected_rank_digests) == loaded.rank_digests(), 'every positional rank digest must match', D.REFUSED_DIGEST)
        head = HEAD_RECORD.decode(head_bytes)
        lineage = cbor.encode(dict(**self.binding, block=state.block, head_digest=ids.sha256(head_bytes),
                                   term=head['term'], fold_seq=head['fold_seq']))
        slots = {(l, e) for b, l, e in self.geometry.slots if b == state.block}
        from mesh.runtime.fleet_formats.consumer import ReceiverSchema, prepare_install
        specs = {k: v for k, v in self.specs.items() if k[:2] in slots or k[:2] == (None, None)}
        receiver = ReceiverSchema(self.geometry, state.block, {s: self.templates[s] for s in slots},
            self.router_template, specs, specs)
        complete = prepare_install(loaded, receiver=receiver, expected_digest=expected_digest,
            expected_lineage=lineage, consumed_vector_cid=head['consumed_vector_cid'],
            expected_bookkeeping_vector=cbor.encode(head['consumed_vector']))
        prepared = complete.values
        for slot, payload in prepared.slots.items():
            # Vote on the actual receiving runtime/config as well as the pinned
            # wire templates. Delaying this check until install_slice would let
            # peers mutate before a rank with a different optimizer refused.
            preflight_slot(self.coordinator, runtime_index(self.coordinator, slot[0]), slot[1],
                           unpack(V.pack(payload)), bridge=self.bridge)
            for name, expected in self.versions[slot].items():
                value = payload['fold_cadence'][name]
                require(isinstance(value, V.TensorBytes) and value.shape == () and value.dtype == 'int64'
                        and int.from_bytes(value.data, 'little', signed=True) == expected,
                        'expert cut version differs', D.REFUSED_PREDECESSOR)
        self._prepared[state.state_digest] = (head_bytes, tuple(expected_rank_digests), complete)
        return loaded

    def capture(self, lockstep, *, block, head_bytes, local_head_bytes, source_own_term):
        # The trainer owns entry at its drained model-safe fold boundary.
        # Gather itself carries export failures through the node-abort protocol.
        from mesh.runtime.promotion_adoption import FailoverNodeAbort
        try:
            def check_local():
                for b, layer, expert in self.geometry.slots:
                    index = runtime_index(self.coordinator, layer)
                    if b == block and expert in self.coordinator.runtimes[index].owner_expert_ids:
                        row = export_slot(self.coordinator, index, expert, bridge=self.bridge)
                        self._capture_specs((layer, expert), row)
            ok = True
            router = None
            bookkeeping = None
            try:
                self.coordinator.optimizer.drain_owner_lane(timeout_s=self.run['timing']['T_coll'] / 1000)
                check_local()
                router = self.read_router(block)
                intake = self.read_intake(block)
                require(type(intake) is dict, 'live donor intake snapshot required')
                bookkeeping = {name: intake[name] for name in ('consumed_sequences', 'evidence_watermarks')}
                vector = cbor.encode(HEAD_RECORD.decode(head_bytes)['consumed_vector'])
                require(all(type(v) is bytes and v == vector for v in bookkeeping.values()),
                        'actual donor intake differs from committed head', D.REFUSED_DIGEST)
            except Exception:
                ok = False
            require(lockstep.sync(ok), 'donor tensor specifications differ')
            cut = gather_donor_cut(lockstep, self.coordinator, geometry=self.geometry, block=block,
                head_bytes=head_bytes, local_head_bytes=local_head_bytes, binding=self.binding,
                router_balancing=router, run_object=self.run,
                source_own_term=source_own_term, bridge=self.bridge, bookkeeping=bookkeeping)
            ok = True
            try:
                self.preflight(cut.state, head_bytes=head_bytes, expected_digest=cut.state.state_digest,
                               expected_rank_digests=cut.state.rank_digests())
            except Exception:
                ok = False
            require(lockstep.sync(ok), 'donor full-state preflight failed')
            return cut
        except Exception as exc:
            raise FailoverNodeAbort('donor safe-point capture failed; whole node abort required') from exc

    def prepare_ready(self, lockstep, *, load_attempt, load_state, target_pubkey, signing_seed=None):
        def prepare(attempt):
            state = load_state(attempt)
            require(ids.sha256(cbor.encode(list(state.rank_digests()))) == attempt.xfer['ready_digest'],
                    'rank vector differs from sealed attempt', D.REFUSED_DIGEST)
            return self.preflight(state, head_bytes=attempt.head_bytes,
                expected_digest=attempt.xfer['state_digest'], expected_rank_digests=state.rank_digests())
        try:
            return prepare_handoff_ready(lockstep, load_attempt=load_attempt, prepare_state=prepare,
                install_slice=self.install_slice, target_pubkey=target_pubkey, signing_seed=signing_seed,
                run_object=self.run)
        except Exception:
            # A peer may have failed its readback after this rank succeeded.
            # Every rank quarantines its aliases until whole-node disposal.
            self.coordinator._ownership_tainted = True
            self._prepared.clear()
            raise

    def install_slice(self, state, slots):
        require(state.state_digest in self._prepared, 'full receiver preflight required before install', D.REFUSED_STATE)
        head, ranks, prepared = self._prepared[state.state_digest]
        require(prepared.raw == state.to_bytes(), "prepared state changed", D.REFUSED_DIGEST)
        return install_exact_slice(self.coordinator, state, slots, bridge=self.bridge,
            preflight=lambda value: self.preflight(value, head_bytes=head,
                expected_digest=state.state_digest, expected_rank_digests=ranks),
            install_router=self.install_router, read_router=self.read_router,
            install_intake=self.install_intake, read_intake=self.read_intake)

    def hooks(self):
        """Participant mount surface; no transport or planner authority is invented."""
        return dict(capture_handoff=self.capture, prepare_handoff_ready=self.prepare_ready,
                    install_exact_slice=self.install_slice, router_source=self.read_router,
                    install_router=self.install_router, read_router=self.read_router,
                    install_intake=self.install_intake, read_intake=self.read_intake)


class HandoffReadProvider:
    """Read hooks over one live accepted closure per operation, never trainer etcd.

    These snapshots describe held blocks and incoming attempts. They grant no
    transition authority: the relay still compares live auth/fence/term/receipts.
    Missing block-head export remains RETRY_UNAVAILABLE, never a resident fallback.
    """
    def __init__(self, reads, *, geometry, binding, run_object, participant_id, incarnation):
        self.reads, self.geometry = reads, geometry
        self.binding, self.run = S.binding_of(binding), S.RUN_OBJECTS.validate(run_object)
        validate_geometry(geometry, self.run)
        self.pid, self.inc = participant_id, incarnation
        require(S.binding_of(self.run) == self.binding and geometry.rank_count == self.run['rank_count'],
                'handoff read geometry/run differs', D.REFUSED_BINDING)

    def _cut(self):
        from mesh.runtime.committed_reads import CommittedReadCut
        cut = self.reads.cut()
        require(type(cut) is CommittedReadCut and cut.binding == self.binding
                and (cut.participant_id, cut.incarnation) == (self.pid, self.inc)
                and S.RUN_OBJECTS.encode(cut._run) == S.RUN_OBJECTS.encode(self.run),
                'handoff read requires current accepted participant cut', D.REFUSED_AUTH)
        cut._check_current()
        return cut

    def held_blocks(self):
        """Committed ACTIVE blocks for drain planning, never release authority."""
        cut = self._cut()
        held = []
        for block in self.geometry.blocks:
            own = OWN_ROW.decode(cut.ownership(block).raw)
            if own['state'] == 'ACTIVE' and (own['holder_pid'], own['holder_inc']) == (self.pid, self.inc):
                held.append(block)
        cut._check_current()
        return tuple(held)

    def transfer_targets(self):
        cut = self._cut()
        targets = []
        for block in self.geometry.blocks:
            own = OWN_ROW.decode(cut.ownership(block).raw)
            # The cut validated complete source cover, so this is authenticated
            # absence, not a failed transport response being treated as empty.
            if ('ownership', cut._home(block), f'xfer/{block}') not in cut._rows:
                continue
            row = cut.record('ownership', f'xfer/{block}', S.ownership_schema("xfer", self.run), partition=cut._home(block))
            xfer = row.value
            if (xfer['status'] == 'OPEN' and xfer['attempt_active'] and xfer['kind'] == 'handoff'
                and (xfer['to_pid'], xfer['to_inc']) == (self.pid, self.inc)):
                require(own['state'] in ('HANDOFF', 'SEALED') and own.get('xfer_attempt') == xfer['attempt_id']
                        and own['term'] == xfer['expected_own_term'] and xfer['block'] == block,
                        'incoming handoff differs from committed own row', D.REFUSED_ATTEMPT)
                if own['state'] == 'SEALED':
                    targets.append(xfer)
        cut._check_current()
        return tuple(targets)

    def load_handoff_attempt(self, block):
        cut = self._cut()
        own = cut.ownership(block)
        # The legacy discovery XFER validator still conflates inactive
        # terminals with parked OPEN carriers. Use the ownership decoder over
        # the same authenticated source bytes, then refuse terminals explicitly.
        xfer = cut.record('ownership', f'xfer/{block}', S.ownership_schema("xfer", self.run), partition=cut._home(block))
        cut._participant_fences()
        from mesh.control import members as M
        target = cut.record('members', 'pterm/' + self.pid, M.PARTICIPANT_TERM).value
        require((target['incarnation'], target['status'], target['participant_term']) ==
                (self.inc, 'live', xfer.value['destination_term']), 'target authorization changed', D.REFUSED_AUTH)
        require((xfer.value['to_pid'], xfer.value['to_inc']) == (self.pid, self.inc),
                'handoff read names another target', D.WRONG_INCARNATION)
        require(xfer.value['status'] == 'OPEN' and xfer.value['attempt_active'],
                'terminal or parked handoff cannot prepare', D.REFUSED_STATE)
        head = cut.head(block)
        attempt = HandoffAttempt(S.LINEAGE_BINDING.encode(dict(v=1, **self.binding)),
            own.raw, xfer.raw, head.raw, own.proof.revision, S.RUN_OBJECTS.encode(self.run))
        require((attempt.xfer['to_pid'], attempt.xfer['to_inc']) == (self.pid, self.inc),
                'handoff read names another target', D.WRONG_INCARNATION)
        cut._check_current()
        return attempt

    def own(self, block):
        cut = self._cut()
        row = cut.ownership(block)
        OWN_ROW.decode(row.raw)
        cut._check_current()
        return row

    def hooks(self):
        return dict(read_held_blocks=self.held_blocks, transfer_targets=self.transfer_targets,
                    load_handoff_attempt=self.load_handoff_attempt, read_handoff_own=self.own)
