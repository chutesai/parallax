"""Produce evidence from a full resident install and independent live readback.

The participant owns the safe point and authenticated head selection. This
adapter uses its existing complete-state installer; preflight alone is never
an installed-state receipt. It cannot publish READY or authorize a head.
"""

from dataclasses import dataclass

from mesh.runtime.fleet_formats import adapters as F
from mesh.runtime.fleet_formats.consumer import prepare_install
from mesh.runtime.fleet_formats.identity import complete_state_identity
from mesh.wire import cbor, ids
from ops.qual.dyn_hardware.binding import VerifiedInputs, require

GIB = 1 << 30


def mixed_resource_check(class_id, sample, *, admission, baseline_swap_bytes):
    """One UMA pool, including owner/staging/native/proxy working sets.

    Samples come from the installed host reader; this pure check grants no
    capacity. R-MLXADMIT supersedes the old 110/104/12 Mac proposal.
    """
    require(class_id in ('spark-gb10-128', 'm5max-128'), 'production class required')
    required = ('physical_bytes', 'available_bytes', 'device_allocated_bytes',
                'process_tree_resident_bytes', 'swap_used_bytes', 'free_disk_bytes', 'scratch_bytes')
    require(type(sample) is dict and all(type(sample.get(k)) is int and sample[k] >= 0 for k in required),
            'complete nonnegative resource sample required')
    require(type(baseline_swap_bytes) is int and baseline_swap_bytes >= 0, 'original swap baseline required')
    mac = class_id == 'm5max-128'
    reserve, cap, admission_floor = 8*GIB, (96 if mac else 104)*GIB, (100 if mac else 110)*GIB
    require(sample['available_bytes'] <= sample['physical_bytes'], 'physical UMA accounting differs')
    require(sample['available_bytes'] >= (admission_floor if admission else reserve), 'UMA reserve/admission failed')
    require(sample['device_allocated_bytes'] <= cap, 'device allocation cap failed')
    # Device allocations are already inside physical/process memory. Do not
    # add them again as if this were a discrete VRAM machine.
    require(sample['device_allocated_bytes'] <= sample['process_tree_resident_bytes'] <= sample['physical_bytes'] - reserve,
            'whole process tree exceeds physical UMA budget')
    require(sample['swap_used_bytes'] - baseline_swap_bytes <= (0 if mac else 64 << 20), 'swap growth failed')
    require(sample['scratch_bytes'] <= 80*GIB, 'trainer scratch budget failed')
    require(sample['free_disk_bytes'] >= (120*GIB if admission else 0), 'trainer disk admission failed')


def mixed_disk_budget(objects, *, fixed_bytes, free_bytes):
    """Count real per-store content once, across BOTH granted ds roots.

    objects contains the complete retained inventory, including genesis,
    checkpoint components, pending/idempotent preparations and old roots still
    referenced by accepted heads. An object has its original CID, byte length,
    and the exact relay stores retaining it. Deduplication is local to a store;
    two copies of one CID in different stores still consume twice its length.
    fixed_bytes includes packages, WAL allowance, bounded logs and stream proxy.
    """
    require(type(fixed_bytes) is int and fixed_bytes >= 0 and
            type(free_bytes) is int and free_bytes >= 0, 'measured fixed/free bytes required')
    seen, content = {}, 0
    for row in objects:
        require(type(row) is dict and ids.is_cid(row.get('cid')) and
                type(row.get('bytes')) is int and row['bytes'] > 0, 'original content inventory required')
        stores = row.get('stores')
        require(type(stores) is tuple and len(set(stores)) == len(stores) and
                2 <= len(stores) <= 3 and set(stores) <= {'r0', 'r1', 'r2'}, 'original r=2 placement required')
        for store in stores:
            key = store, row['cid']
            require(key not in seen or seen[key] == row['bytes'], 'same CID has conflicting lengths')
            if key not in seen:
                content += row['bytes']
                seen[key] = row['bytes']
    total = fixed_bytes + content
    require(total <= 100_000_000_000 and total <= free_bytes, 'aggregate ds 100GB/free disk budget failed')
    return dict(content_bytes=content, fixed_bytes=fixed_bytes, total_bytes=total, limit_bytes=100_000_000_000)


def mixed_checkpoint_readback(cut, *, geometry, manifests, relay_stores):
    """Verify an already committed checkpoint using I/E's original verifiers.

    Capture/quiescence belongs to the resident backend safe point. This reader
    cannot make a local save durable or mint a receipt. Every original block
    manifest must be retained by current ownership and match the accepted head;
    the two original authorized stores are read independently for all12 bytes.
    The existing two-domain rule is preserved, including on a one-host plan.
    """
    from types import SimpleNamespace
    from mesh.control import projection as P, schema as S, txn as T
    from mesh.participant.session import HeadKeeper
    from mesh.runtime.committed_reads import CommittedReadCut
    from mesh.runtime.backbone.dyn_handlers.publication import RECEIPT_SET
    from mesh.runtime.backbone.dyn_relay.runtime import CIDStore
    from mesh.runtime.dyn_ownership.receipts import verify_set
    from mesh.runtime.promotion_adoption import verify_block_manifest

    require(type(cut) is CommittedReadCut and type(cut.keeper) is HeadKeeper,
            'original accepted cut required for checkpoint')
    require(cut._run['execution_profile'] == 'production' and geometry.rank_count == 1 and
            tuple(geometry.blocks) == tuple(range(cut._run['geometry']['B'])), 'full sealed geometry required')
    require(type(manifests) is dict and set(manifests) == set(geometry.blocks), 'every checkpoint block required')
    require(type(relay_stores) is dict and all(type(s) is CIDStore for s in relay_stores.values()),
            'original independent relay stores required')
    require(len({(s.directory.stat().st_dev, s.directory.stat().st_ino) for s in relay_stores.values()}) == len(relay_stores),
            'aliased relay stores refused')
    results = []
    for block in geometry.blocks:
        cut._check_current()
        own, head = cut.ownership(block).value, cut.head(block).value
        cid = own.get('retained_manifest_cid')
        require(cid is not None and cid == manifests[block]['manifest_cid'], 'checkpoint not retained by current ownership')
        raw = cut.blob(cid)
        owner = cut.current_participant(own['holder_pid']).value
        verified = verify_block_manifest(raw, owner['node_pubkey'], binding=cut.binding,
            geometry=geometry, block=block, term=head['term'], cut_fold_seq=head['fold_seq'],
            consumed_vector_cid=head['consumed_vector_cid'], run_object=cut._run)
        state = verified.load(cut.blob)
        require(len(state.components) == 12, 'checkpoint must retain all twelve state components')
        attempt = manifests[block]['attempt_id']
        key = S.rest('receipt', 'manifest', block, attempt)
        home = cut._home(block)
        receipt_raw = cut.record('ownership', key, RECEIPT_SET, partition=home).raw
        partition = S.Partition(cut.binding['run_id'], 'ownership', home)

        class Copies:
            def get(self, suffix):
                if suffix == key:
                    return None
                row = cut.record('ownership', suffix, P.SOURCE_COPY, partition=home)
                return SimpleNamespace(value=row.raw, key=partition.key(suffix), mod_revision=row.proof.revision)

        # Scratch compare builder only. It is NEVER submitted as a transaction.
        rs = verify_set(Copies(), T.Txn(partition), key=key, receipt_set=receipt_raw,
            binding=cut.binding, kind='manifest', block=block, attempt_id=attempt,
            raw=raw, body=cbor.decode(verified.body_bytes), read_blob=cut.blob)
        body = cbor.decode(verified.body_bytes)
        for peer in rs['replica_ids']:
            require(peer in relay_stores, 'original receipt store readback unavailable')
            store = relay_stores[peer]
            require(store.get(cid) == raw, 'original manifest independent readback failed')
            for component, expected in zip(body['components'], state.components, strict=True):
                actual = store.get(component['cid'])
                require(actual is not None and actual == expected and len(actual) == component['byte_len'],
                        'independent checkpoint component readback failed')
        results.append(dict(block=block, manifest_cid=cid, receipt_set=receipt_raw,
                            state_digest=state.state_digest, rank_digests=state.rank_digests()))
    cut._check_current()
    return tuple(results)


def _readback(provider, state):
    from mesh.runtime.dyn_ownership.handoff import runtime_index
    from mesh.runtime.dyn_ownership.state import export_slot, pack
    from mesh.runtime.fleet_formats.tensors import unpack
    from mesh.runtime.promotion_adoption import BlockInstallState

    rows = {(l, e): unpack(pack(export_slot(provider.coordinator,
        runtime_index(provider.coordinator, l), e, bridge=provider.bridge)))
        for b, l, e in state.geometry.slots if b == state.block}
    intake = provider.read_intake(state.block)
    require(type(intake) is dict and {'evidence_watermarks', 'consumed_sequences',
            'publication_lineage'} <= set(intake), 'partial installed intake')
    require(intake['evidence_watermarks'] == intake['consumed_sequences'], 'installed intake differs')
    return F.create_block(geometry=state.geometry, block=state.block, slots=rows,
        router_balancing=provider.read_router(state.block), publication_lineage=intake['publication_lineage'],
        consumed_vector=intake['consumed_sequences'], bookkeeping_vector=intake['evidence_watermarks'],
        state_type=BlockInstallState)


@dataclass(frozen=True, init=False)
class InstalledState:
    """Local integrity evidence over bytes actually re-exported after installation."""

    prepared: object
    identity: object
    head_sha256: bytes
    class_id: str
    package_digest: bytes
    seal_sha256: bytes
    run_object_sha256: bytes
    time_unix_ms: int

    def __init__(self, provider, state, *, head_bytes, expected_head_sha256,
                 expected_digest, expected_rank_digests, verified, class_id,
                 current, clock):
        from mesh.runtime.fleet_handoff import FleetHandoffProvider
        from mesh.runtime.fleet_formats.consumer import ReceiverSchema
        from mesh.runtime.promotion_adoption import HEAD_RECORD

        require(type(provider) is FleetHandoffProvider and type(verified) is VerifiedInputs,
                'production handoff provider and verified inputs required')
        require(callable(current) and callable(clock), 'current authority and clock readers required')
        require(class_id in verified.pins.classes, 'installed class differs')
        pins, source = current()
        verified.recheck(current_pins=pins, source_sha256=source, now_ms=clock())
        require(cbor.encode(provider.run) == cbor.encode(verified.run), 'installed provider run differs')
        require(type(head_bytes) is bytes and ids.sha256(head_bytes) == expected_head_sha256,
                'current accepted head differs')
        require(provider.geometry.rank_count == 1, 'one-rank installed producer required')
        loaded = provider.preflight(state, head_bytes=head_bytes, expected_digest=expected_digest,
                                   expected_rank_digests=expected_rank_digests)
        slots = provider.geometry.rank_slices((state.block,))[0]
        # Recheck after preflight, immediately before the first mutation.
        pins, source = current()
        verified.recheck(current_pins=pins, source_sha256=source, now_ms=clock())
        # The installer owns tainting failures after mutation begins. Its own
        # preflight can still refuse without changing the resident owner.
        actual_rank = provider.install_slice(loaded, slots)
        try:
            require(actual_rank == expected_rank_digests[0], 'installed rank digest differs')
            actual = _readback(provider, loaded)
            require(actual.to_bytes() == loaded.to_bytes() and actual.rank_digests() == tuple(expected_rank_digests),
                    'complete installed readback differs')
            head = HEAD_RECORD.decode(head_bytes)
            lineage = cbor.encode(dict(**provider.binding, block=state.block,
                head_digest=ids.sha256(head_bytes), term=head['term'], fold_seq=head['fold_seq']))
            block_slots = {(l, e) for b, l, e in state.geometry.slots if b == state.block}
            specs = {k: v for k, v in provider.specs.items() if k[:2] in block_slots or k[:2] == (None, None)}
            receiver = ReceiverSchema(provider.geometry, state.block,
                {s: provider.templates[s] for s in block_slots}, provider.router_template, specs, specs)
            prepared = prepare_install(actual, receiver=receiver, expected_digest=expected_digest,
                expected_lineage=lineage, consumed_vector_cid=head['consumed_vector_cid'],
                expected_bookkeeping_vector=cbor.encode(head['consumed_vector']))
            identity = complete_state_identity(prepared)
            require(tuple(n for n, _ in identity.components) == F.COMPONENTS, 'all twelve installed components required')
            now = clock()
            pins, source = current()
            verified.recheck(current_pins=pins, source_sha256=source, now_ms=now)
        except BaseException:
            # Match the participant's node-abort rule. A failed readback must
            # quarantine resident aliases; the runner never retries a mutation.
            provider.coordinator._ownership_tainted = True
            provider._prepared.clear()
            raise
        for name, value in dict(prepared=prepared, identity=identity, head_sha256=expected_head_sha256,
                class_id=class_id, package_digest=dict(verified.pins.packages)[class_id],
                seal_sha256=verified.pins.seal_sha256, run_object_sha256=verified.pins.run_object_sha256,
                time_unix_ms=now).items():
            object.__setattr__(self, name, value)

    def check(self, verified, *, now_ms):
        verified.check_receipt(class_id=self.class_id, package_digest=self.package_digest,
            seal_sha256=self.seal_sha256, run_object_sha256=self.run_object_sha256,
            time_unix_ms=self.time_unix_ms, now_ms=now_ms)
        require(complete_state_identity(self.prepared) == self.identity, 'installed receipt state changed')

    def public(self):
        return dict(components={name: value.hex() for name, value in self.identity.components},
            owner_state_digest=self.identity.owner_state.hex(), moments_digest=self.identity.moments.hex(),
            router_digest=self.identity.router.hex(), intake_digest=self.identity.intake.hex(),
            rank_digests=[value.hex() for value in self.identity.ranks], class_id=self.class_id,
            package_sha256=self.package_digest.hex(), head_sha256=self.head_sha256.hex(),
            time_unix_ms=self.time_unix_ms, hardware_pass=False, authorizes_exact_state=False)
