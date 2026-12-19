"""Exact raw storage, canonical state preflight, and streamed native readback.

No tensor conversion through Python float, no accelerator imports, no READY
or owner authorization. Owners retain cut, fence and all-rank proof checks.
"""
from dataclasses import dataclass
import hashlib

from mesh.runtime.fleet_formats import prepare_install
from mesh.runtime.fleet_formats.adapters import create_block, COMPONENTS
from mesh.runtime.fleet_formats.consumer import PreparedInstall
from mesh.runtime.fleet_formats.tensors import TensorSpec, capture, pack, require
from mesh.wire import ids

from .mlx_native.checkpoint import Record, install_prepared
from .mlx_native.state import LearnerState


def raw_view(spec, storage, *, byteorder, layout):
    require(type(spec) is TensorSpec, 'pinned tensor axes/dtype required')
    return capture(spec, storage, byteorder=byteorder, layout=layout, raw_byte_view=True)


def capture_state(state, schema):
    """CPU/byte state boundary; includes optimizer/RNG/router/intake/lineage."""
    require(type(state) is LearnerState, 'complete learner state required')
    state.validate(schema)
    return state.to_bytes(schema)


def install_state(raw, *, schema, expected_digest):
    """Pure preflight, before any caller changes its resident state."""
    candidate = LearnerState.from_bytes(raw, schema, expected_digest=expected_digest)
    require(capture_state(candidate, schema) == raw, 'complete byte readback differs')
    return candidate


def capture_block(*, geometry, block, slots, router_balancing, publication_lineage,
                  consumed_vector, bookkeeping_vector, state_type):
    require(type(bookkeeping_vector) is bytes and bookkeeping_vector == consumed_vector,
            'independent native intake snapshot differs')
    return create_block(geometry=geometry, block=block, slots=slots,
        router_balancing=router_balancing, publication_lineage=publication_lineage,
        consumed_vector=consumed_vector, bookkeeping_vector=bookkeeping_vector, state_type=state_type)


def prepare_state(state, **pins):
    return prepare_install(state, **pins)


def compose_install(prepared, **mapping):
    require(type(prepared) is PreparedInstall, 'typed full-component preflight required')
    return install_prepared(prepared, **mapping)


def numerical_capture(expert, *, expected_identity, expected_checksum, metadata, codec_name,
                      rank, width, hidden, error_feedback=None):
    """Current FHE encoder/sent decoder, original factor rows and canonical pair8.

    Returns unsigned numerical input plus the encoder's proposed EF. Only the
    supervisor signs real work and its durable settlement journal may debit EF.
    Explicit dimensions let CPU vectors exercise the identical byte boundary.
    """
    from .mlx_native.codec import CanonicalExpert, encode, factor_row, pair8_bytes
    from mesh.runtime.federated_relora_state import federated_expert_state_checksum
    from mesh.runtime.fleet_owner import NumericalCapture, evidence_sent
    import torch
    require(type(expert) is CanonicalExpert and expert.identity == expected_identity and
            expert.checksum == expected_checksum, 'numerical capture authority differs')
    require((metadata['run_id'], metadata['key'].layer_index, metadata['key'].expert_id,
             metadata['base_version'], metadata['base_checksum']) ==
            (expert.identity.run_id, expert.identity.layer, expert.identity.expert,
             expert.identity.base_version, expert.checksum), 'numerical FHE provenance differs')
    require(type(metadata['snapshot_sequence']) is int and metadata['snapshot_sequence'] > 0,
            'positive contribution sequence required')
    codes = b''
    for name, shape in (('up', (hidden, width)), ('down', (width, hidden))):
        value = expert.codes[name]
        require(value.dtype == 'int8' and value.shape == shape and
                pair8_bytes(value.data) == expert.pair8[name], 'noncanonical captured base/axes')
        codes += value.data
    require(expert.scales.dtype == expert.carry.dtype == 'float32' and expert.scales.shape == (2,),
            'canonical FRS2 FP32 scales/carry required; FRS3 execution remains unbound')
    checksum = federated_expert_state_checksum(torch.frombuffer(bytearray(codes), dtype=torch.int8),
        torch.frombuffer(bytearray(expert.scales.data), dtype=torch.float32),
        torch.frombuffer(bytearray(expert.carry.data), dtype=torch.float32) if expert.carry.data else torch.empty(0),
        scale_version=expert.identity.scale_version)
    require(checksum == expected_checksum, 'captured base/scales/carry FRS checksum differs')
    row = factor_row(expert.factors, rank=rank, width=width, hidden=hidden).reshape(1, -1)
    spec = TensorSpec('factor_rows', str(row.dtype).removeprefix('torch.'), tuple(row.shape), ('expert', 'factor'))
    factors = raw_view(spec, row.view(torch.uint8).numpy(), byteorder='little', layout='C')
    encoded = encode(expert.factors, metadata=metadata, codec=codec_name, error_feedback=error_feedback,
                     rank=rank, width=width, hidden=hidden)
    payload = encoded.artifact.to_bytes()
    captured = NumericalCapture(payload, factors, evidence_sent(payload), pair8_bytes(codes),
        expert.identity.base_version, expert.identity.scale_version, expert.checksum,
        metadata['snapshot_sequence'], expert.identity.layer, expert.identity.expert)
    return captured, encoded.next_error_feedback


@dataclass(frozen=True)
class CheckpointReceipt:
    root: bytes
    records: int
    payload_bytes: int
    authority: bytes


@dataclass(frozen=True)
class RecoveryCheckpointReceipt:
    """Unreconciled archive; deliberately distinct from normal state receipts."""
    checkpoint: CheckpointReceipt
    batch_id: int
    fault: str
    batch_digest: bytes
    counters: dict
    bookkeeping_digest: bytes


def stream_checkpoint(session, sink):
    """Bounded live device capture; sink owns storage and must bound it too."""
    require(callable(sink), 'checkpoint sink required')
    digest, seen, count, size = hashlib.sha256(), set(), 0, 0
    for record in session.checkpoint_records():
        require(type(record) is Record and record.name not in seen, 'duplicate checkpoint record')
        require(type(record.payload) is bytes, 'immutable checkpoint payload required')
        seen.add(record.name)
        require(count > 0 or record.name == 'header', 'checkpoint header must be first')
        # Tensor records are at most 4MiB plus typed grammar; header contains
        # the complete frozen namespace/warm metadata and is independently bounded.
        require(len(record.payload) <= (16 << 20 if count == 0 else (4 << 20) + 4096),
                'checkpoint record exceeds bounded storage')
        sink(record)
        digest.update(pack((record.name, len(record.payload), ids.sha256(record.payload))))
        count, size = count + 1, size + len(record.payload)
    require(count > 1 and set(session.warm) == set(COMPONENTS), 'complete native checkpoint missing')
    return CheckpointReceipt(digest.digest(), count, size, session.authority)


def restore_checkpoint(candidate, records, *, expected_root, allow_updated_experts=False):
    """Stage on a separate candidate, then recapture actual device bytes.

    No old live session is touched. The host swaps only after this succeeds.
    A local archive/root alone cannot authorize a handoff or produce READY.
    """
    require(type(expected_root) is bytes and len(expected_root) == 32, 'accepted checkpoint root required')
    iterator = iter(records)
    first = next(iterator, None)
    require(type(first) is Record and first.name == 'header', 'checkpoint header missing')
    from mesh.runtime.fleet_formats.tensors import unpack
    header = unpack(first.payload)
    if not allow_updated_experts:
        require(header['warm'] == candidate.warm and header['counters'] == candidate.counters,
                'checkpoint warm/counters differ from independent accepted export')
    from itertools import chain
    restore_kwargs = {'expected_root': expected_root}
    if allow_updated_experts:
        restore_kwargs['allow_updated_experts'] = True
    require(
        candidate.restore_records(
            chain((first,), iterator),
            **restore_kwargs,
        ) == expected_root,
        'native install root differs',
    )
    receipt = stream_checkpoint(candidate, lambda _: None)
    require(receipt.root == expected_root, 'native complete readback differs')
    return receipt
