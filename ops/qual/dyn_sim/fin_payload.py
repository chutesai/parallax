"""AT-35 trunk/EVL/mailbox payload measurement (audit T08).

    python -m ops.qual.dyn_sim.fin_payload --nodes 4 --streaming \\
        --shape fine3_f7168_k10 --out FRESH

Size metadata comes from device-free TensorSpec layouts and the production
pair8/ternary24 codec. The full replica is never allocated. Live upload,
receipt and fetch mounts are required before any byte is counted as sent,
received or acknowledged. Full-shape traffic stays gate-only under HEAVY.
An unsigned sample is not an AT-35 pass and not a bandwidth seal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
import types
from dataclasses import dataclass
from pathlib import Path

from ops.qual.dyn_drills.support import HEAVY

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('OMP_NUM_THREADS', '1')

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_CONFIG = 2
EXIT_INCOMPLETE = 3

RETAIN_CAP = 5 * 1024 ** 3
MAX_OUTSTANDING = 2
SAMPLE_CODES = 64
SAMPLE_ROW = 512
WINDOW_CODES = 524288
COMMAND = (
    'python -m ops.qual.dyn_sim.fin_payload --nodes 4 --streaming '
    '--shape fine3_f7168_k10 --out FRESH'
)
FREEZE = {
    'shape_id': 'fine3_f7168_k10',
    'tokenizer_id': 'o200k-d1',
    'sequence_length': 4096,
    'd_model': 2048,
    'vocab_size': 201216,
    'adapter_rank': 32,
    'n_routed_experts': 96,
    'num_experts_per_tok': 10,
    'moe_intermediate_size': 7168,
    'moe_latent_dim': 2048,
    'shared_expert_intermediate_size': 4096,
    'moe_layers': 22,
    'eda_layers': 12,
    'swa_layers': 6,
    'msa_layers': 4,
    'pattern': 'WEREREREWE*EREREWERERE*EREWERERE*EREWE*EREWE',
}
SOURCE_FILES = (
    'ops/qual/dyn_sim/fin_payload.py',
    'mesh/backends/mlx_m5/frozen.py',
    'mesh/backends/mlx_m5/frozen_config.json',
    'mesh/runtime/compression/ternary24_wire.py',
    'mesh/runtime/fleet_owner.py',
    'mesh/runtime/fleet_formats/adapters.py',
    'mesh/runtime/fleet_formats/tensors.py',
    'mesh/runtime/backbone/dyn_handlers/publication.py',
    'mesh/runtime/trunk_client.py',
    'mesh/runtime/federated_relora_evidence.py',
)
PACKAGE_FILES = ('pyproject.toml',)


class ConfigError(ValueError):
    pass


class LayoutError(RuntimeError):
    pass


class CodecContractError(RuntimeError):
    pass


class RoundtripError(RuntimeError):
    pass


class CapExceeded(RuntimeError):
    def __init__(self, retained, incoming, cap):
        super().__init__(f'retained {retained}+{incoming} exceeds cap {cap}')
        self.retained = retained
        self.incoming = incoming
        self.cap = cap


class AccountingError(RuntimeError):
    pass


@dataclass(frozen=True)
class Config:
    nodes: int
    streaming: bool
    shape: str
    out: Path


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha256_files(paths):
    digest = hashlib.sha256()
    root = repo_root()
    for rel in paths:
        data = (root / rel).read_bytes()
        digest.update(rel.encode())
        digest.update(len(data).to_bytes(8, 'big'))
        digest.update(data)
    return digest.hexdigest()


def source_sha256() -> str:
    return _sha256_files(SOURCE_FILES)


def package_sha256() -> str:
    return _sha256_files(PACKAGE_FILES)


def git_head():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=repo_root(), text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def rss_peak() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == 'darwin' else rss * 1024


def tree_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for item in path.rglob('*'):
        if item.is_symlink():
            raise ConfigError(f'refusing to measure symlink {item}')
        if item.is_file():
            total += item.stat().st_size
    return total


def pair8_contract(numel: int) -> int:
    """Length asserted by the production pair8 adapter, not a separate codec."""
    if type(numel) is not int or numel < 0 or numel % 8:
        raise CodecContractError('pair8 numel must be a multiple of 8')
    return (numel // 8 * 9 + 7) // 8


def pair_sparse_codes(groups: int) -> bytes:
    if type(groups) is not int or groups < 1:
        raise CodecContractError('pair8 sample needs at least one group')
    return bytes((1, 255, 0, 0, 0, 0, 0, 0)) * groups


def measure_pair8_contract():
    """Call the production codec on one group and two groups.

    One packed group is not a linear unit: bit packing shares a trailing
    byte. Full lengths use the codec's own contract after it matches both
    calls. They are not ``len(one_group) * groups``.
    """
    from mesh.runtime.fleet_formats.adapters import pack_pair8, unpack_pair8
    from mesh.runtime.fleet_owner import pair8_pack, pair8_unpack

    one = pair_sparse_codes(1)
    two = pair_sparse_codes(2)
    packed_one = pack_pair8(one, pack=pair8_pack)
    packed_two = pack_pair8(two, pack=pair8_pack)
    if unpack_pair8(packed_one, len(one), pack=pair8_pack, unpack=pair8_unpack) != one:
        raise RoundtripError('pair8 one-group roundtrip')
    if unpack_pair8(packed_two, len(two), pack=pair8_pack, unpack=pair8_unpack) != two:
        raise RoundtripError('pair8 two-group roundtrip')
    if len(packed_one) != pair8_contract(len(one)) or len(packed_two) != pair8_contract(len(two)):
        raise CodecContractError('pair8 codec length disagrees with its contract')
    if len(packed_two) == 2 * len(packed_one):
        raise CodecContractError('pair8 group padding is linear; refusing a per-group formula')
    return {
        'codec': 't24pair',
        'symbol': 'mesh.runtime.fleet_owner.pair8_pack',
        'one_group_codes': len(one),
        'one_group_packed': len(packed_one),
        'two_group_codes': len(two),
        'two_group_packed': len(packed_two),
        'linear_extrapolation_rejected': True,
        'packed_one_sha256': hashlib.sha256(packed_one).hexdigest(),
        'roundtrip_sha256': hashlib.sha256(one).hexdigest(),
    }


def layout_inventory():
    """Exact layout sizes. This constructs descriptors, not parameter storage."""
    from mesh.backends.mlx_m5.frozen import config, parameter_specs
    from mesh.runtime.fleet_formats.tensors import ITEMSIZE, TensorLayout

    cfg = config()
    pattern = cfg['hybrid_override_pattern']
    counts = {kind: pattern.count(kind) for kind in ('E', 'R', 'W', '*')}
    expected = {
        'd_model': FREEZE['d_model'],
        'vocab_size': FREEZE['vocab_size'],
        'adapter_rank': FREEZE['adapter_rank'],
        'n_routed_experts': FREEZE['n_routed_experts'],
        'num_experts_per_tok': FREEZE['num_experts_per_tok'],
        'moe_intermediate_size': FREEZE['moe_intermediate_size'],
        'moe_latent_dim': FREEZE['moe_latent_dim'],
        'shared_expert_intermediate_size': FREEZE['shared_expert_intermediate_size'],
    }
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise LayoutError('frozen config disagrees with TARGET_FREEZE weight fields')
    if pattern != FREEZE['pattern'] or counts != {
            'E': FREEZE['moe_layers'], 'R': FREEZE['eda_layers'],
            'W': FREEZE['swa_layers'], '*': FREEZE['msa_layers']}:
        raise LayoutError('frozen pattern disagrees with TARGET_FREEZE')
    specs = parameter_specs(cfg)
    rows = []
    for name, spec in specs.items():
        layout = TensorLayout(spec.dtype, spec.shape)
        nbytes = math.prod(layout.shape) * ITEMSIZE[layout.dtype]
        rows.append({
            'name': name, 'dtype': layout.dtype, 'shape': list(layout.shape),
            'axes': list(spec.axes), 'nbytes': nbytes,
        })
    rows.sort(key=lambda row: row['name'])
    rank = cfg['adapter_rank']
    width = cfg['moe_latent_dim']
    hidden = cfg['moe_intermediate_size']
    experts = cfg['n_routed_experts']
    factor_shapes = ((rank, width), (hidden, rank), (rank, hidden), (width, rank))
    for shape in factor_shapes:
        TensorLayout('float32', shape)
    per_expert = sum(math.prod(shape) for shape in factor_shapes)
    if per_expert != 2 * rank * (width + hidden):
        raise LayoutError('factor-row numel disagrees with split_factor_row')
    factor_names = (
        'experts.up_A', 'experts.up_B', 'experts.dn_A', 'experts.dn_B')
    factor_rows = [row for row in rows if row['name'].endswith(factor_names)]
    factor_bytes = sum(row['nbytes'] for row in factor_rows)
    expected_factor_bytes = counts['E'] * experts * per_expert * ITEMSIZE['float32']
    if factor_bytes != expected_factor_bytes or len(factor_rows) != counts['E'] * 4:
        raise LayoutError('parameter_specs factor bytes disagree with per-expert layout')
    up = TensorLayout('int8', (hidden, width))
    down = TensorLayout('int8', (width, hidden))
    codes_per_expert = math.prod(up.shape) + math.prod(down.shape)
    if codes_per_expert % 8:
        raise LayoutError('ternary code numel is not pair8 aligned')
    code_numel = counts['E'] * experts * codes_per_expert
    masters = sum(row['nbytes'] for row in rows)
    token_ids = TensorLayout('int64', (FREEZE['sequence_length'],))
    one_sequence = math.prod(token_ids.shape) * ITEMSIZE[token_ids.dtype]
    blob = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    return {
        'shape_id': FREEZE['shape_id'],
        'tokenizer_id': FREEZE['tokenizer_id'],
        'launch_sequence_length': FREEZE['sequence_length'],
        'config_max_seq_len': cfg.get('max_seq_len'),
        'pattern': pattern,
        'layer_counts': {'moe': counts['E'], 'eda': counts['R'], 'swa': counts['W'], 'msa': counts['*']},
        'tensor_count': len(rows),
        'masters_nbytes': masters,
        'factor_row_numel': per_expert,
        'factor_row_fp32_bytes': per_expert * ITEMSIZE['float32'],
        'factor_replica_fp32_bytes': expected_factor_bytes,
        'ternary_code_numel': code_numel,
        'ternary_int8_bytes': code_numel,
        'ternary_pair8_bytes': pair8_contract(code_numel),
        'ternary_bf16_view_bytes': code_numel * ITEMSIZE['bfloat16'],
        'one_sequence_int64_bytes': one_sequence,
        'inventory_sha256': hashlib.sha256(blob).hexdigest(),
        'tensors': rows,
        'method': 'TensorLayout nbytes plus production pair8 contract checked on real codec output',
        'allocated_full_model': False,
    }


class Ledger:
    """Count each (plane, seq) once. Distinct bytes and wire bytes stay apart.

    Throughput is acknowledged unique payload from a receipt arm. Canonical
    encoder output, repeated identical windows, and duplicate event deliveries
    are not throughput.
    """

    def __init__(self, cap=RETAIN_CAP, max_outstanding=MAX_OUTSTANDING):
        if type(cap) is not int or cap < 1 or cap > RETAIN_CAP:
            raise ConfigError('cap must be a positive int at most 5 GiB')
        if type(max_outstanding) is not int or not 1 <= max_outstanding <= MAX_OUTSTANDING:
            raise ConfigError('outstanding bound must be 1 or 2')
        self.cap = cap
        self.max_outstanding = max_outstanding
        self.retained = 0
        self.peak_retained = 0
        self.outstanding = 0
        self.peak_outstanding = 0
        self.held = {}
        self.seen = set()
        self.content = {}
        self.unique_data = 0
        self.compressed = 0
        self.payload = 0
        self.protocol = 0
        self.control = 0
        self.wire = 0
        self.repeated_content = 0
        self.duplicate_events = 0
        self.duplicate_wire = 0
        self.sent = 0
        self.received = 0
        self.retry = 0
        self.acknowledged = 0
        self.receipt_overhead = 0
        self.repair_overhead = 0
        self.prepared_not_sent = 0
        self.canonical_produced = 0
        self.canonical_decoded = 0

    def hold(self, plane, seq, digest, n):
        if type(n) is not int or n < 0:
            raise AccountingError('byte count must be a nonnegative int')
        ident = (plane, seq)
        if ident in self.seen:
            self.duplicate_events += 1
            self.duplicate_wire += n
            return 'duplicate-event'
        if self.outstanding >= self.max_outstanding:
            raise CapExceeded(self.retained, n, self.cap)
        if self.retained + n > self.cap:
            raise CapExceeded(self.retained, n, self.cap)
        self.seen.add(ident)
        self.held[ident] = n
        self.retained += n
        self.outstanding += 1
        self.peak_retained = max(self.peak_retained, self.retained)
        self.peak_outstanding = max(self.peak_outstanding, self.outstanding)
        if digest in self.content:
            if self.content[digest] != n:
                raise AccountingError('same digest has a different length')
            self.repeated_content += n
            return 'repeated-content'
        self.content[digest] = n
        return 'unique'

    def release(self, plane, seq):
        ident = (plane, seq)
        n = self.held.pop(ident, None)
        if n is None:
            raise AccountingError('release of a buffer that is not held')
        self.retained -= n
        self.outstanding -= 1

    def note(self, **parts):
        for key, value in parts.items():
            if type(value) is not int or value < 0:
                raise AccountingError(f'{key} must be a nonnegative int')
            if not hasattr(self, key):
                raise AccountingError(f'unknown account {key}')
            setattr(self, key, getattr(self, key) + value)

    @property
    def throughput(self):
        return self.acknowledged

    def snapshot(self):
        if self.throughput != self.acknowledged:
            raise AccountingError('throughput diverged from acknowledged bytes')
        if self.retained < 0 or self.outstanding < 0:
            raise AccountingError('negative retention')
        return {
            'cap_bytes': self.cap,
            'peak_retained_bytes': self.peak_retained,
            'peak_outstanding': self.peak_outstanding,
            'unique_data_bytes': self.unique_data,
            'compressed_bytes': self.compressed,
            'payload_bytes': self.payload,
            'protocol_overhead_bytes': self.protocol,
            'control_bytes': self.control,
            'wire_bytes': self.wire,
            'repeated_content_bytes': self.repeated_content,
            'duplicate_events': self.duplicate_events,
            'duplicate_wire_bytes': self.duplicate_wire,
            'sent_bytes': self.sent,
            'received_bytes': self.received,
            'retry_bytes': self.retry,
            'acknowledged_bytes': self.acknowledged,
            'receipt_overhead_bytes': self.receipt_overhead,
            'repair_overhead_bytes': self.repair_overhead,
            'prepared_not_sent_bytes': self.prepared_not_sent,
            'canonical_produced_bytes': self.canonical_produced,
            'canonical_decoded_bytes': self.canonical_decoded,
            'throughput_bytes': self.throughput,
        }


def _sample_identity():
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
    from mesh.wire import ids

    seed = hashlib.sha256(b'fin/payload cpu sample identity; not production').digest()
    pub = Ed25519PrivateKey.from_private_bytes(seed).public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw)
    binding = {
        'run_genesis_id': 'ab' * 16,
        'run_id': 'cd' * 16,
        'lineage_id': 'ef' * 16,
    }
    return seed, pub, binding, ids.participant_id(pub)


def canonical_trunk(payload, *, seed, pub, binding, participant_id, ledger):
    from mesh.runtime.fleet_formats.adapters import Contribution
    from mesh.runtime.fleet_owner import evidence_norm
    from mesh.runtime.trunk_client import _EF_CONTRIBUTION
    from mesh.wire import cbor, envelope, ids

    digest = hashlib.sha256(payload).digest()
    kind = ledger.hold('trunk', 1, digest, len(payload))
    try:
        body = {
            'v': 1, **binding, 'frag': 0, 'version': 1, 'base_version': 0,
            'grant_id': 'payload-cpu-sample', 'participant_id': participant_id,
            'incarnation': 1, 'sequence': 1, 'actual_tokens': SAMPLE_ROW,
            'staleness': 0, 'rng_context': b'payload-cpu-sample',
            'norm': cbor.f64be(evidence_norm(payload)),
            'payload_cid': ids.cid(payload), 'payload_digest': digest,
        }
        raw = _EF_CONTRIBUTION.encode(body)
        contribution = Contribution.from_bytes(raw, payload, schema=_EF_CONTRIBUTION)
        if contribution.payload_cid != ids.cid(payload):
            raise RoundtripError('trunk CID changed')
        packet = envelope.sign('trunk-contribution', body, seed)
        verified = envelope.verify('trunk-contribution', packet, pub)
        if _EF_CONTRIBUTION.encode(verified.body) != raw:
            raise RoundtripError('trunk signed body mismatch')
        ledger.note(
            payload=len(payload), protocol=len(packet),
            canonical_produced=len(packet), canonical_decoded=len(payload))
        return {
            'kind': kind,
            'payload_sha256': digest.hex(),
            'body_sha256': hashlib.sha256(raw).hexdigest(),
            'packet_sha256': hashlib.sha256(packet).hexdigest(),
            'payload_bytes': len(payload),
            'body_bytes': len(raw),
            'packet_bytes': len(packet),
            'acknowledged_bytes': 0,
            'body': body,
            'packet': packet,
        }
    finally:
        ledger.release('trunk', 1)


def canonical_evl(model, *, seed, pub, binding, ledger):
    from mesh.runtime.backbone.dyn_handlers.publication import decode_frame, encode_frame, encode_payload
    from mesh.wire import cbor, ids

    payload = encode_payload(
        model, [], [{'stream_id': 'payload-sample', 'seq': 1}],
        [{'stream_id': 'payload-sample', 'seq': 1}],
        {'clock_seq': 1, 'served': 1})
    digest = hashlib.sha256(payload).digest()
    kind = ledger.hold('evl', 1, digest, len(payload))
    try:
        frame = encode_frame(
            binding, block=0, term=1, fold_seq=1, payload=payload,
            prev_chain_hash=bytes(32), seed=seed)
        header, decoded = decode_frame(frame, pub)
        if decoded != payload or header['payload_digest'] != ids.sha256(payload):
            raise RoundtripError('EVL payload hash mismatch')
        if cbor.decode(decoded)['model'] != model:
            raise RoundtripError('EVL model bytes mismatch')
        overhead = len(frame) - len(payload)
        ledger.note(
            payload=len(payload), protocol=overhead,
            canonical_produced=len(frame), canonical_decoded=len(decoded))
        return {
            'kind': kind,
            'model_sha256': hashlib.sha256(model).hexdigest(),
            'payload_sha256': digest.hex(),
            'frame_sha256': hashlib.sha256(frame).hexdigest(),
            'model_bytes': len(model),
            'payload_bytes': len(payload),
            'frame_bytes': len(frame),
            'protocol_overhead_bytes': overhead,
            'acknowledged_bytes': 0,
        }
    finally:
        ledger.release('evl', 1)


def canonical_mailbox(payload, *, seed, pub, binding, participant_id, ledger):
    from mesh.runtime.backbone.dyn_handlers.publication import (
        MAIL_ROW, MAIL_SIGNED, mailbox_payload_cap)
    from mesh.wire import envelope, ids
    from mesh.wire.status import DynError, DynStatus as D

    cid = ids.cid(payload)
    body = {
        'v': 1, **binding, 'stream_id': 'payload-sample', 'seq': 1,
        'producer_pid': participant_id, 'producer_inc': 1, 'block': 0,
        'payload_cid': cid,
    }
    signed = envelope.sign('mailbox-row', MAIL_SIGNED.encode(body), seed)
    verified = MAIL_SIGNED.validate(envelope.verify('mailbox-row', signed, pub).body)
    if verified['payload_cid'] != cid:
        raise RoundtripError('mailbox CID mismatch')
    row = dict(verified, producer_sig=signed)
    raw = MAIL_ROW.encode(row)
    cap = mailbox_payload_cap(row)
    if len(payload) > cap:
        raise DynError(D.RECORD_REJECTED, 'mailbox payload exceeds one poll page')
    digest = hashlib.sha256(payload).digest()
    kind = ledger.hold('mailbox', 1, digest, len(payload))
    try:
        ledger.note(
            payload=len(payload), protocol=len(raw),
            canonical_produced=len(raw), canonical_decoded=len(payload))
        return {
            'kind': kind,
            'payload_sha256': digest.hex(),
            'row_sha256': hashlib.sha256(raw).hexdigest(),
            'payload_bytes': len(payload),
            'row_bytes': len(raw),
            'signature_bytes': len(signed),
            'poll_page_cap': cap,
            'acknowledged_bytes': 0,
            'receipt': None,
        }
    finally:
        ledger.release('mailbox', 1)


def refuse_wrong_digest(payload, *, seed, pub, binding, participant_id):
    """Production decoders must reject a mutated bulk payload before any ACK."""
    from mesh.control import schema as S
    from mesh.runtime.backbone.dyn_handlers.publication import (
        MAIL_SIGNED, PublicationService, decode_frame, encode_frame, encode_payload)
    from tests.dyn.a2.fixtures import run_object_body
    from mesh.runtime.fleet_formats.adapters import Contribution
    from mesh.runtime.trunk_client import _EF_CONTRIBUTION
    from mesh.wire import cbor, envelope, ids
    from mesh.wire.status import DynError, DynStatus as D

    body = {
        'v': 1, **binding, 'frag': 0, 'version': 1, 'base_version': 0,
        'grant_id': 'payload-cpu-sample', 'participant_id': participant_id,
        'incarnation': 1, 'sequence': 1, 'actual_tokens': 1, 'staleness': 0,
        'rng_context': b'payload-cpu-sample', 'norm': cbor.f64be(1.0),
        'payload_cid': ids.cid(payload), 'payload_digest': hashlib.sha256(payload).digest(),
    }
    raw = _EF_CONTRIBUTION.encode(body)
    mutated = payload + b'\x00' if not payload.endswith(b'\x00') else payload[:-1] + b'\x01'
    try:
        Contribution.from_bytes(raw, mutated, schema=_EF_CONTRIBUTION)
    except DynError as exc:
        trunk = exc.status == D.REFUSED_DIGEST
    else:
        trunk = False
    evl_payload = encode_payload(
        payload, [], [{'stream_id': 'payload-sample', 'seq': 1}],
        [{'stream_id': 'payload-sample', 'seq': 1}], {'clock_seq': 1, 'served': 1})
    frame = encode_frame(
        binding, block=0, term=1, fold_seq=1, payload=evl_payload,
        prev_chain_hash=bytes(32), seed=seed)
    bad_frame = frame[:-1] + bytes([frame[-1] ^ 1])
    try:
        decode_frame(bad_frame, pub)
    except DynError as exc:
        evl = exc.status == D.REFUSED_DIGEST
    else:
        evl = False
    mail = {
        'v': 1, **binding, 'stream_id': 'payload-sample', 'seq': 1,
        'producer_pid': participant_id, 'producer_inc': 1, 'block': 0,
        'payload_cid': ids.cid(payload),
    }
    signed = envelope.sign('mailbox-row', MAIL_SIGNED.encode(mail), seed)
    service = PublicationService(
        None, None, dict(v=1, **binding),
        S.RUN_OBJECT.validate(run_object_body(
            run_genesis_id=binding['run_genesis_id'], run_id=binding['run_id'],
            lineage_id=binding['lineage_id'])),
        committed_clock=None)
    try:
        service.stage_mailbox(signed, mutated, signer_pubkey=pub)
    except DynError as exc:
        mailbox = exc.status == D.REFUSED_DIGEST
    else:
        mailbox = False
    try:
        service.stage_mailbox(signed, payload, signer_pubkey=pub)
    except DynError as exc:
        if exc.status == D.REFUSED_DIGEST:
            mailbox = False
    except AttributeError:
        pass
    else:
        mailbox = False
    return {'trunk': trunk, 'evl': evl, 'mailbox': mailbox}


def sample_codecs():
    """One production FHE block and one pair8 window. Not the full replica."""
    import torch
    from mesh.runtime.async_expert_state import ExpertStateKey
    from mesh.runtime.federated_relora_evidence import (
        FederatedHeadEvidence, encode_federated_head_evidence)
    from mesh.runtime.fleet_formats.adapters import pack_pair8, unpack_pair8
    from mesh.runtime.fleet_owner import pair8_pack, pair8_unpack

    torch.set_num_threads(1)
    row = torch.ones(SAMPLE_ROW, dtype=torch.float32)
    common = dict(
        run_id='payload-cpu-sample', membership_epoch=0, key=ExpertStateKey(0, 0),
        composer_id=0, base_version=0, snapshot_sequence=1, source_step=1,
        assignment_count=1, total_assignment_count=1, source_wall_ms=1, rotation_seed=1)
    bf16 = encode_federated_head_evidence(
        row, codec='bf16', block_size=1, error_feedback=None, **common)
    hq4 = encode_federated_head_evidence(
        row, codec='hq4', block_size=SAMPLE_ROW, error_feedback=None, **common)
    hq4_bytes = hq4.artifact.to_bytes()
    if FederatedHeadEvidence.from_bytes(hq4_bytes).to_bytes() != hq4_bytes:
        raise RoundtripError('FHE wire roundtrip')
    codes = pair_sparse_codes(SAMPLE_CODES // 8)
    packed = pack_pair8(codes, pack=pair8_pack)
    if unpack_pair8(packed, len(codes), pack=pair8_pack, unpack=pair8_unpack) != codes:
        raise RoundtripError('sample pair8 roundtrip')
    if len(packed) != pair8_contract(len(codes)):
        raise CodecContractError('sample pair8 length')
    return {
        'fp32_bytes': SAMPLE_ROW * 4,
        'bf16_wire_bytes': bf16.artifact.wire_bytes,
        'hq4_wire_bytes': hq4.artifact.wire_bytes,
        'hq4_payload': hq4_bytes,
        'pair8_codes': codes,
        'pair8_packed': packed,
        'hq4_sha256': hashlib.sha256(hq4_bytes).hexdigest(),
        'pair8_sha256': hashlib.sha256(packed).hexdigest(),
        'full_shape': False,
    }


def prepare_upload(body, *, seed, binding):
    """Production Put normalizer only. send() needs a mounted relay pool."""
    from mesh.identity.signing import RpcSigner
    from mesh.runtime.fleet_owner import OwnerTransport

    signer = RpcSigner(
        seed, run_genesis_id=binding['run_genesis_id'], run_id=binding['run_id'],
        lineage_id=binding['lineage_id'], incarnation=1, protocol_version=1,
        package_digest=hashlib.sha256(b'fin/payload sample package; not a RunObject').digest())
    pending = OwnerTransport(None, signer).prepare_upload(
        body, binding=binding, deadline=time.monotonic() + 30)
    return {
        'service': pending.service,
        'method': pending.method,
        'auth_bytes': len(pending.auth),
        'preimage_bytes': len(pending.raw),
        'frame_bytes': sum(len(frame) for frame in pending.frames),
        'frame_count': len(pending.frames),
        'sent': False,
        'acknowledged_bytes': 0,
    }


def probe_mounts(binding, pub):
    """Call the production arms with no composed service. OK is a failure."""
    from mesh.runtime.backbone.dyn_handlers.publication import Ack, Deliver, FetchBlob, Poll
    from mesh.wire import cbor, ids
    from mesh.wire.status import DynError

    class _Binding:
        pass

    ctx = types.SimpleNamespace(
        context=types.SimpleNamespace(),
        deadline=time.monotonic() + 30,
        participant_id='12' * 32,
        incarnation=1,
        signer_key=pub,
        package_digest=bytes(32))
    holder = _Binding()
    holder.run_genesis_id = binding['run_genesis_id']
    holder.run_id = binding['run_id']
    holder.lineage_id = binding['lineage_id']
    ctx.binding = holder
    calls = {
        'evl_deliver': (Deliver, {'producer_sig': b'x', 'payload': b'y'}),
        'blob_fetch': (FetchBlob, {'cid': ids.cid(b'')}),
        'mailbox_poll': (Poll, {
            'block': 0, 'term': 1, 'epoch': 1, 'stream_id': 'payload-sample',
            'after': 0, 'limit': 1}),
        'mailbox_ack': (Ack, {
            'block': 0, 'term': 1, 'epoch': 1, 'stream_id': 'payload-sample', 'seq': 1}),
    }
    found = {}
    for name, (fn, body) in calls.items():
        try:
            result = fn(ctx, cbor.encode(body))
        except DynError as exc:
            found[name] = {
                'mounted': False, 'status': exc.status.name,
                'symbol': f'{fn.__module__}.{fn.__name__}',
            }
        else:
            status = getattr(result, 'status', None)
            found[name] = {
                'mounted': getattr(status, 'name', None) == 'OK',
                'status': getattr(status, 'name', str(status)),
                'symbol': f'{fn.__module__}.{fn.__name__}',
            }
    found['owner_upload_send'] = {
        'mounted': False,
        'status': 'UNMOUNTED',
        'symbol': 'mesh.runtime.fleet_owner.OwnerTransport.send',
        'detail': 'no loopback OwnerWire pool; send() is not invoked on a stand-in',
    }
    found['any_mounted'] = any(item['mounted'] for item in found.values() if isinstance(item, dict) and 'mounted' in item)
    return found


def heavy_authorized() -> bool:
    """Read a gate-held lock. This lane never creates or deletes HEAVY.lock."""
    if os.environ.get('FIN_PAYLOAD_HEAVY') != '1':
        return False
    try:
        text = (HEAVY / 'owner').read_text()
    except OSError:
        return False
    return 'payload' in text


def stream_pair8_windows(numel, *, execute, ledger, window_codes=SAMPLE_CODES):
    """Stream production pair8 windows. ``execute`` false does no work."""
    if numel % 8 or window_codes % 8 or window_codes < 8:
        raise CodecContractError('pair8 windows must be group aligned')
    if not execute:
        return {'executed': False, 'windows': 0, 'numel': numel}
    from mesh.runtime.fleet_formats.adapters import pack_pair8, unpack_pair8
    from mesh.runtime.fleet_owner import pair8_pack, pair8_unpack

    windows = 0
    rolling_in = hashlib.sha256()
    rolling_out = hashlib.sha256()
    offset = 0
    while offset < numel:
        count = min(window_codes, numel - offset)
        codes = pair_sparse_codes(count // 8)
        packed = pack_pair8(codes, pack=pair8_pack)
        if len(packed) != pair8_contract(len(codes)):
            raise CodecContractError('window pair8 length')
        if unpack_pair8(packed, len(codes), pack=pair8_pack, unpack=pair8_unpack) != codes:
            raise RoundtripError('window pair8 roundtrip')
        digest = hashlib.sha256(packed).digest()
        kind = ledger.hold('pair8', offset, digest, len(packed))
        try:
            if kind != 'duplicate-event':
                ledger.note(wire=len(packed), canonical_produced=len(packed),
                            canonical_decoded=len(codes))
        finally:
            if kind != 'duplicate-event':
                ledger.release('pair8', offset)
        rolling_in.update(codes)
        rolling_out.update(packed)
        windows += 1
        offset += count
        if ledger.peak_retained > ledger.cap:
            raise CapExceeded(ledger.peak_retained, 0, ledger.cap)
    return {
        'executed': True, 'windows': windows, 'numel': numel,
        'codes_sha256': rolling_in.hexdigest(), 'packed_sha256': rolling_out.hexdigest(),
    }


def mount_ready(mounts) -> bool:
    needed = ('evl_deliver', 'blob_fetch', 'mailbox_poll', 'mailbox_ack', 'owner_upload_send')
    return all(mounts.get(name, {}).get('mounted') is True for name in needed)


def requests(inventory):
    base = 'W8'
    return [
        {
            'id': 'PAYLOAD-FORMATS',
            'owner': 'formats via formatfix, spark, mlx',
            'file': 'mesh/backends/mlx_m5/frozen.py:parameter_specs:27',
            'also': 'mesh/backends/spark_gb10/tuned.py:model_specs:151',
            'rule': 'C19 / TARGET_FREEZE exact dtype, layout, codec and native-adapter bytes',
            'behavior': (
                'Export device-free TensorSpec rows for FP32 masters, one-expert factor row '
                f"({inventory['factor_row_numel']} fp32), ternary int8 "
                f"{inventory['ternary_int8_bytes']} and pair8 {inventory['ternary_pair8_bytes']}, "
                'plus packed native word buffers. Spark must not require a constructed module. '
                'Disagreeing numel fails layout_inventory.'
            ),
            'caller': 'ops.qual.dyn_sim.fin_payload.layout_inventory',
            'negative': 'pt tests/qual/dyn_fin/payload::test_layout_matches_freeze_and_specs',
            'wave': base,
        },
        {
            'id': 'PAYLOAD-OWNER',
            'owner': 'owner via ownerfinish',
            'file': 'mesh/runtime/fleet_owner.py:OwnerTransport.send:524',
            'also': 'mesh/runtime/trunk_client.py:EfSettlementJournal.capture:1453',
            'rule': 'B3.8.1 / A6-10/11 mounted upload, two-copy receipt, fetch and one EF debit',
            'behavior': (
                'Loopback OwnerTransport.send and publication receipt/fetch return acknowledged '
                'byte counts for the same CID. Wrong digest raises REFUSED_DIGEST and changes no '
                'account. A second delivery of the same (plane, seq) adds neither unique nor wire bytes.'
            ),
            'caller': 'ops.qual.dyn_sim.fin_payload',
            'negative': (
                'pt tests/qual/dyn_fin/payload::test_mailbox_wrong_digest_is_production_refused_digest '
                'and test_duplicate_event_does_not_add_wire_or_unique'
            ),
            'wave': base,
        },
        {
            'id': 'PAYLOAD-GATE',
            'owner': 'gate and coordinator',
            'file': 'ops/qual/dyn_sim/fin_payload.py:main:1',
            'rule': 'R-BUDGET signed measured proposal; HEAVY full-shape traffic',
            'behavior': (
                f'Schedule `{COMMAND}` under HEAVY.lock naming payload, with FIN_PAYLOAD_HEAVY=1. '
                'Sign the sample envelope or reject it. Unsigned limits do not qualify AT-35. '
                'No ordinary-lane traffic run.'
            ),
            'caller': 'gate',
            'negative': 'CLI without the lock exits 3 and does not create HEAVY.lock',
            'wave': 'W12',
        },
        {
            'id': 'PAYLOAD-STAGE3',
            'owner': 'stage3sim',
            'file': 'ops/qual/dyn_drills/model.py:ATS:5',
            'also': 'ops/qual/dyn_drills/model.py:COMMON:9',
            'rule': 'AT-35 selector uses production authority, not the fixture lifecycle COMMON',
            'behavior': (
                'Add AT-35 with nodes=4 cpu/sim, shape fine3_f7168_k10, planes trunk/evl/mailbox, '
                'test_authority the upload/receipt/fetch symbols, command the payload CLI. '
                'Do not reuse COMMON or mark fixture success as acceptance.'
            ),
            'caller': 'ops.qual.dyn_drills.model.load_drill',
            'negative': 'fixture-only verdict stays non-PASS until mounted traffic evidence exists',
            'wave': 'W11',
        },
    ]


def selector():
    return {
        'at': 'AT-35',
        'audit_id': 'T08',
        'execution_profile': 'cpu',
        'capacity_class': 'cpu/sim',
        'nodes': 4,
        'accelerators': 0,
        'shape_id': FREEZE['shape_id'],
        'tokenizer_id': FREEZE['tokenizer_id'],
        'sequence_length': FREEZE['sequence_length'],
        'planes': ['trunk', 'evl', 'mailbox'],
        'common': None,
        'rejected_fixture_common': (
            'tests/qual/dyn_drills/test_cases.py::test_real_join_grants_CPU_trainer_seam'),
        'test_authority': [
            'mesh.runtime.fleet_owner.OwnerTransport.prepare_upload',
            'mesh.runtime.fleet_owner.OwnerTransport.send',
            'mesh.runtime.backbone.dyn_handlers.publication.encode_frame',
            'mesh.runtime.backbone.dyn_handlers.publication.FetchBlob',
            'mesh.runtime.backbone.dyn_handlers.publication.Deliver',
            'mesh.runtime.backbone.dyn_handlers.publication.Poll',
            'mesh.runtime.backbone.dyn_handlers.publication.Ack',
        ],
        'command': COMMAND,
        'heavy': True,
        'production_acceptance': False,
    }


def _dump(path: Path, value):
    if value.get('acceptance_pass') is True or value.get('verdict') == 'PASS' or value.get('qualifies_at35') is True:
        raise RuntimeError('refusing to record an AT-35 pass')
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def budget_proposal(measured, provenance, inventory):
    return {
        'id': 'R-BUDGET-payload',
        'scope': 'THIS CPU canonical sample only; no relay send',
        'needs_seal': True,
        'sealed': False,
        'signed': False,
        'qualifies_at35': False,
        'acceptance_pass': False,
        'verdict': 'INCOMPLETE',
        'production_bandwidth_limit': None,
        'reason': 'sent_bytes is 0; a bandwidth number would be an invented seal',
        'layout_not_transmitted': None if inventory is None else {
            'masters_nbytes': inventory['masters_nbytes'],
            'ternary_int8_bytes': inventory['ternary_int8_bytes'],
            'ternary_pair8_bytes': inventory['ternary_pair8_bytes'],
            'factor_replica_fp32_bytes': inventory['factor_replica_fp32_bytes'],
        },
        'observed': {
            'unique_data_bytes': measured['unique_data_bytes'],
            'compressed_bytes': measured['compressed_bytes'],
            'protocol_overhead_bytes': measured['protocol_overhead_bytes'],
            'control_bytes': measured['control_bytes'],
            'payload_bytes': measured['payload_bytes'],
            'prepared_not_sent_bytes': measured['prepared_not_sent_bytes'],
            'peak_retained_bytes': measured['peak_retained_bytes'],
            'peak_outstanding': measured['peak_outstanding'],
            'sent_bytes': measured['sent_bytes'],
            'received_bytes': measured['received_bytes'],
            'acknowledged_bytes': measured['acknowledged_bytes'],
            'retry_bytes': measured['retry_bytes'],
            'throughput_bytes': measured['throughput_bytes'],
            'duration_ns': measured['duration_ns'],
            'peak_rss_bytes': measured['peak_rss_bytes'],
        },
        'proposed_sample_ceiling': {
            'outstanding_chunks': MAX_OUTSTANDING,
            'retained_bytes': measured['peak_retained_bytes'],
            'chunk_codes': SAMPLE_CODES,
            'note': 'ceilings equal the sample observation; not a fleet bandwidth limit',
        },
        'source_sha256': provenance['source_sha256'],
        'package_sha256': provenance['package_sha256'],
        'run_object_sha256': None,
    }


def run(cfg: Config):
    started = time.perf_counter_ns()
    rss_before = rss_peak()
    if cfg.out.exists() or cfg.out.is_symlink():
        raise ConfigError(f'--out must be fresh: {cfg.out}')
    cfg.out.mkdir(parents=False)
    ledger = Ledger()
    reasons = []
    roundtrip_ok = False
    codecs = None
    inventory = None
    mounts = None
    upload = None
    contract = None
    trunk = evl = mailbox = None
    streamed = {'executed': False, 'windows': 0}
    negatives = None
    try:
        inventory = layout_inventory()
        contract = measure_pair8_contract()
        if inventory['ternary_pair8_bytes'] != pair8_contract(inventory['ternary_code_numel']):
            raise CodecContractError('full pair8 length drifted from the checked contract')
        codecs = sample_codecs()
        seed, pub, binding, participant = _sample_identity()
        trunk = canonical_trunk(
            codecs['hq4_payload'], seed=seed, pub=pub, binding=binding,
            participant_id=participant, ledger=ledger)
        evl = canonical_evl(
            codecs['pair8_packed'], seed=seed, pub=pub, binding=binding, ledger=ledger)
        mailbox = canonical_mailbox(
            codecs['pair8_packed'], seed=seed, pub=pub, binding=binding,
            participant_id=participant, ledger=ledger)
        negatives = refuse_wrong_digest(
            b'payload-digest-oracle', seed=seed, pub=pub, binding=binding,
            participant_id=participant)
        if not all(negatives.values()):
            raise RoundtripError('wrong-digest refusal did not fire on every plane')
        ledger.note(
            unique_data=codecs['fp32_bytes'] + len(codecs['pair8_codes']),
            compressed=codecs['hq4_wire_bytes'] + len(codecs['pair8_packed']))
        upload = prepare_upload(
            {'kind': 'trunk-sample', 'payload_sha256': trunk['payload_sha256']},
            seed=seed, binding=binding)
        ledger.note(prepared_not_sent=upload['frame_bytes'], control=upload['auth_bytes'])
        mounts = probe_mounts(binding, pub)
        if mounts['any_mounted']:
            raise RoundtripError('uncomposed publication arm returned success')
        authorized = heavy_authorized()
        if authorized and mount_ready(mounts):
            streamed = stream_pair8_windows(
                inventory['ternary_code_numel'], execute=True, ledger=ledger,
                window_codes=WINDOW_CODES)
        else:
            streamed = stream_pair8_windows(
                inventory['ternary_code_numel'], execute=False, ledger=ledger,
                window_codes=WINDOW_CODES)
            if not authorized:
                reasons.append('full-shape traffic is gate-only; HEAVY lock is not held for payload')
            if not mount_ready(mounts):
                reasons.append('production upload/receipt/fetch mounts are absent')
        reasons.append('R-BUDGET envelope is unsigned and unsealed')
        if inventory['masters_nbytes'] > RETAIN_CAP:
            reasons.append('full FP32 master replica exceeds the 5 GiB retained-storage cap; streaming only')
        roundtrip_ok = True
        verdict = 'INCOMPLETE'
        code = EXIT_INCOMPLETE
    except (LayoutError, CodecContractError, RoundtripError, AccountingError) as exc:
        reasons.append(f'{type(exc).__name__}: {exc}')
        verdict = 'FAIL'
        code = EXIT_FAILED
    except CapExceeded as exc:
        reasons.append(str(exc))
        verdict = 'INCOMPLETE'
        code = EXIT_INCOMPLETE
    except Exception as exc:
        reasons.append(f'{type(exc).__name__}: {exc}')
        verdict = 'FAIL'
        code = EXIT_FAILED
    duration = time.perf_counter_ns() - started
    measured = ledger.snapshot()
    measured.update(duration_ns=duration, peak_rss_bytes=max(rss_peak(), rss_before),
                    rss_before_bytes=rss_before)
    provenance = {
        'base_sha': git_head(),
        'source_sha256': source_sha256(),
        'package_sha256': package_sha256(),
        'run_object_sha256': None,
        'run_object_present': False,
        'label': 'cpu-sample',
    }
    proposal = budget_proposal(measured, provenance, inventory)
    public_codecs = None if codecs is None else {
        key: value for key, value in codecs.items() if key not in ('hq4_payload', 'pair8_codes', 'pair8_packed')
    }
    result = {
        'audit': 'T08',
        'at': 'AT-35',
        'verdict': verdict,
        'acceptance_pass': False,
        'exit_code': code,
        'reasons': reasons,
        'shape_id': cfg.shape,
        'nodes_requested': cfg.nodes,
        'nodes_mounted': 0,
        'streaming': cfg.streaming,
        'execution_profile': 'cpu',
        'heavy_authorized': heavy_authorized(),
        'full_traffic_executed': bool(streamed.get('executed')),
        'roundtrip_ok': roundtrip_ok,
        'acknowledged_bytes': measured['acknowledged_bytes'],
        'sent_bytes': measured['sent_bytes'],
        'received_bytes': measured['received_bytes'],
        'throughput_bytes': measured['throughput_bytes'],
        'needs_seal': True,
        'sealed': False,
        'sample_is_not_full_shape': True,
        'provenance': provenance,
    }
    documents = {
        'result.json': result,
        'measurements.json': {
            'acceptance_pass': False,
            'verdict': verdict,
            'accounts': measured,
            'payload_bytes_are_per_plane_sum': True,
            'fields_are_not_a_throughput_total': True,
            'rpc_auth_bytes_are_inside_prepared_frames': True,
            'codecs': public_codecs,
            'pair8_contract': contract,
            'trunk': {k: v for k, v in (trunk or {}).items() if k not in ('body', 'packet')},
            'evl': evl,
            'mailbox': mailbox,
            'upload_prepared': upload,
            'negatives': negatives,
            'stream': streamed,
        },
        'mounts.json': {'acceptance_pass': False, 'verdict': verdict, 'mounts': mounts},
        'budget_proposal.json': proposal or {
            'acceptance_pass': False, 'verdict': 'FAIL', 'needs_seal': True, 'sealed': False,
            'qualifies_at35': False, 'signed': False,
        },
        'requests.json': {
            'acceptance_pass': False, 'verdict': 'INCOMPLETE',
            'requests': requests(inventory) if inventory else [],
        },
        'selector.json': {'acceptance_pass': False, 'verdict': 'INCOMPLETE', **selector()},
    }
    if inventory is not None:
        stored = dict(inventory)
        documents['inventory.json'] = {
            'acceptance_pass': False, 'verdict': verdict, **stored,
        }
    for name, document in documents.items():
        _dump(cfg.out / name, document)
    measured['temp_bytes'] = tree_bytes(cfg.out)
    documents['measurements.json']['accounts'] = measured
    _dump(cfg.out / 'measurements.json', documents['measurements.json'])
    if measured['temp_bytes'] > RETAIN_CAP or measured['peak_retained_bytes'] > RETAIN_CAP:
        result['verdict'] = 'INCOMPLETE'
        result['exit_code'] = EXIT_INCOMPLETE
        result['reasons'] = [*result['reasons'], 'scratch exceeded 5 GiB']
        _dump(cfg.out / 'result.json', result)
        return EXIT_INCOMPLETE
    return code


def _allowed_out(path: Path) -> bool:
    root = (repo_root() / '.artifacts' / 'fin' / 'payload').resolve()
    resolved = path.resolve()
    tmp = os.environ.get('TMPDIR')
    bases = [root]
    if tmp:
        bases.append(Path(tmp).resolve())
    return any(resolved == base or base in resolved.parents for base in bases)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog='ops.qual.dyn_sim.fin_payload', allow_abbrev=False, description=__doc__)
    parser.add_argument('--nodes', type=int, required=True)
    parser.add_argument('--streaming', action='store_true')
    parser.add_argument('--shape', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if not args.streaming:
        raise ConfigError('--streaming is required')
    if args.nodes != 4:
        raise ConfigError('--nodes must be 4')
    if args.shape != FREEZE['shape_id']:
        raise ConfigError(f"--shape must be {FREEZE['shape_id']}")
    if not _allowed_out(out):
        raise ConfigError('--out must be under .artifacts/fin/payload or TMPDIR')
    current = out
    while True:
        if current.is_symlink():
            raise ConfigError(f'symlink component refused: {current}')
        if current == current.parent:
            break
        current = current.parent
    return Config(args.nodes, True, args.shape, out)


def main(argv=None) -> int:
    try:
        cfg = parse_args(sys.argv[1:] if argv is None else argv)
    except (ConfigError, argparse.ArgumentError) as exc:
        print(f'config: {exc}', file=sys.stderr)
        return EXIT_CONFIG
    except SystemExit as exc:
        return EXIT_CONFIG if exc.code else EXIT_OK
    try:
        code = run(cfg)
    except ConfigError as exc:
        print(f'config: {exc}', file=sys.stderr)
        return EXIT_CONFIG
    print(f'exit={code} acceptance_pass=false audit=OPEN', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
