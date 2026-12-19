"""Production ``install_locally`` for the B5 promotion executor.

Bridges the promotion machine's step-8 hook to the candidate's physical
bank-adoption transaction (FederatedReLoRACoordinator.prepare/commit/
abort_owner_adoption + FederatedReLoRALayerRuntime.rebind_owner_block):

    keyframes -> resolve (runtime_index, expert_id)
             -> prepare (reconstruct masters from resident rows, stage)
             -> commit at the step boundary (fences held by the executor)
             -> all-rank agreement on the adopted master content
             -> ActivationReport

Ordering contract (run_promotion enforces the caller side): this runs
AFTER the CAS commit and BEFORE relay activation + the routing flip —
banks bind locally first, the fleet learns about the new writer last.
Any failure raises; the executor converts it to fail_post_commit and the
higher-term retry directive. Abort here releases staged capacity only —
committed adoption is never rolled back (the machine's post-commit
semantics own that path).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Iterable

import grpc

from mesh.control import schema as S
from mesh.control.schema import ARRAY, BOOL, CID, DIGEST, TSTR, UINT, F, Schema, context_fields
from mesh.runtime.owner_assignment import BlockGeometry, OWN_ROW, STAGE1_RANK_COUNT
from mesh.wire import cbor, envelope, ids
from mesh.wire.status import DynError, DynStatus


BLOCK_COMPONENTS = (
    "fp32_masters", "optimizer_moments", "optimizer_steps", "adapter_weights",
    "adapter_optimizer", "outer_momentum", "fold_cadence", "restart_book",
    "evidence_watermarks", "consumed_sequences", "router_balancing", "publication_lineage",
)
_MAX_CACHED_STATE_BYTES = 32 << 20


def _digest(raw):
    return hashlib.sha256(raw).digest()


def _refuse(message, status=DynStatus.RECORD_REJECTED):
    raise DynError(status, message)


@dataclass(frozen=True)
class BlockInstallState:
    """Rank-independent immutable component bytes for one sealed geometry block.

    [DECISION] Component payloads are local canonical arrays of maps with
    data, and optional layer/expert, ordered by slot. A map with only data
    is block-wide bookkeeping, replicated in every rank digest. Empty components are the empty byte
    string. The S4 I-B3.6-S4 proposal spells out the opaque data bytes;
    the external manifest uses exactly B3.6, with no new fields.
    """

    geometry: BlockGeometry
    block: int
    components: tuple[bytes, ...]

    def __post_init__(self):
        if type(self.block) is not int or self.block not in self.geometry.blocks:
            _refuse("install state names unknown block")
        if len(self.components) != len(BLOCK_COMPONENTS):
            _refuse("install state needs all twelve components")
        slots = {(l, e) for b, l, e in self.geometry.slots if b == self.block}
        for index, raw in enumerate(self.components):
            if not isinstance(raw, bytes):
                _refuse("component must be immutable bytes")
            seen, prior = set(), None
            for layer, expert, _data_view in self._iter_row_views(raw):
                key = (-1, -1) if layer is None and expert is None else (layer, expert)
                if key != (-1, -1) and (type(layer) is not int or type(expert) is not int or key not in slots):
                    _refuse("component has a slot outside its block")
                if key in seen or (prior is not None and key <= prior):
                    _refuse("component rows need unique sorted slots and byte values")
                seen.add(key)
                prior = key
            if index == 0 and seen != slots:
                _refuse("fp32 masters must cover the complete geometry block")
        object.__setattr__(self, "components", tuple(self.components))

    @staticmethod
    def _iter_row_spans(raw):
        """Zero-copy canonical CBOR iterator yielding (layer, expert, start, end) byte spans in ``raw``."""
        if raw == b"":
            return
        if type(raw) is not bytes:
            _refuse("component must be immutable bytes")
        n = len(raw)

        def _uint(pos, expected_major):
            if pos >= n:
                _refuse("component payload truncated")
            b0 = raw[pos]
            pos += 1
            if (b0 >> 5) != expected_major:
                _refuse("component payload has unexpected CBOR major type")
            ai = b0 & 0x1F
            if ai < 24:
                return ai, pos
            if ai == 24:
                if pos + 1 > n or raw[pos] < 24:
                    _refuse("component payload has noncanonical CBOR uint")
                return raw[pos], pos + 1
            if ai == 25:
                if pos + 2 > n:
                    _refuse("component payload truncated")
                val = int.from_bytes(raw[pos:pos + 2], "big")
                if val < 256:
                    _refuse("component payload has noncanonical CBOR uint")
                return val, pos + 2
            if ai == 26:
                if pos + 4 > n:
                    _refuse("component payload truncated")
                val = int.from_bytes(raw[pos:pos + 4], "big")
                if val < 65536:
                    _refuse("component payload has noncanonical CBOR uint")
                return val, pos + 4
            if ai == 27:
                if pos + 8 > n:
                    _refuse("component payload truncated")
                val = int.from_bytes(raw[pos:pos + 8], "big")
                if val < (1 << 32):
                    _refuse("component payload has noncanonical CBOR uint")
                return val, pos + 8
            _refuse("component payload has unsupported CBOR length")

        # Exact canonical keys in RFC 8949 / mesh canonical order: len("data")=4 < len("layer")=5 < len("expert")=6
        k_data = b"\x64data"
        k_layer = b"\x65layer"
        k_expert = b"\x66expert"

        count, pos = _uint(0, 4)
        if count <= 0:
            _refuse("component payload must be a nonempty slot array or empty bytes")
        for _ in range(count):
            mlen, pos = _uint(pos, 5)
            if mlen not in (1, 3):
                _refuse("component payload must be a nonempty slot array or empty bytes")
            if not raw.startswith(k_data, pos):
                _refuse("component row must have canonical 'data' key first")
            pos += 5
            dlen, pos = _uint(pos, 2)
            if pos + dlen > n:
                _refuse("component row data truncated")
            data_start = pos
            data_end = pos + dlen
            pos = data_end
            if mlen == 1:
                yield None, None, data_start, data_end
            else:
                if not raw.startswith(k_layer, pos):
                    _refuse("component row must have canonical 'layer' key")
                pos += 6
                layer, pos = _uint(pos, 0)
                if not raw.startswith(k_expert, pos):
                    _refuse("component row must have canonical 'expert' key")
                pos += 7
                expert, pos = _uint(pos, 0)
                yield layer, expert, data_start, data_end
        if pos != n:
            _refuse("component payload has trailing bytes")

    @staticmethod
    def _iter_row_views(raw):
        """Zero-copy canonical CBOR iterator yielding (layer, expert, memoryview(data)) without copying slot blobs."""
        if raw == b"":
            return
        view = memoryview(raw)
        for layer, expert, start, end in BlockInstallState._iter_row_spans(raw):
            yield layer, expert, view[start:end]

    @staticmethod
    def _rows(raw):
        if raw == b"":
            return []
        rows = cbor.decode(raw)
        if not isinstance(rows, list) or not rows or any(
            not isinstance(r, dict) or set(r) not in ({"data"}, {"data", "layer", "expert"}) for r in rows
        ):
            _refuse("component payload must be a nonempty slot array or empty bytes")
        return [(r.get("layer"), r.get("expert"), r["data"]) for r in rows]

    @staticmethod
    def _encode_rows(rows):
        if not rows:
            return b""
        # Canonical CBOR orders map keys by (len(key), key): "data" (4) < "layer" (5) < "expert" (6).
        # Joining parts directly into one PyBytesObject avoids cbor.encode's bytearray + bytes(out)
        # double-copy (+2.12x peak RAM on 3-6 GiB fp32_masters components).
        k_data = cbor.encode("data")
        k_layer = cbor.encode("layer")
        k_expert = cbor.encode("expert")
        def _hdr(major: int, n: int) -> bytes:
            if n < 24:
                return bytes([(major << 5) | n])
            if n < 0x100:
                return bytes([(major << 5) | 24, n])
            if n < 0x10000:
                return bytes([(major << 5) | 25]) + n.to_bytes(2, "big")
            if n < 0x100000000:
                return bytes([(major << 5) | 26]) + n.to_bytes(4, "big")
            return bytes([(major << 5) | 27]) + n.to_bytes(8, "big")
        parts = [_hdr(4, len(rows))]
        for layer, expert, data in rows:
            if type(data) is not bytes:
                return cbor.encode([dict(data=d) if l is None else
                                    dict(layer=l, expert=e, data=d)
                                    for l, e, d in rows])
            if layer is None:
                parts.append(b"\xa1" + k_data + _hdr(2, len(data)))
                parts.append(data)
            else:
                if type(layer) is not int or layer < 0 or type(expert) is not int or expert < 0:
                    return cbor.encode([dict(data=d) if l is None else
                                        dict(layer=l, expert=e, data=d)
                                        for l, e, d in rows])
                parts.append(b"\xa3" + k_data + _hdr(2, len(data)))
                parts.append(data)
                parts.append(k_layer + cbor.encode(layer) + k_expert + cbor.encode(expert))
        return b"".join(parts)

    @classmethod
    def create(cls, geometry, block, components):
        if set(components) != set(BLOCK_COMPONENTS):
            _refuse("missing or unknown block component")
        encoded = []
        for name in BLOCK_COMPONENTS:
            rows = [[None, None, data] if key is None else [*key, data]
                    for key, data in sorted(components[name].items(),
                                            key=lambda kv: (-1, -1) if kv[0] is None else kv[0])]
            encoded.append(cls._encode_rows(rows))
        return cls(geometry, block, tuple(encoded))

    def component(self, name):
        return self.components[BLOCK_COMPONENTS.index(name)]

    def _remember_encoding(self, block, components, raw):
        # Keep at most one bounded preimage with this immutable capture. Large
        # multi-rank blocks can still be encoded without retaining another copy.
        if len(raw) <= _MAX_CACHED_STATE_BYTES:
            object.__setattr__(self, '_canonical_state', (block, components, raw))
        return raw

    def to_bytes(self):
        block, components = self.block, self.components
        previous = getattr(self, '_canonical_state', None)
        if previous is not None and previous[0] == block and previous[1] is components:
            return previous[2]
        raw = cbor.encode({"block": block, "components": list(components)})
        return self._remember_encoding(block, components, raw)

    def retain_received_encoding(self, raw):
        if type(self) is not BlockInstallState or type(raw) is not bytes or len(raw) > _MAX_CACHED_STATE_BYTES:
            return
        # Re-encode the constructed block and compare every byte. The native
        # matcher consumes its fields directly against the received buffer.
        block, components = self.block, self.components
        if cbor._profile_equal({"block": block, "components": list(components)}, raw):
            self._remember_encoding(block, components, raw)

    def encoded_length(self):
        # A canonical unsigned integer n has the same header width as the
        # byte string of length n. Keep the actual block, array and map
        # framing, and count the component contents without copying them.
        lengths = [len(raw) for raw in self.components]
        return len(cbor.encode({"block": self.block, "components": lengths})) + sum(lengths)

    @property
    def state_digest(self):
        block, components = self.block, self.components
        previous = getattr(self, '_state_hash', None)
        if previous is not None and previous[0] == block and previous[1] is components:
            return previous[2]
        digest = cbor.encoded_sha256({"block": block, "components": list(components)})
        object.__setattr__(self, '_state_hash', (block, components, digest))
        return digest

    def rank_digests(self):
        slices = self.geometry.rank_slices((self.block,))
        if len(slices) == 1:
            # Every validated slot and every block-wide row belongs to this
            # rank. Its slice is the complete canonical component array.
            parts = [{"name": name, "bytes": raw} for name, raw in zip(BLOCK_COMPONENTS, self.components)]
            return (cbor.encoded_sha256(parts),)
        result = []
        for slots in slices:
            selected = {(l, e) for _, l, e in slots}
            parts = []
            for name, raw in zip(BLOCK_COMPONENTS, self.components):
                rows = [r for r in self._rows(raw) if r[0] is None or tuple(r[:2]) in selected]
                parts.append({"name": name, "bytes": self._encode_rows(rows)})
            result.append(_digest(cbor.encode(parts)))
        return tuple(result)

    def check_consumed_vector(self, expected_cid):
        for name in ("evidence_watermarks", "consumed_sequences"):
            rows = self._rows(self.component(name))
            if len(rows) != 1 or rows[0][:2] != (None, None) or ids.cid(rows[0][2]) != expected_cid:
                _refuse("manifest bookkeeping differs from committed consumed vector", DynStatus.REFUSED_DIGEST)
            vector = cbor.decode(rows[0][2])
            if not isinstance(vector, list):
                _refuse("consumed vector is not an array")
            for entry in vector:
                _vector_entry(entry)
            cbor.check_iarray(vector, ("stream_id",))


_COMPONENT = Schema("manifest-component", (
    F("v", UINT), F("name", TSTR), F("cid", CID), F("byte_len", UINT), F("empty", BOOL)))
# Nested maps in B3.6 do not have a v field; use Field.check rather than
# adding that field to the wire shape to satisfy Schema's top-level rule.
def _component_check(row):
    if not isinstance(row, dict) or set(row) != {"name", "cid", "byte_len", "empty"}:
        _refuse("invalid manifest component map")
    _COMPONENT.validate({"v": 1, **row})
    if row["empty"] != (row["byte_len"] == 0):
        _refuse("manifest empty/byte_len mismatch")
    if row["empty"] and row["cid"] != ids.cid(b""):
        _refuse("empty component must name empty bytes")


def _expected_check(row):
    if not isinstance(row, dict) or set(row) != {"rank_count", "digests"}:
        _refuse("invalid expected_by_n entry")
    if type(row["rank_count"]) is not int or row["rank_count"] != STAGE1_RANK_COUNT:
        _refuse("Stage 1 requires eight rank digests")
    if not isinstance(row["digests"], list) or len(row["digests"]) != row["rank_count"]:
        _refuse("partial rank digest vector")
    if any(not isinstance(d, bytes) or len(d) != 32 for d in row["digests"]):
        _refuse("invalid rank digest")


def _manifest_check(row):
    if [c["name"] for c in row["components"]] != list(BLOCK_COMPONENTS):
        _refuse("manifest must contain the twelve ordered components")
    if len(row["expected_by_n"]) != 1:
        _refuse("Stage 1 requires exactly one expected_by_n entry")
    if row["install_digest"] != _digest(b"".join(c["cid"] for c in row["components"])):
        _refuse("manifest install digest mismatch", DynStatus.REFUSED_DIGEST)


HANDOFF_MANIFEST = Schema("handoff-manifest", (
    F("v", UINT), *context_fields(), F("block", UINT), F("term", UINT), F("cut_fold_seq", UINT),
    F("components", ARRAY, elem=F("component", "map", check=_component_check), max_len=12),
    F("expected_by_n", ARRAY, elem=F("expected", "map", check=_expected_check), max_len=1),
    F("consumed_vector_cid", CID), F("install_digest", DIGEST),
), validator=_manifest_check)


def build_block_manifest(state, *, binding, term, cut_fold_seq, consumed_vector_cid, seed, run_object=None,
                         before_sign=None):
    """Build B3.6 bytes; sealing/durable receipts remain A/E responsibilities."""
    state.check_consumed_vector(consumed_vector_cid)
    components, blobs = [], {}
    for name, raw in zip(BLOCK_COMPONENTS, state.components):
        cid = ids.cid(raw)
        blobs[cid] = raw
        components.append(dict(name=name, cid=cid, byte_len=len(raw), empty=not raw))
    version = 1 if run_object is None else S.RUN_OBJECTS.validate(run_object)["v"]
    if state.geometry.record_version != version:
        _refuse("manifest geometry/record version differs", DynStatus.REFUSED_BINDING)
    body = dict(v=version, **binding, block=state.block, term=term, cut_fold_seq=cut_fold_seq,
                components=components, expected_by_n=[dict(rank_count=state.geometry.rank_count, digests=list(state.rank_digests()))],
                consumed_vector_cid=consumed_vector_cid,
                install_digest=_digest(b"".join(c["cid"] for c in components)))
    schema = HANDOFF_MANIFEST if run_object is None else S.ownership_schema("handoff-manifest", run_object)
    if run_object is not None and run_object.get('state_paging',{}).get('v') == 4:
        from mesh.runtime.fleet_native_manifest import prepare
        body,blobs = prepare(body,state,run_object=run_object)

    encoded = schema.encode(body)
    if before_sign is not None:
        if not callable(before_sign):
            _refuse("manifest signing guard must be callable", DynStatus.REFUSED_BINDING)
        before_sign()
    return envelope.sign("handoff-manifest", encoded, seed), blobs


@dataclass(frozen=True)
class VerifiedBlockManifest:
    geometry: BlockGeometry
    body_bytes: bytes
    record_cid: bytes
    run_object_bytes: bytes = b""
    signed_bytes: bytes = b""
    signer_pubkey: bytes = b""

    def load(self, fetch_blob):
        schema = HANDOFF_MANIFEST if not self.run_object_bytes else S.ownership_schema(
            "handoff-manifest", S.RUN_OBJECTS.decode(self.run_object_bytes))
        body = schema.decode(self.body_bytes)
        if self.run_object_bytes and S.RUN_OBJECTS.decode(self.run_object_bytes)['v'] == 2:
            _, state = S.load_ownership_manifest(self.signed_bytes, self.signer_pubkey,
                run_object=S.RUN_OBJECTS.decode(self.run_object_bytes), binding=S.binding_of(body),
                geometry=self.geometry, block=body['block'], term=body['term'], cut_fold_seq=body['cut_fold_seq'],
                consumed_vector_cid=body['consumed_vector_cid'], read_blob=fetch_blob)
            return state
        components = []
        for component in body["components"]:
            raw = _fetch_exact(fetch_blob, component["cid"])
            if len(raw) != component["byte_len"]:
                _refuse("manifest byte length mismatch", DynStatus.REFUSED_DIGEST)
            components.append(raw)
        state = BlockInstallState(self.geometry, body["block"], tuple(components))
        state.check_consumed_vector(body["consumed_vector_cid"])
        if list(state.rank_digests()) != body["expected_by_n"][0]["digests"]:
            _refuse("manifest rank slices differ from declared state", DynStatus.REFUSED_DIGEST)
        return state


def verify_block_manifest(raw, pubkey, *, binding, geometry, block, term, cut_fold_seq, consumed_vector_cid, run_object=None):
    verified = envelope.verify("handoff-manifest", raw, pubkey)
    schema = HANDOFF_MANIFEST if run_object is None else S.ownership_schema("handoff-manifest", run_object)
    body = schema.validate(verified.body)
    geometry_version = body['v']
    if run_object is not None and run_object.get('state_paging',{}).get('v') == 4:
        geometry_version = run_object['v']
    if geometry.record_version != geometry_version or geometry.rank_count != body["expected_by_n"][0]["rank_count"]:
        _refuse("manifest geometry/record version differs", DynStatus.REFUSED_BINDING)
    expected = dict(binding, block=block, term=term, cut_fold_seq=cut_fold_seq,
                    consumed_vector_cid=consumed_vector_cid)
    if any(body[k] != value for k, value in expected.items()):
        _refuse("manifest differs from committed cut/lineage", DynStatus.REFUSED_BINDING)
    return VerifiedBlockManifest(geometry, verified.body_bytes, verified.record_cid,
                                 b"" if run_object is None else S.RUN_OBJECTS.encode(run_object), raw, verified.signer_pubkey)


_VECTOR_ENTRY = Schema("consumed-vector-entry", (F("v", UINT), F("stream_id", TSTR), F("seq", UINT)))


def _vector_entry(row):
    if not isinstance(row, dict) or set(row) != {"stream_id", "seq"}:
        _refuse("invalid consumed vector entry")
    _VECTOR_ENTRY.validate({"v": 1, **row})


def _head_check(row):
    vector = cbor.encode(row["consumed_vector"])
    if row["consumed_vector_cid"] != ids.cid(vector) or row["consumed_vector_digest"] != _digest(vector):
        _refuse("committed consumed vector digest mismatch", DynStatus.REFUSED_DIGEST)
    if not row["frame_cids"] or len(row["frame_bindings"]) != len(row["frame_cids"]):
        _refuse("head requires one binding per committed frame")
    if len(set(row["frame_cids"])) != len(row["frame_cids"]):
        _refuse("head repeats a committed frame")
    if row["reset_flags"]:
        _refuse("Stage 1 HeadRecord reset_flags must be empty")


HEAD_RECORD = Schema("head-record", (
    F("v", UINT), F("block", UINT), F("term", UINT), F("fold_seq", UINT),
    F("frame_cids", ARRAY, elem=CID), F("chain_hash", DIGEST),
    F("consumed_vector", ARRAY, elem=F("entry", "map", check=_vector_entry), iarray=("stream_id",)),
    F("consumed_vector_cid", CID), F("consumed_vector_digest", DIGEST),
    F("previous_head_digest", DIGEST), F("frame_bindings", ARRAY, elem=DIGEST),
    F("durability_receipts", CID), F("reset_flags", ARRAY, elem=TSTR, order="set"),
    F("verifier_digest", DIGEST, required=False),
), validator=_head_check)

EVL_HEADER = Schema("evl-frame", (
    F("v", UINT), *context_fields(), F("block", UINT), F("term", UINT), F("fold_seq", UINT),
    F("payload_digest", DIGEST), F("prev_chain_hash", DIGEST), F("chain_hash", DIGEST),
))


def _fetch_exact(fetch_blob, cid):
    try:
        raw = fetch_blob(cid)
    except (KeyError, FileNotFoundError, TimeoutError, ConnectionError, OSError, grpc.RpcError) as exc:
        # A8-01: unavailable bytes are pending repair, never proof of permanent
        # loss and never permission to read a predecessor or resident bank.
        raise DynError(DynStatus.PENDING, "exact committed bytes unavailable; repair probe required") from exc
    if not isinstance(raw, bytes) or ids.cid(raw) != cid:
        _refuse("committed blob CID mismatch", DynStatus.REFUSED_DIGEST)
    return raw


def verify_committed_frames(head_bytes, *, binding, pubkey, block, fetch_blob):
    """Verify only the exact HeadRecord's signed frame bytes (B3.6.2 / A8).

    pubkey is the certified publisher key/resolver for the head term, supplied
    by E; current adopter identity is not used to re-sign an old frame.
    """
    head = HEAD_RECORD.decode(head_bytes)
    if head["block"] != block:
        _refuse("wrong committed head block", DynStatus.REFUSED_BINDING)
    # [DECISION] B3.6 anchors per block, not per head. Later committed heads
    # inherit the first listed frame's signed predecessor; E checks the link
    # to the previous head at publication. Verify every hash through this tip.
    payloads, previous = [], bytes(32) if head["previous_head_digest"] == bytes(32) else None
    for cid, frame_binding in zip(head["frame_cids"], head["frame_bindings"]):
        raw = _fetch_exact(fetch_blob, cid)
        if len(raw) < 4:
            _refuse("truncated EVL frame", DynStatus.REFUSED_DIGEST)
        length = int.from_bytes(raw[:4], "big")
        if not 0 < length <= len(raw) - 4:
            _refuse("invalid EVL header length", DynStatus.REFUSED_DIGEST)
        verified = envelope.verify("evl-frame", raw[4:4 + length], pubkey)
        body = EVL_HEADER.validate(verified.body)
        payload = raw[4 + length:]
        context = dict(binding, block=block, term=head["term"], fold_seq=head["fold_seq"])
        # C-RC2-34: exactly the six embedded tuple fields, excluding
        # v/payload/chain. E publishes this same canonical preimage.
        if any(body[k] != v for k, v in context.items()) or _digest(cbor.encode(context)) != frame_binding:
            _refuse("frame tuple not listed at committed cut", DynStatus.REFUSED_DIGEST)
        chained = {k: body[k] for k in (*context, "payload_digest", "prev_chain_hash")}
        if body["payload_digest"] != _digest(payload) or body["chain_hash"] != _digest(cbor.encode(chained)):
            _refuse("EVL payload or chain digest mismatch", DynStatus.REFUSED_DIGEST)
        if previous is not None and body["prev_chain_hash"] != previous:
            _refuse("EVL frames do not form the committed chain", DynStatus.REFUSED_DIGEST)
        previous = body["chain_hash"]
        payloads.append(payload)
    if previous != head["chain_hash"]:
        _refuse("EVL chain does not reach committed head", DynStatus.REFUSED_DIGEST)
    return tuple(payloads)


@dataclass(frozen=True)
class CommittedExpertState:
    """E codec result derived from verified EVL payloads, never resident rows."""

    version: int
    scale_version: int
    projections: dict


@dataclass(frozen=True)
class ReconstructedBlock:
    state: BlockInstallState
    masters: dict
    head_bytes: bytes
    reset_flags: tuple[str, ...] = ("cold-optimizer", "head-reset")

    @property
    def fold_seq(self):
        return HEAD_RECORD.decode(self.head_bytes)["fold_seq"]

    @property
    def consumed_vector(self):
        return HEAD_RECORD.decode(self.head_bytes)["consumed_vector"]


def reconstruct_committed_block(*, geometry, block, head_bytes, binding, pubkey, fetch_blob, decode_payloads):
    """A2-06: exact committed codes * alpha + carry, cold state, intact floors.

    E's decoder consumes the verified payload tuple and returns the COMPLETE
    geometry map (layer, expert) -> CommittedExpertState, whose projections
    map each name to (codes, alpha, dense carry).
    It must validate the existing codec/version/shape, including row scales.
    No trainer-resident-state input or quantizer is accepted by this API.
    """
    import torch

    payloads = verify_committed_frames(head_bytes, binding=binding, pubkey=pubkey,
                                      block=block, fetch_blob=fetch_blob)
    decoded = decode_payloads(payloads)
    slots = {(l, e) for b, l, e in geometry.slots if b == block}
    if set(decoded) != slots:
        _refuse("decoded committed frames do not cover the geometry block")
    components = {name: {} for name in BLOCK_COMPONENTS}
    masters = {}
    for slot in sorted(slots):
        expert = decoded[slot]
        if not isinstance(expert, CommittedExpertState):
            _refuse("committed expert codec result needs explicit version/scale floors")
        if (type(expert.version) is not int or expert.version < 0 or
            type(expert.scale_version) is not int or expert.scale_version < 0):
            _refuse("invalid committed expert version floors")
        row = expert.projections
        if not isinstance(row, dict) or set(row) not in ({"up", "down"}, {"up", "gate", "down"}):
            _refuse("committed expert has no projections")
        masters[slot], encoded = {}, []
        for projection in sorted(row):
            codes, alpha, carry = (t.detach().cpu() for t in row[projection])
            if codes.numel() == 0 or not bool(((codes == -1) | (codes == 0) | (codes == 1)).all()):
                _refuse("committed codes are not ternary")
            if carry.shape != codes.shape or not bool(torch.isfinite(alpha).all() and torch.isfinite(carry).all()):
                _refuse("committed scale/carry shape or value mismatch")
            master = codes.float() * alpha.float() + carry.float()
            if master.shape != codes.shape or not bool(torch.isfinite(master).all()):
                _refuse("committed master shape or value mismatch")
            master = master.contiguous()
            masters[slot][projection] = master
            # [DECISION] Tensor bytes are canonical little-endian fp32; no
            # float enters the CBOR profile and serialization never rounds.
            raw = master.numpy().astype("<f4", copy=False).tobytes()
            encoded.append({"projection": projection, "shape": list(master.shape), "fp32": raw})
        components["fp32_masters"][slot] = cbor.encode(encoded)
        components["publication_lineage"][slot] = cbor.encode({
            "version": expert.version, "scale_version": expert.scale_version})
    head = HEAD_RECORD.decode(head_bytes)
    vector = cbor.encode(head["consumed_vector"])
    components["consumed_sequences"][None] = vector
    components["evidence_watermarks"][None] = vector
    components["publication_lineage"][None] = cbor.encode(dict(
        **binding, block=block, head_digest=_digest(head_bytes), term=head["term"], fold_seq=head["fold_seq"]))
    components["restart_book"][None] = cbor.encode({"reset_flags": ["cold-optimizer", "head-reset"]})
    state = BlockInstallState.create(geometry, block, components)
    return ReconstructedBlock(state, masters, bytes(head_bytes))


def _xfer_check(row):
    if ("manifest_cid" in row) == ("head_digest" in row):
        _refuse("attempt must name exactly one manifest or reconstruction head")
    if row["rank_count"] != STAGE1_RANK_COUNT:
        _refuse("Stage 1 attempt requires sealed N ranks")
    # J's T-15 writes terminal ABORTED with attempt_active=False and no
    # parking reason. Parking describes an OPEN workflow only. DONE is
    # written by existing T-16 with the prior activity bit retained.
    if row['status'] == 'OPEN':
        if ("parked_reason" in row) == row["attempt_active"]:
            _refuse("OPEN parked_reason is required iff attempt_active is false")
    elif 'parked_reason' in row or (row['status'] == 'ABORTED' and row['attempt_active']):
        _refuse('invalid terminal transfer activity/parking fields')


XFER_RECORD = Schema("xfer-record", (
    F("v", UINT), F("block", UINT), F("attempt_id", "hex32"),
    F("kind", TSTR, choices=("handoff", "failover")),
    F("from_pid", TSTR), F("from_inc", UINT), F("to_pid", TSTR), F("to_inc", UINT),
    F("term", UINT), F("expected_own_term", UINT), F("source_term", UINT), F("destination_term", UINT),
    F("attempt_active", BOOL), F("parked_reason", TSTR, required=False,
                                choices=("no-capacity", "retry-limit", "elapsed-limit")), F("retry_count", UINT),
    F("deadline_unix_ms", UINT), F("started_at_unix_ms", UINT), F("elapsed_budget_ms", UINT),
    F("recovery_generation", UINT), F("manifest_cid", CID, required=False),
    F("head_digest", DIGEST, required=False), F("cut_fold_seq", UINT), F("rank_count", UINT),
    F("ready_digest", DIGEST, required=False), F("state_digest", DIGEST, required=False),
    F("prior_attempt_digest", DIGEST, required=False),
    F("status", TSTR, choices=("OPEN", "DONE", "ABORTED")),
), validator=_xfer_check)


def _ready_check(row):
    if ("manifest_cid" in row) == ("head_digest" in row):
        _refuse("READY must bind exactly one manifest or head")
    if row["rank_count"] != STAGE1_RANK_COUNT or len(row["rank_digests"]) != row["rank_count"]:
        _refuse("READY requires all eight positional digests")
    if row["participant_id"] != row["target_pid"]:
        _refuse("READY participant differs from target")
    if "verifier_binding" in row:
        _refuse("Stage 1 has no enabled verifier conjunct")


READY_RECORD = Schema("ready", (
    F("v", UINT), *context_fields(), F("participant_id", TSTR), F("target_pid", TSTR),
    F("target_inc", UINT), F("block", UINT), F("attempt_id", "hex32"),
    F("expected_own_term", UINT), F("manifest_cid", CID, required=False),
    F("head_digest", DIGEST, required=False), F("cut_fold_seq", UINT), F("rank_count", UINT),
    F("rank_digests", ARRAY, elem=DIGEST, max_len=STAGE1_RANK_COUNT), F("state_digest", DIGEST),
    F("verifier_binding", DIGEST, required=False),
), validator=_ready_check)


@dataclass(frozen=True)
class FailoverAttempt:
    """Pinned A2-02 input rows. Reading is not an ownership transaction."""

    binding_bytes: bytes
    own_bytes: bytes
    xfer_bytes: bytes
    head_bytes: bytes
    revision: int
    run_object_bytes: bytes

    allowed_own_states = ("ADOPTING",)

    def __post_init__(self):
        from mesh.control.schema import LINEAGE_BINDING

        if any(not isinstance(raw, bytes) for raw in (self.binding_bytes, self.own_bytes, self.xfer_bytes, self.head_bytes, self.run_object_bytes)):
            _refuse("attempt rows must be immutable canonical bytes")
        LINEAGE_BINDING.decode(self.binding_bytes)
        run = S.RUN_OBJECTS.decode(self.run_object_bytes)
        if any(run[key] != value for key, value in self.binding.items()):
            _refuse("RunObject differs from attempt lineage", DynStatus.REFUSED_BINDING)
        own, xfer, head = self.own, self.xfer, HEAD_RECORD.decode(self.head_bytes)
        if xfer["status"] != "OPEN" or not xfer["attempt_active"]:
            _refuse("READY cannot name a terminal or parked attempt", DynStatus.REFUSED_STATE)
        if ("parked_reason" in xfer or xfer["retry_count"] >= run["limits"]["target_retries"]
            or xfer["elapsed_budget_ms"] >= run["limits"]["active_workflow_budget_ms"]
            or "ready_digest" not in xfer or "state_digest" not in xfer):
            _refuse("exhausted or unpinned attempt cannot become READY", DynStatus.REFUSED_STATE)
        if xfer["rank_count"] != run["rank_count"]:
            _refuse("attempt N differs from sealed RunObject", DynStatus.REFUSED_BINDING)
        if type(self.revision) is not int or self.revision <= 0:
            _refuse("attempt needs a committed control revision")
        if own["state"] not in self.allowed_own_states or own.get("xfer_attempt") != xfer["attempt_id"]:
            _refuse("attempt is not the current adoption", DynStatus.REFUSED_STATE)
        if not own["block"] == xfer["block"] == head["block"]:
            _refuse("attempt/own/head blocks differ", DynStatus.REFUSED_BINDING)
        if own["term"] != xfer["expected_own_term"] or xfer["cut_fold_seq"] != head["fold_seq"]:
            _refuse("attempt term or committed cut moved", DynStatus.REFUSED_TERM)
        if "head_digest" in xfer and xfer["head_digest"] != _digest(self.head_bytes):
            _refuse("attempt reconstruction head differs", DynStatus.REFUSED_DIGEST)
        retained = own.get("retained_manifest_cid")
        if retained is not None and retained != xfer.get("manifest_cid"):
            _refuse("eligible retained manifest must win over reconstruction", DynStatus.REFUSED_BINDING)

    @property
    def own(self):
        return OWN_ROW.decode(self.own_bytes)

    @property
    def xfer(self):
        return S.ownership_schema("xfer", S.RUN_OBJECTS.decode(self.run_object_bytes)).decode(self.xfer_bytes)

    @property
    def binding(self):
        from mesh.control.schema import LINEAGE_BINDING, binding_of
        return binding_of(LINEAGE_BINDING.decode(self.binding_bytes))

    @classmethod
    def read(cls, store, partition, *, binding, block, target_pid, target_inc, run_object):
        """Linearizable rows plus positive target auth at the same revision.

        Activation still needs A's L/Q/T/own/xfer/head/receipt conjunction.
        This read cannot grant publication authority or renew any lease.
        """
        from mesh.control import members as M
        from mesh.control.schema import rest
        from mesh.control.txn import read

        if partition.domain != "ownership" or partition.run_id != binding["run_id"]:
            _refuse("wrong ownership partition", DynStatus.REFUSED_BINDING)
        auth_key, fence_key = rest("auth", target_pid, target_inc), rest("fence", target_pid, target_inc)
        pterm_key = rest("pterm", target_pid)
        keys = ["lineage", f"own/{block}", f"xfer/{block}", f"head/{block}", auth_key, fence_key, pterm_key]
        rows = read(store, partition, keys)
        if any(rows.get(k) is None for k in keys if k != fence_key):
            _refuse("attempt or target auth is absent", DynStatus.REFUSED_AUTH)
        auth = M.AUTH_KEY.decode(rows.get(auth_key).value)
        pterm = M.PARTICIPANT_TERM.decode(rows.get(pterm_key).value)
        if (rows.get(fence_key) is not None or rows.get(auth_key).lease <= 0
            or auth["lease_id"] != str(rows.get(auth_key).lease)
            or (auth["participant_id"], auth["incarnation"]) != (target_pid, target_inc)
            or (pterm["participant_id"], pterm["incarnation"], pterm["status"]) != (target_pid, target_inc, "live")
            or pterm["participant_term"] != auth["participant_term"]):
            _refuse("target auth is fenced or stale", DynStatus.REFUSED_AUTH)
        attempt = cls(*(rows.get(k).value for k in keys[:4]), rows.revision, S.RUN_OBJECTS.encode(run_object))
        if (attempt.binding != binding or attempt.own["block"] != block
            or (attempt.xfer["to_pid"], attempt.xfer["to_inc"]) != (target_pid, target_inc)
            or attempt.xfer["destination_term"] != auth["participant_term"]):
            _refuse("attempt target, term or lineage differs", DynStatus.REFUSED_BINDING)
        return attempt

    def to_bytes(self):
        return cbor.encode([self.binding_bytes, self.own_bytes, self.xfer_bytes, self.head_bytes, self.revision, self.run_object_bytes])

    @classmethod
    def from_bytes(cls, raw):
        value = cbor.decode(raw)
        if not isinstance(value, list) or len(value) != 6:
            _refuse("invalid local attempt snapshot")
        return cls(*value)

    def same_attempt(self, other):
        return (self.binding_bytes, self.own_bytes, self.xfer_bytes, self.head_bytes, self.run_object_bytes) == (
            other.binding_bytes, other.own_bytes, other.xfer_bytes, other.head_bytes, other.run_object_bytes)

    def ready_body(self, rank_digests, state_digest):
        xfer = self.xfer
        if len(rank_digests) != xfer["rank_count"] or _digest(cbor.encode(list(rank_digests))) != xfer["ready_digest"]:
            _refuse("rank vector differs from committed attempt", DynStatus.REFUSED_DIGEST)
        if state_digest != xfer["state_digest"]:
            _refuse("state digest differs from committed attempt", DynStatus.REFUSED_DIGEST)
        root = {"manifest_cid": xfer["manifest_cid"]} if "manifest_cid" in xfer else {"head_digest": xfer["head_digest"]}
        body = dict(v=S.RUN_OBJECTS.decode(self.run_object_bytes)["v"], **self.binding, participant_id=xfer["to_pid"], target_pid=xfer["to_pid"],
                    target_inc=xfer["to_inc"], block=xfer["block"], attempt_id=xfer["attempt_id"],
                    expected_own_term=xfer["expected_own_term"], **root, cut_fold_seq=xfer["cut_fold_seq"],
                    rank_count=xfer["rank_count"], rank_digests=list(rank_digests), state_digest=state_digest)
        return S.ownership_schema("ready", S.RUN_OBJECTS.decode(self.run_object_bytes)).validate(body)


class FailoverNodeAbort(DynError):
    """A collective failed or a rank may have installed state: stop this node."""

    def __init__(self, detail):
        super().__init__(DynStatus.REFUSED_STATE, detail)


def prepare_failover_ready(lockstep, *, load_attempt, prepare_state, install_slice,
                           target_pubkey, run_object, signing_seed=None):
    """S3 adoption entry point; uses the same all-rank protocol as S4 handoff."""
    return _prepare_block_ready(lockstep, attempt_type=FailoverAttempt, load_attempt=load_attempt,
                                prepare_state=prepare_state, install_slice=install_slice,
                                target_pubkey=target_pubkey, run_object=run_object, signing_seed=signing_seed)


def _prepare_block_ready(lockstep, *, load_attempt, prepare_state, install_slice,
                         target_pubkey, run_object, signing_seed=None, attempt_type):
    """AT-7: only a fully installed, agreed N=8 box can produce READY.

    All ranks call this under their model-safe owner fence. Only rank zero
    reads control and signs. Collective timeout is provided by the bounded
    process group (T_coll); FailoverNodeAbort must reach the supervisor, which
    kills the node. This function never writes ACTIVE or a local assignment.
    """
    from mesh.control.txn import MAX_VALUE_BYTES

    run = S.RUN_OBJECTS.validate(run_object)
    run_bytes = cbor.encode(run)
    rank_count = run["rank_count"]
    # The seal currently names the server value ceiling. The shared A0-11
    # control cap is a separate bound; never duplicate it as a local literal.
    control_limit = min(run["limits"]["max_value_bytes"], MAX_VALUE_BYTES)
    if lockstep.world_size != rank_count or not 0 <= lockstep.rank < rank_count:
        _refuse("failover node differs from sealed rank count")
    timeout_ms = getattr(lockstep.transport, "collective_timeout_ms", None)
    if timeout_ms != run["timing"]["T_coll"]:
        _refuse("collective timeout differs from sealed T_coll", DynStatus.REFUSED_BINDING)
    message = None
    if lockstep.is_leader:
        try:
            message = {"ok": True, "attempt": load_attempt().to_bytes()}
        except Exception as exc:
            message = {"ok": False, "status": int(getattr(exc, "status", DynStatus.PENDING)), "detail": str(exc)}
    install_started = False
    try:
        message = lockstep.snapshot_cbor(message, max_bytes=control_limit)
        if not message["ok"]:
            raise DynError(DynStatus(message["status"]), message["detail"])
        attempt = attempt_type.from_bytes(message["attempt"])
        if attempt.run_object_bytes != run_bytes:
            _refuse("attempt uses another RunObject seal", DynStatus.REFUSED_BINDING)
        state = None
        try:
            if ids.participant_id(target_pubkey) != attempt.xfer["to_pid"]:
                _refuse("READY signer is not the attempt target", DynStatus.REFUSED_SIGNATURE)
            state = prepare_state(attempt)
            if (not isinstance(state, BlockInstallState) or state.block != attempt.own["block"]
                or state.geometry.rank_count != rank_count):
                _refuse("prepared state does not name the attempt block")
            state.check_consumed_vector(HEAD_RECORD.decode(attempt.head_bytes)["consumed_vector_cid"])
            digests = state.rank_digests()
            attempt.ready_body(digests, state.state_digest)
            fact = dict(ok=True, rank=lockstep.rank, digest=digests[lockstep.rank],
                        state_digest=state.state_digest, attempt_digest=_digest(message["attempt"]))
        except Exception as exc:
            fact = dict(ok=False, rank=lockstep.rank, detail=str(exc))
        facts = lockstep.gather_cbor(fact, max_bytes=control_limit)
        if (len(facts) != rank_count or any(not f.get("ok") or f.get("rank") != i for i, f in enumerate(facts))
            or any(f.get("state_digest") != state.state_digest or
                   f.get("attempt_digest") != _digest(message["attempt"]) for f in facts)):
            _refuse("rank preparation failed or snapshots diverged", DynStatus.REFUSED_DIGEST)
        vector = [f["digest"] for f in facts]
        body = attempt.ready_body(vector, state.state_digest)
        # From here a failure may leave partially bound owner tensors.
        install_started = True
        try:
            installed = install_slice(state, state.geometry.rank_slices((state.block,))[lockstep.rank])
            fact = dict(ok=installed == vector[lockstep.rank], rank=lockstep.rank)
        except Exception as exc:
            fact = dict(ok=False, rank=lockstep.rank, detail=str(exc))
        installed = lockstep.gather_cbor(fact, max_bytes=control_limit)
        if len(installed) != rank_count or any(not f.get("ok") or f.get("rank") != i for i, f in enumerate(installed)):
            raise FailoverNodeAbort("partial or divergent owner installation; node abort required")
        signed = None
        if lockstep.is_leader:
            try:
                if not attempt.same_attempt(load_attempt()):
                    raise FailoverNodeAbort("committed adoption changed during install")
                raw = envelope.sign("ready", body, signing_seed)
                verified = envelope.verify("ready", raw, target_pubkey)
                S.ownership_schema("ready", run).validate(verified.body)
                signed = {"ok": True, "ready": raw}
            except Exception as exc:
                signed = {"ok": False, "detail": str(exc)}
        signed = lockstep.snapshot_cbor(signed, max_bytes=control_limit)
        if not signed["ok"]:
            raise FailoverNodeAbort(signed["detail"])
        try:
            verified = envelope.verify("ready", signed["ready"], target_pubkey)
            valid = S.ownership_schema("ready", run).validate(verified.body) == body
        except Exception:
            valid = False
        if not lockstep.sync(valid):
            raise FailoverNodeAbort("leader READY differs from agreed install")
        return signed["ready"]
    except DynError as exc:
        if install_started and not isinstance(exc, FailoverNodeAbort):
            raise FailoverNodeAbort("adoption failed after owner installation started") from exc
        raise
    except Exception as exc:
        raise FailoverNodeAbort("adoption collective failed; node abort required") from exc

from mesh.runtime.promotion import (
    ActivationReport,
    EscrowReceipt,
    FenceReport,
    PromotionError,
)


def derive_block_roster(
    coordinator,
    block_expert_ids: Iterable[int],
    key_of: Callable[[int, int], str],
) -> tuple[str, ...]:
    """The FULL expert-key universe of an adopted block, from GEOMETRY.

    Review r2 P0-8: the promotion coverage roster must never be caller-
    declared or resident-derived — one key per slot passing coverage is
    the failure mode. The universe is every (MoE layer runtime) x (block
    expert): each runtime holds every routed expert locally, and the
    masters staged per key carry the complete matrix set (up/down/gate)
    by construction. ``key_of(runtime_index, expert_id)`` maps into the
    integration's key namespace (bridge locations)."""
    experts = sorted({int(e) for e in block_expert_ids})
    if not experts:
        raise ValueError("block roster needs at least one expert")
    for runtime in coordinator.runtimes:
        missing = [e for e in experts if e not in runtime.state.lid_of]
        if missing:
            raise ValueError(
                f"block experts {missing[:8]} absent from a runtime's "
                "local stack — geometry enumeration is broken"
            )
    return tuple(
        key_of(runtime_index, expert_id)
        for runtime_index in range(len(coordinator.runtimes))
        for expert_id in experts
    )


def adoption_install_phase(*, holder_phase: str | None, adopter_phase: str, table=None) -> dict:
    """Which phase an adoption installs its block in (PHASE_TRANSITION.md
    2.12; WP F): the ADOPTER's, always. Heads, versions and the keyframe
    bytes are context-agnostic, so a promotion in flight across a phase
    boundary proceeds; the holder's phase is recorded on the receipt and
    ``crosses_boundary`` flags the case for the ledger. Thin wrapper over
    mesh/runtime/phase_census.adoption_phase so the promotion site needs
    no phase-table import."""
    from mesh.runtime.phase_census import adoption_phase

    return adoption_phase(holder_phase=holder_phase, adopter_phase=adopter_phase, table=table)


class AdoptionInstaller:
    """One promotion's local-install driver on the candidate.

    ``coordinator``: FederatedReLoRACoordinator (duck-typed via the
    adoption transaction methods).
    ``resolve_key``: promotion key string -> (runtime_index, expert_id);
    the integration owns the key namespace (bridge locations).
    ``completed_step``: callable returning the trainer's completed step at
    the model-safe boundary.
    ``process_group``: torch.distributed group for the local world's
    agreement collective (None = default group; single-process runs agree
    trivially).
    """

    def __init__(
        self,
        coordinator,
        *,
        resolve_key: Callable[[str], tuple[int, int]],
        completed_step: Callable[[], int],
        process_group=None,
    ) -> None:
        self.coordinator = coordinator
        self.resolve_key = resolve_key
        self.completed_step = completed_step
        self.process_group = process_group
        self._prepared_keys: tuple[str, ...] | None = None

    def prepare(self, keys: Iterable[str]) -> dict[str, int]:
        """Stage the adoption early (optional; install_locally prepares
        on demand when this was not called)."""
        keys = tuple(keys)
        summary = self.coordinator.prepare_owner_adoption(
            [self.resolve_key(key) for key in keys]
        )
        self._prepared_keys = keys
        return summary

    def abort(self) -> None:
        self.coordinator.abort_owner_adoption()
        self._prepared_keys = None

    def install_locally(self, keyframes) -> ActivationReport:
        """Commit the staged adoption on this rank and agree with the other ranks.

        EVERY step before the agreement collective (prepare, geometry check, commit,
        digest) is inside one failure protocol: a rank that fails anywhere still
        enters the all-gather with the FAILED sentinel, so its peers are never left
        inside the collective (2026-09-11 n16, review rounds 2-3). ``last_commit_
        succeeded`` tells the caller whether THIS rank's owner banks flipped (a
        torn box = some ranks committed, some did not)."""
        keys = tuple(spec.key for spec in keyframes)
        self.last_commit_succeeded = False
        # True from the moment the mutating call is entered: commit flips owner banks
        # BEFORE optimizer remapping and anchor allocation finish, so any exception out of
        # it may have left changed state (review round 4). Only failures that provably
        # precede this point leave the rank in a clean, continuable state.
        self.last_commit_may_have_mutated = False
        failure: BaseException | None = None
        committed: dict = {}
        try:
            if not keys:
                raise ValueError("install_locally received no keyframes")
            if self._prepared_keys is None:
                self.prepare(keys)
            elif tuple(self._prepared_keys) != keys:
                # A stale early-prepare (different block) must never commit.
                self.abort()
                self.prepare(keys)
            # Geometry coverage (r2 P0-8): the install set must be the FULL
            # block universe — every runtime x every adopted expert — not
            # whatever subset happened to arrive.
            resolved = {self.resolve_key(key) for key in keys}
            block_experts = {expert_id for _, expert_id in resolved}
            expected = {
                (runtime_index, expert_id)
                for runtime_index in range(len(self.coordinator.runtimes))
                for expert_id in block_experts
            }
            if resolved != expected:
                raise PromotionError(
                    "install set is not the full block universe: "
                    f"{len(resolved)} keys != {len(expected)} geometry keys"
                )
            self.last_commit_may_have_mutated = True
            committed = self.coordinator.commit_owner_adoption()
            self.last_commit_succeeded = True
        except Exception as exc:  # noqa: BLE001 - reach the all-gather first
            failure = exc
            try:
                self.coordinator.abort_owner_adoption()
            except Exception:  # noqa: BLE001
                pass
        self._prepared_keys = None
        digest = self.FAILED_DIGEST
        if failure is None:
            try:
                digest = self._digest(committed)
            except Exception as exc:  # noqa: BLE001 - a digest failure is a failure of this rank
                failure = exc
                digest = self.FAILED_DIGEST
        verdict = self._agree_digest(digest)
        if failure is not None:
            raise failure
        if verdict == "failed":
            raise RuntimeError("adopted owner install failed on another rank of this box")
        if verdict != "ok":
            raise RuntimeError(
                "adopted owner banks diverge across local ranks"
            )
        return ActivationReport(
            completed_step=int(self.completed_step()),
            installed_keys=keys,
            owner_buffers_bound=True,
            all_ranks_agree=True,
        )

    # -- agreement ---------------------------------------------------------
    def _digest(self, committed: dict[int, list[int]]) -> bytes:
        hasher = hashlib.sha256()
        for runtime_index in sorted(committed):
            runtime = self.coordinator.runtimes[runtime_index]
            state = runtime.state
            for expert_id in sorted(committed[runtime_index]):
                local_id = state.lid_of[int(expert_id)]
                hasher.update(f"{runtime_index}:{expert_id}".encode())
                matrices = [state.masters_up[local_id]]
                if runtime.has_gate:
                    matrices.append(state.masters_gate[local_id])
                matrices.append(state.masters_dn[local_id])
                for value in matrices:
                    hasher.update(
                        value.detach()
                        .float()
                        .cpu()
                        .contiguous()
                        .numpy()
                        .tobytes()
                    )
        return hasher.digest()

    FAILED_DIGEST = b"\xff" * 32  # sentinel a failed rank contributes so the collective completes

    def _all_ranks_agree(self, committed: dict[int, list[int]], *, failed: bool = False) -> str:
        digest = self.FAILED_DIGEST if failed else self._digest(committed)
        return self._agree_digest(digest)

    def _agree_digest(self, digest: bytes) -> str:
        """Every rank's 32-byte install digest, all-gathered: ``"ok"`` when identical,
        ``"failed"`` when any rank contributed the FAILED sentinel, ``"diverged"``
        otherwise. A failed rank still enters the collective (2026-09-11 n16)."""
        import torch
        import torch.distributed as dist

        failed = digest == self.FAILED_DIGEST
        if not (dist.is_available() and dist.is_initialized()):
            return "failed" if failed else "ok"
        group = self.process_group
        if dist.get_world_size(group) <= 1:
            return "failed" if failed else "ok"
        local = torch.frombuffer(bytearray(digest[:32]), dtype=torch.int64)
        gathered = [
            torch.zeros_like(local)
            for _ in range(dist.get_world_size(group))
        ]
        dist.all_gather(gathered, local, group=group)
        sentinel = torch.frombuffer(bytearray(self.FAILED_DIGEST), dtype=torch.int64)
        if any(bool(torch.equal(row, sentinel)) for row in gathered):
            return "failed"
        return "ok" if all(bool(torch.equal(row, gathered[0])) for row in gathered) else "diverged"


class ProductionPromotionHooks:
    """PromotionHooks backed by the REAL relay surface + adoption path.

    Relay-backed: fence probing/spread (PromotionRelaySurface), escrow
    (non-TTL pinned, identity-bound receipts), durable heads (term-
    monotonic authority store), CAS propose/activate
    (RelayAssignmentClient). Trainer-supplied callables cover the parts
    only the integration owns: bank observations, attestations, staging,
    keyframe serialization, and the local freeze/checkpoint-lock levers.

    Step-1 fencing note: the SERVER-side fence for the outgoing holder is
    the standing PENDING record, which exists only once the proposal
    lands (step 8) — server._pending_fenced_composers rejects from then
    through activation, covering the zombie-return window around the CAS.
    Step 1 therefore verifies relay reachability, freezes the slots
    LOCALLY, and takes the checkpoint lock; ``verify_fence_after_propose``
    is the post-CAS probe (and spreads the pending to every mirror)."""

    def __init__(
        self,
        *,
        surface,
        assignment_client,
        installer: AdoptionInstaller,
        bank_states: Callable[[], Iterable],
        relay_catalog: Callable[[], Iterable],
        peer_attestations: Callable[[], Iterable],
        stage_block: Callable[[Iterable], object],
        keyframe_payload: Callable[[object], bytes],
        freeze_slots: Callable[[tuple[int, ...]], None],
        unfreeze_slots: Callable[[], None],
        acquire_checkpoint_lock: Callable[[], bool],
        release_checkpoint_lock: Callable[[], None],
        escrow_quorum: int = 2,
        pending_digest: str = "",
    ) -> None:
        self.surface = surface
        self.assignment_client = assignment_client
        self.installer = installer
        # Live trigger (promotion_trigger): the coordinator already CAS'd
        # the PENDING record before this executor runs, so step 1 can
        # verify the REAL fence — every relay must serve exactly that
        # pending digest. Empty = the legacy pre-propose reachability
        # probe (the executor proposes later).
        self.pending_digest = str(pending_digest or "")
        # Keys this transaction escrowed; discard_staging releases exactly
        # these (a blanket release would also drop sibling escrow rows —
        # e.g. a handoff holder's warm owner state — that belong to
        # another party of the same promotion).
        self._escrowed_keys: list[str] = []
        # (escrow key, candidate digest) per row this transaction ASKED to pin:
        # the release is bound to the digest (a same-term contender's abort can
        # never delete the winner's pins -- 2026-09-23 review P0)
        self._escrowed_bound: list[tuple[str, str]] = []
        # Resource ownership of THIS attempt (review P0): "idle" before step 1,
        # "fenced" once the checkpoint lock was acquired (the freeze follows),
        # "acquire_failed" when another attempt holds the lock -- a failed
        # acquisition owns nothing and cleans up nothing.
        self.fence_state = "idle"
        self.staged = False
        self._bank_states = bank_states
        self._relay_catalog = relay_catalog
        self._peer_attestations = peer_attestations
        self._stage_block = stage_block
        self._keyframe_payload = keyframe_payload
        self._freeze_slots = freeze_slots
        self._unfreeze_slots = unfreeze_slots
        self._acquire_checkpoint_lock = acquire_checkpoint_lock
        self._release_checkpoint_lock = release_checkpoint_lock
        self.escrow_quorum = int(escrow_quorum)

    # -- step 1 ------------------------------------------------------------
    def fence_old_terms(self, slots_terms):
        if not self._acquire_checkpoint_lock():
            # another attempt (or a holder drain) owns the lock: nothing of
            # ours to discard, unfreeze or release -- its resources are ITS
            self.fence_state = "acquire_failed"
            raise PromotionError(
                "checkpoint mutual-exclusion lock unavailable"
            )
        self.fence_state = "fenced"
        slots = tuple(slot for slot, _term in slots_terms)
        self._freeze_slots(slots)
        acks = 0
        verdicts = self.surface.verify_pending_fence(self.pending_digest)
        for relay, verdict in verdicts.items():
            if self.pending_digest:
                # The standing PENDING is the server-side fence for the
                # outgoing holder: only a relay serving THAT digest has
                # it (a relay with no/another pending is unfenced).
                if verdict is True:
                    acks += 1
            elif verdict is True or verdict is False:
                # Pre-propose there is no pending to match; the probe's
                # value here is reachability (False = reachable, no
                # pending).
                acks += 1
        return FenceReport(
            fenced_terms=tuple(slots_terms),
            relay_acks=acks,
            all_relays=acks == len(self.surface.stubs),
            checkpoint_lock=True,
            slots_frozen=slots,
        )

    def verify_fence_after_propose(self, pending_digest: str) -> dict:
        """Post-CAS: confirm + SPREAD the pending fence on every relay."""
        return self.surface.verify_pending_fence(pending_digest)

    # -- step 2 ------------------------------------------------------------
    def local_bank_states(self):
        return self._bank_states()

    def relay_catalog(self):
        return self._relay_catalog()

    def peer_attestations(self):
        return self._peer_attestations()

    # -- steps 4-6 ---------------------------------------------------------
    def stage_block(self, selections):
        self.staged = True
        return self._stage_block(selections)

    # -- step 7 ------------------------------------------------------------
    @staticmethod
    def escrow_key_for(spec) -> str:
        """Relay escrow key of one promotion keyframe: wire key + writer term."""
        return f"{spec.key}:t{int(spec.writer_term)}"

    def escrow_keyframes(self, keyframes, candidate_digest: str):
        receipts = []
        for spec in keyframes:
            # Escrow rows are write-once per (run, key) until released. A
            # higher-term retry (another candidate, a different term and
            # source composer) must never collide with the failed
            # attempt's pinned rows — which stay pinned by contract — so
            # the escrow key carries the writer term.
            escrow_key = self.escrow_key_for(spec)
            self._escrowed_keys.append(escrow_key)
            self._escrowed_bound.append((escrow_key, str(candidate_digest)))
            relay_receipts = self.surface.escrow(
                escrow_key,
                self._keyframe_payload(spec),
                {
                    "assignment_digest": str(candidate_digest),
                    "writer_term": int(spec.writer_term),
                    "base_version": int(spec.target_base),
                    "scale_version": int(spec.target_scale),
                    "restart_watermark": int(spec.restart_watermark),
                    "master_digest": str(spec.master_digest),
                    "checksum": str(spec.checksum),
                },
                quorum=self.escrow_quorum,
            )
            receipts.append(
                EscrowReceipt(
                    key=spec.key,
                    cid=relay_receipts[0].cid,
                    replicas=len(relay_receipts),
                    checksum=spec.checksum,
                    assignment_digest=str(candidate_digest),
                    writer_term=int(spec.writer_term),
                    base_version=int(spec.target_base),
                    scale_version=int(spec.target_scale),
                    restart_watermark=int(spec.restart_watermark),
                    master_digest=str(spec.master_digest),
                )
            )
        return receipts

    # -- step 8 ------------------------------------------------------------
    def propose_assignment(self, candidate, intent):
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21, J §8.8 mount
        return self.assignment_client.propose(candidate, intent)

    def persist_head(self, key: str, record_json: str) -> None:
        # The machine's PromotionHeadRecord names its term ``term``; the
        # relay store's term-monotonic upsert reads ``writer_term`` (an
        # unparseable record is refused and the standing row returned,
        # which the compare below would report as a lost race). Stamp the
        # store's field without touching the machine's record.
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21, J §8.8 mount
        import json as _json

        try:
            record = _json.loads(record_json)
        except (TypeError, ValueError) as exc:
            raise PromotionError(f"promotion head for {key} is not JSON: {exc}") from exc
        if "writer_term" not in record:
            record["writer_term"] = int(record["term"])
        stamped = _json.dumps(record, sort_keys=True)
        standing = self.surface.put_heads({key: stamped})
        if standing.get(key) != stamped:
            raise PromotionError(
                f"promotion head for {key} lost the term race: the "
                "authority kept a different standing record"
            )

    def activate_assignment(self, digest: str, completed_step: int) -> None:
        from mesh.control.services import require_static_authority
        require_static_authority()  # A1 I-05 / AT-21, J §8.8 mount
        self.assignment_client.activate(digest, completed_step)

    def install_locally(self, keyframes):
        return self.installer.install_locally(keyframes)

    # -- cleanup -----------------------------------------------------------
    def discard_staging(self) -> None:
        if self.fence_state == "acquire_failed":
            # this attempt never fenced, staged or escrowed anything: aborting the
            # installer would discard ANOTHER attempt's staged adoption
            return
        self.installer.abort()
        bound, self._escrowed_bound = self._escrowed_bound, []
        self._escrowed_keys = []
        release_bound = getattr(self.surface, "release_escrow_bound", None)
        for key, digest in bound:
            try:
                if release_bound is not None and digest:
                    release_bound(key, digest)
                else:
                    self.surface.release_escrow(key)
            except Exception:  # noqa: BLE001 -- release is best-effort cleanup
                pass

    def release_fences(self) -> None:
        if self.fence_state == "acquire_failed":
            # never acquired: the lock and the frozen keys belong to another attempt
            return
        self.fence_state = "released"
        self._unfreeze_slots()
        self._release_checkpoint_lock()
