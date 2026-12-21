"""The Mac export under a sealed ``model.join_transport`` with ``bank-copy-derived`` does not store an
expert's int8 codes: the row keeps their content ids, the joiner decodes the row's own pair stream,
cuts it into the same chunks and uses them only if every content id is the one the row names.

Real here: the export writer (``NativeExportWriter``: the same tree, chunking and content ids as a
genesis export), the row reader (``NativeTensorReader``), the existing pair packer
(``mesh.runtime.fleet_owner.pair8_pack`` through ``pair8_bytes``), and one expert at production width
(7168 x 2048 codes per direction).  Not real: the rest of a Mac export and the MLX session that
installs the row (``mesh/participant/backends/mlx_native/session.py``, which still checks the pair
stream against the codes and the expert's state checksum; it is not changed and not run here).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from mesh.runtime.fleet_formats.tensors import TensorBytes, unpack
from mesh.runtime.fleet_native_publish import NativeExportWriter
from mesh.wire import ids
from mesh.wire.status import DynError

INTER, D_IN = 7168, 2048                         # production width of one expert


def _obeying_codes(seed: int, count: int) -> bytes:
    rng = np.random.default_rng(seed)
    groups = count // 8
    block = np.zeros((groups, 4, 2), dtype=np.int8)
    for _ in range(2):
        block[np.arange(groups), rng.integers(0, 4, groups)] = rng.integers(-1, 2, (groups, 2))
    return block.tobytes()


class _Store:
    def __init__(self):
        self.blobs = {}

    def put(self, raw):
        cid = ids.cid(raw)
        self.blobs[cid] = raw
        return cid


def _artifacts(writer, store, reads):
    def read(cid):
        assert cid in writer.payloads, "the reader asked for a payload the export does not have"
        size, index = writer.payloads[cid]
        from mesh.wire import cbor
        parts = cbor.decode(store.blobs[index])["parts"]
        raw = b"".join(store.blobs[part] for part in parts)
        assert ids.cid(raw) == cid and len(raw) == size
        reads.append(cid)
        return raw

    return SimpleNamespace(value=dict(payloads=dict(writer.payloads)), read=read,
                           read_value=lambda cid: unpack(read(cid)))


@pytest.fixture(scope="module")
def expert():
    from mesh.participant.backends.mlx_native.codec import pair8_bytes
    codes = {"up": _obeying_codes(1, INTER * D_IN), "down": _obeying_codes(2, D_IN * INTER)}
    return SimpleNamespace(
        codes={"up": TensorBytes("int8", (INTER, D_IN), codes["up"]),
               "down": TensorBytes("int8", (D_IN, INTER), codes["down"])},
        pair8={direction: pair8_bytes(raw) for direction, raw in codes.items()},     # the existing packer
        scales=TensorBytes("float32", (2,), np.array([0.5, 0.25], dtype="<f4").tobytes()))


def test_pair_stream_decoder_inverts_the_existing_packer_at_production_width(expert):
    from mesh.runtime.fleet_formats import ternary_chunk as T
    for direction in ("up", "down"):
        stream = expert.pair8[direction]
        assert len(stream) == (INTER * D_IN // 8 * 9 + 7) // 8
        assert T.pair_stream_to_int8(stream, INTER * D_IN) == expert.codes[direction].data
        assert T.int8_to_pair_stream(expert.codes[direction].data) == stream
    with pytest.raises(T.TernaryChunkError):
        T.pair_stream_to_int8(expert.pair8["up"][:-1], INTER * D_IN)
    high = bytearray(expert.pair8["up"])
    high[0], high[1] = 0xFF, high[1] | 0x01               # first symbol 511: not a symbol of the packer
    with pytest.raises(T.TernaryChunkError):
        T.pair_stream_to_int8(bytes(high), INTER * D_IN)
    assert T.int8_to_pair_stream(np.ones(64, dtype=np.int8).tobytes()) is None, "breaks the pair rule: no plain stream"


def test_export_keeps_the_content_ids_of_the_codes_and_not_their_bytes(expert):
    from mesh.runtime import fleet_native_producer as P
    plain_store, plain = _Store(), None
    plain = NativeExportWriter(plain_store.put)
    plain_row = plain.tree(dict(codes=expert.codes, pair8=expert.pair8, scales=expert.scales), inline_bytes=1024)

    store = _Store()
    writer = NativeExportWriter(store.put)
    codes = {d: P._codes_reference(writer, expert.codes[d], expert.pair8[d]) for d in ("up", "down")}
    row = dict(writer.tree(dict(pair8=expert.pair8, scales=expert.scales), inline_bytes=1024), codes=codes)
    assert row == plain_row, "the row a joiner reads must be the base row, content ids of the codes included"
    code_cids = [cid for d in ("up", "down") for cid in row["codes"][d]["__native_tensor_v1__"]["chunks"]]
    assert len(code_cids) == 8 and not any(cid in writer.payloads for cid in code_cids)
    assert set(code_cids) <= set(plain.payloads)
    saved = sum(plain.payloads[cid][0] for cid in code_cids)
    assert saved >= 2 * INTER * D_IN and sum(len(v) for v in expert.pair8.values()) < 0.1407 * saved

    other = TensorBytes("int8", (INTER, D_IN), _obeying_codes(3, INTER * D_IN))
    with pytest.raises(DynError, match="expert codes are not the decoded pair stream"):
        P._codes_reference(writer, other, expert.pair8["up"])


def test_joiner_derives_the_codes_and_reads_no_code_payload(expert):
    from mesh.runtime import fleet_native_producer as P
    from mesh.runtime.fleet_native_export import NativeTensorReader, _derived_code_chunks
    store, reads = _Store(), []
    writer = NativeExportWriter(store.put)
    codes = {d: P._codes_reference(writer, expert.codes[d], expert.pair8[d]) for d in ("up", "down")}
    row = dict(writer.tree(dict(pair8=expert.pair8, scales=expert.scales), inline_bytes=1024), codes=codes)
    row = unpack(__import__("mesh.runtime.fleet_formats.tensors", fromlist=["pack"]).pack(row))   # as received
    artifacts = _artifacts(writer, store, reads)

    # Base reader: a tensor whose chunks are not payloads is refused, as before.
    base = NativeTensorReader(artifacts)
    with pytest.raises(DynError, match="REFUSED_BINDING"):
        base.tree(row)

    reader = NativeTensorReader(artifacts)
    reader.derived_codes = True
    values = _derived_code_chunks(row)
    data = reader.tree(row, values=values)
    assert data["codes"]["up"] == expert.codes["up"] and data["codes"]["down"] == expert.codes["down"]
    assert data["pair8"] == expert.pair8 and reads == [], "nothing of the codes may be fetched"

    # A row whose pair stream is not that of the codes it names: refused, nothing installed.
    forged = dict(row, pair8=dict(row["pair8"], up=row["pair8"]["down"]))
    with pytest.raises(DynError, match="derived expert codes differ from the export"):
        _derived_code_chunks(forged)
    # Only int8 tensors may be absent: a float tensor without payloads is still refused.
    scales = dict(dtype="float32", shape=(2,), chunks=(ids.cid(b"not in the export"),))
    with pytest.raises(DynError, match="REFUSED_BINDING"):
        reader.layout(scales)


def test_learner_refuses_a_mac_export_whose_transport_does_not_match_the_sealed_key():
    from mesh.runtime.fleet_native_export import mlx_export
    keys = ("kind", "export", "tensors", "experts", "optimizer", "documents", "rates", "bookkeeping")

    def attempt(extra_keys, model_extra):
        descriptor = {k: b"" for k in keys + extra_keys}
        descriptor["kind"] = "mlx-main-v1"
        artifacts = SimpleNamespace(value=dict(descriptor=descriptor), run=dict(model=dict(v=1, **model_extra)),
                                    read_value=lambda cid: None)
        with pytest.raises(DynError) as caught:
            mlx_export(artifacts)
        return str(caught.value)

    assert "REFUSED_BINDING" in attempt(("transport",), {})                                   # not sealed
    assert "REFUSED_BINDING" in attempt((), dict(join_transport="bank-copy-derived"))          # sealed, absent
    assert "REFUSED_BINDING" in attempt(("transport",), dict(join_transport="ternary-mixed"))   # not a Mac feature
    # Sealed and present: the descriptor check passes and the transport document itself is compared.
    assert "transport differs" in attempt(("transport",), dict(join_transport="bank-copy-derived"))
