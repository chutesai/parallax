"""The gdn2c gather lane must ship opaque bytes at 1x, not widened 4x.

The canonical cross-node mirror hands the backbone an ALREADY-PACKED byte
buffer (bf16 PowerSGD factors + framing). The legacy gather path converted
that uint8 tensor to float32 for the wire, so every payload byte cost four
bytes up AND four bytes per contributor down -- measured live on c32-atlas-f
as the dominant WAN lane (50.74MB relay objects for 12.686MB of payload).

These tests pin the "u8" opaque wire end-to-end over real gRPC, plus the
mixed-version property that makes the rollout safe: a round whose packets
arrived under BOTH encodings still commits bit-identical logical bytes,
because byte values are integral 0..255 under either dtype.
"""

from __future__ import annotations

import struct
import threading

import numpy as np
import pytest
import torch

from mesh.runtime.backbone.aggregate import (
    GatherAccumulator,
    MergeError,
    decode_payload,
    encode_payload,
)
from mesh.runtime.backbone.client import BackboneRDACollective

from .test_backbone import Fleet


def _bytes_for(seed: int, n: int = 4096) -> bytes:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()


# --------------------------------------------------------------------- codec


def test_u8_codec_roundtrips_exact_bytes():
    raw = _bytes_for(0)
    decoded = decode_payload(raw, "u8")
    assert decoded.dtype == np.uint8
    assert encode_payload(decoded, "u8") == raw
    # f32 values holding integral bytes (a legacy peer's widened packet)
    # encode back to the identical raw bytes.
    widened = decoded.astype(np.float32)
    assert encode_payload(widened, "u8") == raw


def test_gather_accumulator_preserves_u8_and_reconciles_mixed_packets():
    raw0, raw1 = _bytes_for(1), _bytes_for(2)
    acc = GatherAccumulator(len(raw0))
    acc.add(decode_payload(raw0, "u8"), composer_id=0)
    # Peer 1 ran the legacy code: its packet decoded as widened f32.
    acc.add(np.frombuffer(raw1, dtype=np.uint8).astype(np.float32),
            composer_id=1)
    assert acc.to_wire(dtype="u8") == raw0 + raw1
    # And a round pinned to the legacy dtype still serves the bytes as f32.
    legacy = decode_payload(acc.to_wire(dtype="f32"), "f32")
    assert legacy.astype(np.uint8).tobytes() == raw0 + raw1


def test_gather_partial_bytes_roundtrip_infers_u8_width():
    raw0, raw1 = _bytes_for(3), _bytes_for(4)
    acc = GatherAccumulator(len(raw0))
    acc.add(decode_payload(raw0, "u8"), composer_id=7)
    acc.add(decode_payload(raw1, "u8"), composer_id=2)
    back = GatherAccumulator.from_partial_bytes(acc.to_partial_bytes())
    assert back.contributors == {2, 7}
    assert back.to_wire(dtype="u8") == raw1 + raw0  # composer order
    # f32 partials still parse (width inference must not break legacy).
    f32 = GatherAccumulator(16)
    f32.add(np.arange(16, dtype=np.float32), composer_id=1)
    back32 = GatherAccumulator.from_partial_bytes(f32.to_partial_bytes())
    assert np.array_equal(back32.packets[1], np.arange(16, dtype=np.float32))


def test_gather_partial_with_torn_framing_is_refused():
    raw = _bytes_for(5)
    acc = GatherAccumulator(len(raw))
    acc.add(decode_payload(raw, "u8"), composer_id=0)
    blob = acc.to_partial_bytes()
    torn = blob[: len(blob) - 7]
    with pytest.raises((MergeError, ValueError)):
        GatherAccumulator.from_partial_bytes(torn)


def test_partial_header_still_frames_numel_and_count():
    # The partial format did not change; only width inference was added.
    raw = _bytes_for(6, n=128)
    acc = GatherAccumulator(128)
    acc.add(decode_payload(raw, "u8"), composer_id=3)
    numel, count = struct.unpack_from("<II", acc.to_partial_bytes(), 0)
    assert (numel, count) == (128, 1)


# ---------------------------------------------------------------- end-to-end


def _gather_lanes(fleet, specs, *, namespace="-gdn2c-g0-test"):
    conns = [fleet.connect(cid, region) for cid, region in specs]
    lanes = [
        BackboneRDACollective(
            c, world_size=len(specs), rank=i, deadline_s=60,
            round_namespace=namespace,
        )
        for i, c in enumerate(conns)
    ]
    return conns, lanes


def _run_gather(lanes, payloads, *, tag):
    world = len(lanes)
    tensors = [
        torch.frombuffer(bytearray(p), dtype=torch.uint8) for p in payloads
    ]
    outs = [
        [torch.zeros(len(payloads[0]), dtype=torch.uint8) for _ in range(world)]
        for _ in range(world)
    ]
    errors = []

    def go(i):
        try:
            lanes[i].all_gather(
                outs[i], tensors[i], round_tag=tag, allow_partial=True
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=90)
    assert not errors, f"gather failed: {errors}"
    return outs


def test_all_gather_u8_ships_raw_bytes_end_to_end(monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_GATHER_U8", "1")
    fleet = Fleet(["relay_c", "relay_d"], world_size=3, deadline_s=30.0)
    try:
        specs = [(0, "relay_c"), (1, "relay_d"), (2, "relay_d")]
        conns, lanes = _gather_lanes(fleet, specs)
        payloads = [_bytes_for(10 + i) for i in range(3)]
        outs = _run_gather(lanes, payloads, tag="b100")
        for i in range(3):
            for peer in range(3):
                assert bytes(outs[i][peer].numpy().tobytes()) == payloads[peer], (
                    f"node {i} slot {peer} bytes differ -- rank order or "
                    "codec broke"
                )
        # THE point: wire bytes are 1x payload up, contributors x payload
        # down -- not 4x. This is the measured wan_*_bytes.gdn2c meter.
        n = len(payloads[0])
        for i, conn in enumerate(conns):
            tx = conn.metrics.get("wan_tx_bytes.gdn2c", 0.0)
            rx = conn.metrics.get("wan_rx_bytes.gdn2c", 0.0)
            assert tx == n, f"node {i} tx {tx} != payload {n} (widened?)"
            assert rx == 3 * n, f"node {i} rx {rx} != 3x payload (widened?)"
    finally:
        fleet.close()


def test_fetch_committed_returns_exact_u8_bytes(monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_GATHER_U8", "1")
    fleet = Fleet(["solo"], world_size=2, deadline_s=30.0)
    try:
        specs = [(0, "solo"), (1, "solo")]
        conns, lanes = _gather_lanes(fleet, specs)
        payloads = [_bytes_for(20), _bytes_for(21)]
        _run_gather(lanes, payloads, tag="b104")
        # A late/fetch-only node must read back the exact committed bytes:
        # this is the drain/prober path (`fetch_committed`).
        probe_conn = fleet.connect(2, "solo")
        probe = BackboneRDACollective(
            probe_conn, world_size=2, rank=0, deadline_s=30,
            round_namespace="-gdn2c-g0-test",
        )
        blob = probe.fetch_committed("b104", wait_s=20.0)
        assert blob == payloads[0] + payloads[1]
    finally:
        fleet.close()


def test_kill_switch_restores_legacy_f32_widening(monkeypatch):
    """MESH_BACKBONE_GATHER_U8=0 must reproduce the old wire exactly --
    the escape hatch for a fleet whose relays predate the u8 dtype."""
    monkeypatch.setenv("MESH_BACKBONE_GATHER_U8", "0")
    fleet = Fleet(["solo"], world_size=2, deadline_s=30.0)
    try:
        specs = [(0, "solo"), (1, "solo")]
        conns, lanes = _gather_lanes(fleet, specs)
        payloads = [_bytes_for(30), _bytes_for(31)]
        outs = _run_gather(lanes, payloads, tag="b108")
        for i in range(2):
            for peer in range(2):
                assert bytes(outs[i][peer].numpy().tobytes()) == payloads[peer]
        n = len(payloads[0])
        for conn in conns:
            assert conn.metrics.get("wan_tx_bytes.gdn2c", 0.0) == 4 * n
    finally:
        fleet.close()


def test_float_gather_lanes_still_use_f32_wire(monkeypatch):
    """The outer rda_gather lane passes float tensors; u8 must not trigger."""
    monkeypatch.setenv("MESH_BACKBONE_GATHER_U8", "1")
    fleet = Fleet(["solo"], world_size=2, deadline_s=30.0)
    try:
        conns = [fleet.connect(i, "solo") for i in range(2)]
        lanes = [
            BackboneRDACollective(c, world_size=2, rank=i, deadline_s=60)
            for i, c in enumerate(conns)
        ]
        mine = [torch.full((64,), float(i + 1)) for i in range(2)]
        outs = [[torch.zeros(64) for _ in range(2)] for _ in range(2)]
        errors = []

        def go(i):
            try:
                # No round_tag: the lockstep invocation-counter path, whose
                # keys land on the outer lane's `rda_gather` wire meter.
                lanes[i].all_gather(outs[i], mine[i])
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=go, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=90)
        assert not errors, f"gather failed: {errors}"
        for i in range(2):
            for peer in range(2):
                assert torch.equal(outs[i][peer], mine[peer])
        for conn in conns:
            assert conn.metrics.get("wan_tx_bytes.rda_gather", 0.0) == 64 * 4
    finally:
        fleet.close()


def test_mixed_width_partial_ships_uniform_and_decodes():
    """Review finding: a partial holding one u8 and one f32-widened packet
    must serialize at ONE width or the receiving relay cannot infer the
    element size and excludes the whole region."""
    raw0, raw1 = _bytes_for(40), _bytes_for(41)
    acc = GatherAccumulator(len(raw0))
    acc.add(decode_payload(raw0, "u8"), composer_id=0)
    acc.add(np.frombuffer(raw1, dtype=np.uint8).astype(np.float32),
            composer_id=1)
    back = GatherAccumulator.from_partial_bytes(acc.to_partial_bytes())
    assert back.contributors == {0, 1}
    assert back.to_wire(dtype="u8") == raw0 + raw1
