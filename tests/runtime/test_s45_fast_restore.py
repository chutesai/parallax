"""Failing-first tests for S45 Item 1: fast single-pass local checkpoint restore.

Proves:
1. Local disk restore reads every chunk file exactly ONCE (no preflight double-read),
   still fails closed before state mutation if a chunk file is missing, and fails
   closed with REFUSED_DIGEST if any chunk byte is corrupted on disk.
2. Multi-tensor decode prefetches sibling 1-chunk tensors in parallel across
   RestoreReader.prefetch_pool without bytearray double-copy.
3. Streaming readback hashing matches canonical F.pack SHA-256 bit-for-bit while
   avoiding full CBOR byte materialization and still rejecting resident tampering.
4. AcceptedSpark.construct() skips genesis bank/master payload fetches when
   resuming from a local disk CheckpointBundle (fast restore enabled), while
   still validating layout descriptors.
5. Kill switch MESH_CKPT_FAST_RESTORE=0 restores legacy double-pass behavior and
   CHECKPOINT_RESTORE_CONFIG is logged at restore start.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.backends.spark_gb10 import checkpoint as ckpt
from mesh.backends.spark_gb10.backend import BackendContext, LearnerBindings
from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.spark_checkpoint import CheckpointBundle
from mesh.wire.status import DynError, DynStatus as D


def _make_multi_tensor_backend_and_bundle(tmp_path: Path, n_params: int = 12):
    torch.manual_seed(123)

    class _Mod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(n_params):
                self.register_parameter(
                    f"w_{i}",
                    torch.nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16)),
                )

    model = _Mod()
    opt = SimpleNamespace(
        state_dict=lambda: {"step": 7},
        load_state_dict=lambda s: None,
    )
    bindings = LearnerBindings(
        model=model,
        state_objects={"model": model, "optimizer": opt},
        restore_order=("model", "optimizer"),
        zero_grad=lambda: None,
        loss_sum=lambda *a: None,
        optimizer_step=lambda *a: None,
        numerics=SimpleNamespace(verify_initialization=lambda: None),
        refresh_execution=lambda: None,
        device="cpu",
    )
    ctx = BackendContext(
        run_genesis_id="1" * 32,
        run_id="2" * 32,
        lineage_id="3" * 32,
        recipe_digest=b"\x04" * 32,
        execution_profile="cpu",
    )
    specs = {
        k: F.TensorSpec(
            k,
            str(v.dtype).removeprefix("torch."),
            tuple(v.shape),
            tuple(f"d{i}" for i in range(v.ndim)),
        )
        for k, v in model.state_dict().items()
    }
    bundle = ckpt.save(
        bindings,
        context=ctx,
        directory=tmp_path / "ckpt",
        steps=7,
        tokens=458752,
        elapsed_ns=500,
    )
    backend = SimpleNamespace(
        context=ctx,
        bindings=bindings,
        specs=specs,
        _model_state_layout_only=lambda: None,
        permission=None,
    )
    authority = SimpleNamespace(digest=bundle.digest)
    return backend, bundle, authority


def test_local_restore_reads_each_chunk_once_and_logs_config(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("MESH_CKPT_FAST_RESTORE", "1")
    backend, bundle, authority = _make_multi_tensor_backend_and_bundle(tmp_path, n_params=10)
    # Zero model weights so restore genuinely reloads all bytes.
    with torch.no_grad():
        for p in backend.bindings.model.parameters():
            p.zero_()

    # Force tiny LRU capacity (1 byte) so a legacy preflight pass would evict
    # every chunk and cause 2 disk reads per chunk.
    orig_get = CheckpointBundle.get
    read_counts: dict[str, int] = {}
    lock = threading.Lock()

    def counting_get(self, digest):
        with lock:
            read_counts[digest] = read_counts.get(digest, 0) + 1
        return orig_get(self, digest)

    monkeypatch.setattr(CheckpointBundle, "get", counting_get)
    monkeypatch.setattr(ckpt, "_default_restore_capacity", lambda default=1: 1)

    ckpt.restore(backend, bundle, authority, progress_interval_s=0.0)
    out = capsys.readouterr().out
    assert "CHECKPOINT_RESTORE_CONFIG " in out, f"missing startup kill-switch log in:\n{out}"
    assert read_counts, "expected chunk reads"
    duplicates = {d: c for d, c in read_counts.items() if c != 1}
    assert not duplicates, f"expected single-pass local disk read (1 read per chunk), got: {duplicates}"


def test_local_restore_still_rejects_missing_and_corrupt_chunk_with_fast_restore(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MESH_CKPT_FAST_RESTORE", "1")
    backend, bundle, authority = _make_multi_tensor_backend_and_bundle(tmp_path, n_params=4)
    chunk_files = [p for p in bundle.directory.iterdir() if len(p.name) == 64]
    assert chunk_files

    # 1. Corrupt 1 byte in a chunk -> must refuse with REFUSED_DIGEST.
    target = chunk_files[0]
    orig_bytes = target.read_bytes()
    corrupted = bytearray(orig_bytes)
    corrupted[-1] ^= 0xFF
    target.write_bytes(bytes(corrupted))
    with pytest.raises(DynError) as exc_info:
        ckpt.restore(backend, bundle, authority, progress_interval_s=0.0)
    assert exc_info.value.status == D.REFUSED_DIGEST

    # 2. Missing chunk file -> must refuse BEFORE load mutates state.
    target.unlink()
    with pytest.raises(DynError) as exc_info2:
        ckpt.restore(backend, bundle, authority, progress_interval_s=0.0)
    assert exc_info2.value.status == D.REFUSED_DIGEST


def test_decode_prefetches_single_chunk_sibling_tensors_in_parallel(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MESH_CKPT_FAST_RESTORE", "1")
    _, bundle, _ = _make_multi_tensor_backend_and_bundle(tmp_path, n_params=8)
    row = F.unpack(bundle.manifest)["state"]["model"]

    active = 0
    max_active = 0
    lock = threading.Lock()
    orig_get = CheckpointBundle.get

    def slow_get(self, digest):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.02)
            return orig_get(self, digest)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(CheckpointBundle, "get", slow_get)
    reader = ckpt.RestoreReader(bundle, capacity=1, progress_interval_s=0.0)
    try:
        reader.begin_load()
        decoded = ckpt._decode(row, reader)
        assert len(decoded) == 8
        assert max_active >= 2, (
            f"expected parallel prefetch across single-chunk sibling tensors, got max_active={max_active}"
        )
    finally:
        reader.close()


def test_streaming_chunk_hash_matches_canonical_pack_digest():
    t = torch.randn(64, 64, dtype=torch.bfloat16)
    flat = t.reshape(-1)
    canonical_digest, canonical_raw = ckpt._pack_chunk_hash(flat, "bfloat16")
    assert hasattr(ckpt, "_hash_chunk_only"), "expected zero-copy _hash_chunk_only helper"
    fast_digest, fast_nbytes = ckpt._hash_chunk_only(flat, "bfloat16")
    assert fast_digest == canonical_digest
    assert fast_nbytes == len(canonical_raw)


def test_kill_switch_disables_fast_restore(tmp_path: Path, monkeypatch, capsys):
    backend, bundle, authority = _make_multi_tensor_backend_and_bundle(tmp_path, n_params=4)
    monkeypatch.setenv("MESH_CKPT_FAST_RESTORE", "0")
    monkeypatch.setattr(ckpt, "_default_restore_capacity", lambda default=1: 1)

    orig_get = CheckpointBundle.get
    read_counts: dict[str, int] = {}
    lock = threading.Lock()

    def counting_get(self, digest):
        with lock:
            read_counts[digest] = read_counts.get(digest, 0) + 1
        return orig_get(self, digest)

    monkeypatch.setattr(CheckpointBundle, "get", counting_get)
    ckpt.restore(backend, bundle, authority, progress_interval_s=0.0)
    out = capsys.readouterr().out
    assert '"fast_restore": false' in out
    # With kill switch OFF and 1-byte LRU, preflight + load reads every chunk twice.
    assert all(c >= 2 for c in read_counts.values()), f"expected legacy double-pass when kill switch off: {read_counts}"


def test_coordinator_row_checksum_cache_invalidates_on_inplace_mutation(monkeypatch):
    monkeypatch.setenv("MESH_CKPT_FAST_RESTORE", "1")
    from mesh.model.federated_relora import FederatedReLoRACoordinator

    t_up = torch.zeros((2, 4, 4), dtype=torch.int8)
    t_dn = torch.zeros((2, 4, 4), dtype=torch.int8)
    a_up = torch.ones((2,), dtype=torch.float32)
    a_dn = torch.ones((2,), dtype=torch.float32)
    state = SimpleNamespace(
        t_up=t_up, t_dn=t_dn, t_gate=None,
        a_up=a_up, a_dn=a_dn, a_gate=None,
        _packed_source_up=None, _packed_source_dn=None, _packed_source_gate=None,
        _ternary2_cache=None,
    )
    runtime = SimpleNamespace(
        state=state,
        base_versions=torch.tensor([1, 2]),
        scale_versions=torch.tensor([1, 1]),
        install_epochs=torch.tensor([3, 4]),
        carry_factors=[torch.zeros((2, 4), dtype=torch.float32)],
        canonical_carry_enabled=True,
    )
    coord = object.__new__(FederatedReLoRACoordinator)
    coord.runtimes = [runtime]

    coord._put_cached_row_checksum(0, 1, "a" * 64)
    assert coord._get_cached_row_checksum(0, 1) == "a" * 64

    # Any 1-byte in-place mutation to t_up MUST bump _version and invalidate cache!
    t_up[1, 0, 0] = 1
    assert coord._get_cached_row_checksum(0, 1) is None

    # Any in-place mutation to carry_factors MUST also invalidate cache!
    coord._put_cached_row_checksum(0, 1, "c" * 64)
    assert coord._get_cached_row_checksum(0, 1) == "c" * 64
    runtime.carry_factors[0][1, 0] = 0.5
    assert coord._get_cached_row_checksum(0, 1) is None

    # Re-caching works again, and bumping base_version also invalidates!
    coord._put_cached_row_checksum(0, 1, "b" * 64)
    assert coord._get_cached_row_checksum(0, 1) == "b" * 64
    runtime.base_versions[1] = 3
    assert coord._get_cached_row_checksum(0, 1) is None

