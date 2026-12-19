"""Failing-first tests for S45 Item 3: incremental hard-linked local checkpoints & 333a447e5 compat.

Proves:
1. Unchanged content-addressed 64-hex chunks between consecutive local checkpoints
   are POSIX hard-linked (`st_ino` identical, 0 bytes rewritten), while mutated
   chunks are written fresh.
2. Pruning an older checkpoint (`keep_count=2`) leaves hard-linked chunks in
   surviving checkpoints intact and fully restorable.
3. Checkpoints written in the exact `333a447e5` format (full unlinked chunks,
   legacy `latest.json` without S45 fields) restore cleanly with both fast and
   legacy restore modes, and serve as a hardlink base for subsequent checkpoints.
4. Kill switch `MESH_CKPT_INCREMENTAL_HARDLINK=0` disables hard-linking and
   `CHECKPOINT_INCREMENTAL_CONFIG` is logged at writer startup.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.backends.spark_gb10 import checkpoint as ckpt
from mesh.backends.spark_gb10.backend import BackendContext, LearnerBindings
from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter
from mesh.runtime.fleet_formats import tensors as F
from mesh.runtime.fleet_formats.spark_checkpoint import CheckpointBundle


def _make_model_bindings(seed: int = 41):
    torch.manual_seed(seed)

    class _Mod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p0 = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
            self.p1 = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
            self.p2 = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
            self.p3 = torch.nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))

    model = _Mod()
    opt = SimpleNamespace(state_dict=lambda: {"step": seed}, load_state_dict=lambda s: None)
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
    return bindings, ctx, specs


def _save_via_writer(writer: AsyncLocalCheckpointWriter, bindings, ctx, step: int, tokens: int) -> Path:
    assert writer.begin(step=step, tokens=tokens) is True
    step_dir = writer.root_dir / f"step_{step:06d}_{tokens}"
    bundle = ckpt.save(
        bindings,
        context=ctx,
        directory=step_dir,
        steps=step,
        tokens=tokens,
        elapsed_ns=step * 100,
        put_chunk=writer.enqueue_chunk,
        write_manifest=False,
    )
    writer.finish(
        manifest_bytes=bundle.manifest,
        digest_hex=bundle.digest.hex(),
        meta_payload={"binding": {"run_id": ctx.run_id}, "steps": step, "tokens": tokens, "trunk_versions": {}},
        data_cursor={"batch_seq": step},
    )
    assert writer.wait_idle(timeout=10.0) is True
    assert writer.last_error is None
    return step_dir


def test_incremental_hardlink_reuses_unchanged_inodes_and_survives_pruning(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("MESH_CKPT_INCREMENTAL_HARDLINK", "1")
    bindings, ctx, specs = _make_model_bindings(seed=41)
    root = tmp_path / "ckpts"
    writer = AsyncLocalCheckpointWriter(root_dir=root, min_free_bytes=0, keep_count=2, fsync_fn=lambda _fd: None)
    try:
        d1 = _save_via_writer(writer, bindings, ctx, step=10, tokens=655360)
        chunks_1 = {p.name: p.stat().st_ino for p in d1.iterdir() if len(p.name) == 64}
        assert len(chunks_1) == 4

        # Mutate ONLY p0; p1, p2, p3 are unchanged and MUST be hard-linked!
        with torch.no_grad():
            bindings.model.p0.add_(2.5)
        d2 = _save_via_writer(writer, bindings, ctx, step=20, tokens=1310720)
        chunks_2 = {p.name: p.stat().st_ino for p in d2.iterdir() if len(p.name) == 64}
        shared = set(chunks_1) & set(chunks_2)
        assert len(shared) == 3, f"expected 3 unchanged chunks, got {len(shared)}"
        for digest in shared:
            assert chunks_1[digest] == chunks_2[digest], (
                f"unchanged chunk {digest[:12]} was rewritten instead of hard-linked "
                f"(ino1={chunks_1[digest]} != ino2={chunks_2[digest]})"
            )
        out = capsys.readouterr().out
        assert "CHECKPOINT_INCREMENTAL_CONFIG " in out
        assert '"chunks_hardlinked": 3' in out

        # Save a 3rd checkpoint -> prunes d1 (keep_count=2). Surviving d2 & d3 must still restore!
        with torch.no_grad():
            bindings.model.p0.add_(1.0)
        expected_p0 = bindings.model.p0.detach().clone()
        expected_p3 = bindings.model.p3.detach().clone()
        d3 = _save_via_writer(writer, bindings, ctx, step=30, tokens=1966080)
        assert not d1.exists(), "expected oldest checkpoint d1 to be pruned"
        assert d2.is_dir() and d3.is_dir()

        with torch.no_grad():
            for p in bindings.model.parameters():
                p.zero_()
        bundle3 = CheckpointBundle.open(d3)
        backend = SimpleNamespace(
            context=ctx,
            bindings=bindings,
            specs=specs,
            _model_state_layout_only=lambda: None,
            permission=None,
        )
        ckpt.restore(backend, bundle3, SimpleNamespace(digest=bundle3.digest), progress_interval_s=0.0)
        assert torch.equal(bindings.model.p0, expected_p0)
        assert torch.equal(bindings.model.p3, expected_p3)
    finally:
        writer.close(timeout_s=5.0)


def test_legacy_333a447e5_checkpoint_restores_and_supports_incremental_successor(tmp_path: Path, monkeypatch):
    """Verify exact 333a447e5-format checkpoint restores cleanly and can be hard-linked by new checkpoints."""
    bindings, ctx, specs = _make_model_bindings(seed=55)
    expected_state = {k: v.detach().clone() for k, v in bindings.model.state_dict().items()}
    root = tmp_path / "ckpts_legacy"
    legacy_dir = root / "step_000135_8326128"

    # Write a legacy 333a447e5-style checkpoint with all S45 write optimizations OFF.
    monkeypatch.setenv("MESH_CKPT_NONBLOCKING_WRITE", "0")
    monkeypatch.setenv("MESH_CKPT_INCREMENTAL_HARDLINK", "0")
    legacy_bundle = ckpt.save(
        bindings,
        context=ctx,
        directory=legacy_dir,
        steps=135,
        tokens=8326128,
        elapsed_ns=999,
    )
    (legacy_dir / "data_cursor.json").write_text(json.dumps({"batch_seq": 135}), encoding="utf-8")
    (root / "latest.json").write_text(
        json.dumps(
            {
                "binding": {"run_id": ctx.run_id},
                "dir": str(legacy_dir),
                "digest_hex": legacy_bundle.digest.hex(),
                "steps": 135,
                "tokens": 8326128,
                "data_cursor": {"batch_seq": 135},
                "trunk_versions": {},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    # Restore the 333a447e5 checkpoint with S45 fast restore ON (and also verify kill-switch OFF).
    backend = SimpleNamespace(
        context=ctx,
        bindings=bindings,
        specs=specs,
        _model_state_layout_only=lambda: None,
        permission=None,
    )
    for fast_flag in ("1", "0"):
        monkeypatch.setenv("MESH_CKPT_FAST_RESTORE", fast_flag)
        with torch.no_grad():
            for p in bindings.model.parameters():
                p.zero_()
        reopened = CheckpointBundle.open(legacy_dir)
        ckpt.restore(backend, reopened, SimpleNamespace(digest=reopened.digest), progress_interval_s=0.0)
        for k, expected in expected_state.items():
            assert torch.equal(bindings.model.state_dict()[k], expected)

    # Now enable S45 incremental hard-linking and verify next checkpoint hard-links from 333a447e5 dir!
    monkeypatch.setenv("MESH_CKPT_NONBLOCKING_WRITE", "1")
    monkeypatch.setenv("MESH_CKPT_INCREMENTAL_HARDLINK", "1")
    legacy_inodes = {p.name: p.stat().st_ino for p in legacy_dir.iterdir() if len(p.name) == 64}
    with torch.no_grad():
        bindings.model.p0.add_(3.0)
    writer = AsyncLocalCheckpointWriter(root_dir=root, min_free_bytes=0, keep_count=2, fsync_fn=lambda _fd: None)
    try:
        next_dir = _save_via_writer(writer, bindings, ctx, step=150, tokens=9200000)
        next_inodes = {p.name: p.stat().st_ino for p in next_dir.iterdir() if len(p.name) == 64}
        shared = set(legacy_inodes) & set(next_inodes)
        assert len(shared) == 3
        for d in shared:
            assert legacy_inodes[d] == next_inodes[d]
    finally:
        writer.close(timeout_s=5.0)


def test_kill_switch_disables_incremental_hardlinking(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("MESH_CKPT_INCREMENTAL_HARDLINK", "0")
    bindings, ctx, _ = _make_model_bindings(seed=67)
    root = tmp_path / "ckpts_off"
    writer = AsyncLocalCheckpointWriter(root_dir=root, min_free_bytes=0, keep_count=2, fsync_fn=lambda _fd: None)
    try:
        d1 = _save_via_writer(writer, bindings, ctx, step=1, tokens=100)
        d2 = _save_via_writer(writer, bindings, ctx, step=2, tokens=200)
        i1 = {p.name: p.stat().st_ino for p in d1.iterdir() if len(p.name) == 64}
        i2 = {p.name: p.stat().st_ino for p in d2.iterdir() if len(p.name) == 64}
        assert set(i1) == set(i2)
        for d in i1:
            assert i1[d] != i2[d], "expected separate inodes when MESH_CKPT_INCREMENTAL_HARDLINK=0"
        out = capsys.readouterr().out
        assert '"incremental_hardlink": false' in out
    finally:
        writer.close(timeout_s=5.0)
