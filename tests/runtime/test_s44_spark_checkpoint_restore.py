"""Failing-first tests for S44 Item 3b: spark_gb10 checkpoint restore parallel prefetch & progress rate accuracy."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.backends.spark_gb10 import checkpoint as ckpt
from mesh.backends.spark_gb10.backend import BackendContext, LearnerBindings
from mesh.runtime.fleet_formats import tensors as F


def _make_small_backend_and_bundle(tmp_path: Path):
    torch.manual_seed(42)

    class _Mod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w0 = torch.nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16))
            self.w1 = torch.nn.Parameter(torch.randn(128, 128, dtype=torch.bfloat16))

    model = _Mod()
    opt = SimpleNamespace(
        state_dict=lambda: {"step": 3},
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
        k: F.TensorSpec(k, str(v.dtype).removeprefix("torch."), tuple(v.shape), tuple(f"d{i}" for i in range(v.ndim)))
        for k, v in model.state_dict().items()
    }
    bundle = ckpt.save(bindings, context=ctx, directory=tmp_path / "ckpt", steps=3, tokens=12288, elapsed_ns=100)
    backend = SimpleNamespace(
        context=ctx,
        bindings=bindings,
        specs=specs,
        _model_state_layout_only=lambda: None,
        permission=None,
    )
    authority = SimpleNamespace(digest=bundle.digest)
    return backend, bundle, authority


def test_restore_reader_resets_bytes_done_on_begin_load_and_reuses_prefetch_pool(tmp_path: Path):
    _, bundle, _ = _make_small_backend_and_bundle(tmp_path)
    row = F.unpack(bundle.manifest)["state"]
    reader = ckpt.RestoreReader(bundle, bytes_total=1024, progress_interval_s=0.0)
    try:
        ckpt._validate(row, reader)
        assert reader._bytes_done > 0
        reader.begin_load()
        assert reader._bytes_done == 0, (
            f"begin_load() must reset _bytes_done to avoid >100% pct, got {reader._bytes_done}"
        )
        assert hasattr(reader, "prefetch_pool"), "RestoreReader must provide a reusable prefetch_pool"
    finally:
        close = getattr(reader, "close", None)
        if callable(close):
            close()


def test_restore_readback_progress_rate_uses_readback_elapsed_not_total_restore_elapsed(
    tmp_path: Path, monkeypatch, capsys
):
    backend, bundle, authority = _make_small_backend_and_bundle(tmp_path)

    # Simulate a slow load phase (+500s) followed by a fast readback phase (+0.5s).
    clock = [1000.0]

    def fake_monotonic():
        return clock[0]

    orig_load = backend.bindings.state_objects["model"].load_state_dict

    def slow_load(sd):
        clock[0] += 500.0
        return orig_load(sd)

    backend.bindings.state_objects["model"].load_state_dict = slow_load

    orig_tree = ckpt._tree

    def tick_tree(value, put, cache=None, *, pool=None, _pipeline=None):
        def ticking_put(digest, raw):
            clock[0] += 0.25
            return put(digest, raw)
        return orig_tree(value, ticking_put, cache, pool=pool, _pipeline=_pipeline)

    import time
    monkeypatch.setattr(time, "monotonic", fake_monotonic)
    monkeypatch.setattr(ckpt, "_tree", tick_tree)

    ckpt.restore(backend, bundle, authority, progress_interval_s=0.1)
    out = capsys.readouterr().out
    readback_events = [
        json.loads(line)
        for line in out.splitlines()
        if '"checkpoint_restore_progress"' in line and '"readback:' in line
    ]
    assert readback_events, f"expected readback progress events, got:\n{out}"
    # With ~0.5s readback elapsed (not 500.5s total!), elapsed_s for readback rate must be << 50s.
    ev = readback_events[-1]
    expected_min_rate = (ev["bytes_done"] / float(1 << 20)) / 5.0
    assert ev["rate_mib_s"] >= expected_min_rate, (
        f"readback rate_mib_s={ev['rate_mib_s']} appears divided by total restore time instead of readback elapsed ({ev})"
    )
