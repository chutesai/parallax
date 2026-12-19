"""Failing-first tests for S37 Item 3: fast bounded-memory parallel checkpoint & SIGKILL crash safety.

Proves:
1. spark_gb10.checkpoint.save() runs chunk packing/SHA-256 across worker threads
   for both multi-chunk and sub-chunk tensors while producing bit-identical
   manifest digest and chunk bytes to serial saving.
2. AsyncLocalCheckpointWriter writes & fdatasyncs chunks in parallel across
   io_workers (with max_queue_items > 2 and strict max_queue_bytes RAM cap),
   and never writes manifest.cbor or promotes latest.json until every chunk
   write has completed and succeeded.
3. A real SIGKILL mid-checkpoint leaves latest.json atomically pointing at the
   previous complete checkpoint, which passes full digest + chunk restore.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from mesh.backends.spark_gb10 import checkpoint as ckpt
from mesh.backends.spark_gb10.backend import BackendContext, LearnerBindings
from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter
from mesh.runtime.fleet_formats.spark_checkpoint import CheckpointBundle


def _make_bindings(seed: int = 0):
    torch.manual_seed(seed)

    class _Mod(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for i in range(12):
                self.register_parameter(f"w_{i}", torch.nn.Parameter(torch.randn(256, 256, dtype=torch.bfloat16)))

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
    return bindings, ctx


def test_checkpoint_save_hashes_subchunk_tensors_in_parallel_and_is_bit_identical(tmp_path, monkeypatch):
    bindings, ctx = _make_bindings(seed=7)

    # Serial reference via _tree(..., pool=None)
    serial_chunks: dict[str, bytes] = {}
    serial_dir = tmp_path / "serial"
    serial_dir.mkdir()
    orig_pack = ckpt._pack_chunk_hash

    active = 0
    max_active = 0
    lock = threading.Lock()

    def spy_pack(cpu_part, dtype_name):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.015)
            return orig_pack(cpu_part, dtype_name)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(ckpt, "_pack_chunk_hash", spy_pack)

    par_chunks: dict[str, bytes] = {}
    par_dir = tmp_path / "parallel"
    par_bundle = ckpt.save(
        bindings,
        context=ctx,
        directory=par_dir,
        steps=5,
        tokens=327680,
        elapsed_ns=12345,
        put_chunk=lambda d, r: par_chunks.__setitem__(d, r),
        write_manifest=False,
    )
    assert max_active >= 2, f"expected parallel chunk packing across worker threads, got max_active={max_active}"

    # Bit-identical to serial _tree(..., pool=None)
    monkeypatch.setattr(ckpt, "_pack_chunk_hash", orig_pack)
    serial_state = {
        name: ckpt._tree(getattr(obj, "checkpoint_state", obj.state_dict)(), lambda d, r: serial_chunks.__setitem__(d, r), {}, pool=None)
        for name, obj in bindings.state_objects.items()
    }
    assert set(par_chunks) == set(serial_chunks)
    for k, v in serial_chunks.items():
        assert par_chunks[k] == v
    from mesh.runtime.fleet_formats import tensors as F
    par_manifest_obj = F.unpack(par_bundle.manifest)
    assert par_manifest_obj["state"] == serial_state


def test_async_checkpoint_writer_parallel_io_and_strict_barrier_before_latest(tmp_path):
    root = tmp_path / "ckpts"
    in_flight = 0
    max_in_flight = 0
    completed_chunks: set[str] = set()
    lock = threading.Lock()

    writer = AsyncLocalCheckpointWriter(
        root_dir=root,
        min_free_bytes=0,
        keep_count=2,
        io_workers=4,
    )
    assert writer._q.maxsize >= 16, f"queue maxsize too small ({writer._q.maxsize}); causes sync stalls on small chunks"

    orig_write = writer._write_and_advise

    def spy_write(path: Path, raw: bytes, *, do_fsync: bool = False):
        nonlocal in_flight, max_in_flight
        is_chunk = path.name not in ("manifest.cbor", "data_cursor.json", "trunk_learner_state.pt") and not path.name.startswith(".latest.")
        if is_chunk:
            with lock:
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
            try:
                time.sleep(0.03)
                orig_write(path, raw, do_fsync=do_fsync)
                with lock:
                    completed_chunks.add(path.name)
            finally:
                with lock:
                    in_flight -= 1
        else:
            if path.name == "manifest.cbor":
                with lock:
                    assert len(completed_chunks) == 8, (
                        f"manifest.cbor written before all 8 chunks finished: {len(completed_chunks)}"
                    )
            orig_write(path, raw, do_fsync=do_fsync)

    writer._write_and_advise = spy_write
    try:
        assert writer.begin(step=1, tokens=65536)
        for i in range(8):
            payload = f"chunk-payload-{i}".encode() * 1024
            digest = hashlib.sha256(payload).hexdigest()
            writer.enqueue_chunk(digest, payload)
        writer.finish(
            manifest_bytes=b"manifest",
            digest_hex=hashlib.sha256(b"manifest").hexdigest(),
            meta_payload={"steps": 1, "tokens": 65536},
            data_cursor={"batch_seq": 1},
        )
        assert writer.wait_idle(timeout=15.0)
        assert writer.last_error is None
        assert max_in_flight >= 2, f"expected parallel chunk I/O across io_workers=4, got max_in_flight={max_in_flight}"
        latest = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        assert latest["steps"] == 1
        assert len(completed_chunks) == 8
    finally:
        writer.close()


def test_sigkill_mid_checkpoint_preserves_previous_complete_checkpoint(tmp_path):
    root = tmp_path / "local_checkpoints"
    ready_flag = tmp_path / "mid_step2.flag"

    # Step 1: write a complete checkpoint using the real spark_gb10.checkpoint.save + AsyncLocalCheckpointWriter.
    bindings1, ctx = _make_bindings(seed=11)
    writer1 = AsyncLocalCheckpointWriter(root_dir=root, min_free_bytes=0, keep_count=2)
    try:
        assert writer1.begin(step=1, tokens=65536)
        b1 = ckpt.save(
            bindings1,
            context=ctx,
            directory=root / "step_000001_65536",
            steps=1,
            tokens=65536,
            put_chunk=writer1.enqueue_chunk,
            write_manifest=False,
        )
        writer1.finish(
            manifest_bytes=b1.manifest,
            digest_hex=b1.digest.hex(),
            meta_payload={"steps": 1, "tokens": 65536},
            data_cursor={"batch_seq": 1},
        )
        assert writer1.wait_idle(timeout=15.0)
    finally:
        writer1.close()

    # Step 2: launch a real child process that begins step 2, writes partial chunks,
    # signals ready_flag, and hangs until we send SIGKILL.
    child_code = f"""
import hashlib, time
from pathlib import Path
from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter

root = Path({str(root)!r})
flag = Path({str(ready_flag)!r})
w = AsyncLocalCheckpointWriter(root_dir=root, min_free_bytes=0, keep_count=2)
assert w.begin(step=2, tokens=131072)
for i in range(4):
    raw = (f"partial-step2-{{i}}".encode()) * 4096
    w.enqueue_chunk(hashlib.sha256(raw).hexdigest(), raw)
# Wait until at least one chunk file appears in step_000002_131072
step2 = root / "step_000002_131072"
deadline = time.monotonic() + 10.0
while time.monotonic() < deadline:
    if step2.is_dir() and any(step2.iterdir()):
        break
    time.sleep(0.02)
flag.write_text("mid-write")
time.sleep(60.0)
"""
    proc = subprocess.Popen([sys.executable, "-c", child_code])
    try:
        deadline = time.monotonic() + 15.0
        while not ready_flag.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert ready_flag.is_file(), "child did not reach mid-checkpoint state"
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=10.0)
    finally:
        if proc.poll() is None:
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=10.0)

    # Partial step_000002 exists without manifest.cbor, yet latest.json MUST still point to step 1!
    assert (root / "step_000002_131072").is_dir()
    assert not (root / "step_000002_131072" / "manifest.cbor").exists()
    meta = json.loads((root / "latest.json").read_text(encoding="utf-8"))
    assert meta["steps"] == 1
    assert meta["digest_hex"] == b1.digest.hex()
    bundle = CheckpointBundle.open(Path(meta["dir"]))
    assert bundle.digest == b1.digest
    # Verify every chunk of step 1 still validates cleanly!
    from mesh.runtime.fleet_formats import tensors as F
    row = F.unpack(bundle.manifest)
    ckpt._validate(row["state"], ckpt.RestoreReader(bundle))
