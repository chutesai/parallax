"""Tests for S46 Fix 3: deferred chunk fdatasync/open errors fail the checkpoint,
preserve the previous latest.json, remove the failed step dir, record last_error,
and emit LEGACY_TRUNK_CHECKPOINT_ALERT.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path

import pytest

from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter


def _write_ckpt(writer: AsyncLocalCheckpointWriter, step: int, payload: bytes) -> None:
    digest = hashlib.sha256(payload).hexdigest()
    assert writer.begin(step=step, tokens=step * 1000) is True
    writer.enqueue_chunk(digest, payload)
    writer.finish(
        manifest_bytes=f"manifest-{step}".encode(),
        digest_hex=f"{step:064x}",
        meta_payload={"steps": step, "tokens": step * 1000},
        data_cursor={"batch_seq": step},
    )
    assert writer.wait_idle(timeout=10.0) is True


def test_deferred_sync_fdatasync_error_fails_checkpoint_and_keeps_previous_latest(
    tmp_path: Path, monkeypatch, capsys
):
    """If deferred chunk fdatasync raises EIO, latest.json must stay at step 1 and alert must fire."""
    monkeypatch.setenv("MESH_CKPT_NONBLOCKING_WRITE", "1")
    fail_chunk_once = {"remaining": 0}
    orig_fdatasync = getattr(os, "fdatasync", None)

    def flaky_fdatasync(fd: int) -> None:
        if fail_chunk_once["remaining"] > 0:
            fail_chunk_once["remaining"] -= 1
            raise OSError(errno.EIO, "injected deferred fdatasync I/O error")

    if orig_fdatasync is not None:
        monkeypatch.setattr(os, "fdatasync", flaky_fdatasync)

    root = tmp_path / "ckpts"
    writer = AsyncLocalCheckpointWriter(
        root_dir=root,
        min_free_bytes=0,
        keep_count=2,
        io_workers=1,
        fsync_fn=flaky_fdatasync,
    )
    try:
        # 1. Write a clean step-1 checkpoint (300 KiB chunk so >= 256 KiB threshold).
        _write_ckpt(writer, step=1, payload=b"A" * (300 * 1024))
        assert writer.last_error is None
        latest_before = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        assert latest_before["steps"] == 1
        step1_dir = Path(latest_before["dir"])
        assert step1_dir.is_dir()

        # 2. Inject fdatasync EIO ONLY on the deferred chunk sync call (manifest fsync succeeds!).
        # Without Fix 3, _sync_and_advise_paths swallows this error and promotes latest.json to step 2!
        fail_chunk_once["remaining"] = 1
        _write_ckpt(writer, step=2, payload=b"B" * (300 * 1024))

        # Must NOT promote step 2; latest.json must still point to step 1!
        latest_after = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        assert latest_after == latest_before, (
            f"latest.json was promoted despite deferred fdatasync EIO: {latest_after}"
        )
        assert not (root / "step_000002_2000").exists(), "failed step_2 directory must be cleaned up"
        assert step1_dir.is_dir(), "previous good checkpoint must remain intact"
        assert writer.last_error is not None and "injected deferred fdatasync I/O error" in writer.last_error

        out = capsys.readouterr().out
        alerts = [
            json.loads(line.split("LEGACY_TRUNK_CHECKPOINT_ALERT ", 1)[1])
            for line in out.splitlines()
            if "LEGACY_TRUNK_CHECKPOINT_ALERT " in line
        ]
        assert any(a.get("reason") == "chunk_sync_failed" and a.get("step") == 2 for a in alerts), (
            f"expected chunk_sync_failed alert for step 2, got: {alerts}"
        )
    finally:
        fail_chunk_once["remaining"] = 0
        writer.close(timeout_s=5.0)


def test_deferred_sync_missing_chunk_open_error_fails_checkpoint(tmp_path: Path, monkeypatch, capsys):
    """If a deferred chunk path disappears before sync (open raises ENOENT), checkpoint must fail."""
    monkeypatch.setenv("MESH_CKPT_NONBLOCKING_WRITE", "1")
    root = tmp_path / "ckpts"
    writer = AsyncLocalCheckpointWriter(
        root_dir=root,
        min_free_bytes=0,
        keep_count=2,
        io_workers=1,
        fsync_fn=lambda _fd: None,
    )
    try:
        _write_ckpt(writer, step=1, payload=b"C" * (300 * 1024))
        latest_before = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        assert latest_before["steps"] == 1

        orig_sync_paths = writer._sync_and_advise_paths

        def unlink_then_sync(paths):
            for p in paths:
                if p.exists():
                    p.unlink()
            return orig_sync_paths(paths)

        monkeypatch.setattr(writer, "_sync_and_advise_paths", unlink_then_sync)
        _write_ckpt(writer, step=2, payload=b"D" * (300 * 1024))

        latest_after = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        assert latest_after == latest_before, "latest.json promoted despite missing chunk at deferred sync"
        assert writer.last_error is not None
        out = capsys.readouterr().out
        assert "LEGACY_TRUNK_CHECKPOINT_ALERT " in out
        assert "chunk_sync_failed" in out
    finally:
        writer.close(timeout_s=5.0)
