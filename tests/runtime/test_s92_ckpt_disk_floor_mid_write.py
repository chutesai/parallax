"""Failing-first regression test for the first real dynamic run at launch shape.

Observed on real hardware (a hardware run, spark-1, 2026-12-15 16:00Z): the sealed
policy asked for a local checkpoint at update 15.  The checkpoint is about
69 GB, the disk had 28 GiB free and the writer's only guard was a fixed floor
(checkpoint_min_free_gib=15) tested once before the first byte.  The write
started and would have filled a disk shared with trusted processes.

Required behaviour:
  1. while writing, the writer never takes free space below its floor: it
     stops the checkpoint, removes the partial directory and alerts;
  2. it remembers how large that checkpoint was and refuses the next one up
     front (no repeated multi-minute partial writes) until there is room;
  3. a caller that knows the size can pass it and be refused before any write.
"""
from __future__ import annotations

import json
from pathlib import Path

from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter

CHUNK = 200
DISK_FREE_AT_START = 1000
FLOOR = 300


def _disk_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def _make_writer(root: Path, monkeypatch, observed: list[int]) -> AsyncLocalCheckpointWriter:
    monkeypatch.setenv("MESH_CKPT_IO_WORKERS", "1")
    writer = AsyncLocalCheckpointWriter(root_dir=root, min_free_bytes=FLOOR, keep_count=2)

    def _fake_free() -> int:
        free = DISK_FREE_AT_START - _disk_bytes(root)
        observed.append(free)
        return free

    monkeypatch.setattr(writer, "_free_bytes", _fake_free)
    return writer


def _write_checkpoint(writer: AsyncLocalCheckpointWriter, step: int, n_chunks: int) -> bool:
    if not writer.begin(step=step, tokens=step * 10):
        return False
    for i in range(n_chunks):
        writer.enqueue_chunk(f"{step:032x}{i:032x}", bytes([i % 251]) * CHUNK)
    writer.finish(
        manifest_bytes=b"m",
        digest_hex="d" * 64,
        meta_payload={"step": step},
        data_cursor={},
    )
    assert writer.wait_idle(timeout=20.0)
    return True


def test_oversized_checkpoint_never_breaches_floor_and_is_refused_next_time(tmp_path: Path, monkeypatch, capsys):
    root = tmp_path / "local_checkpoints"
    root.mkdir()
    observed: list[int] = []
    writer = _make_writer(root, monkeypatch, observed)
    try:
        # 10 chunks x 200 B = 2000 B wanted; 1000 B free; floor 300 B.
        assert _write_checkpoint(writer, 15, 10) is True
        assert not (root / "latest.json").exists(), "an incomplete checkpoint must never be promoted"
        assert not any(root.glob("step_*")), "the partial checkpoint directory must be removed"
        peak_used = DISK_FREE_AT_START - min(observed)
        assert peak_used <= DISK_FREE_AT_START - FLOOR, (
            f"writer took free space below its floor: peak_used={peak_used}"
        )
        out = capsys.readouterr().out
        alerts = [json.loads(line.split(" ", 1)[1]) for line in out.splitlines()
                  if line.startswith("LEGACY_TRUNK_CHECKPOINT_ALERT ")]
        mid = [a for a in alerts if a.get("reason") == "low_disk_space_mid_checkpoint"]
        assert mid, f"expected a low_disk_space_mid_checkpoint alert, got {alerts}"
        assert int(mid[-1]["checkpoint_bytes"]) == 10 * CHUNK

        # Next attempt is refused before any write because the size is now known.
        observed.clear()
        assert writer.begin(step=30, tokens=300) is False
        assert not any(root.glob("step_*"))
        out = capsys.readouterr().out
        assert "low_disk_space_for_checkpoint" in out
    finally:
        writer.close(timeout_s=10.0)


def test_caller_supplied_size_is_refused_before_any_write(tmp_path: Path, monkeypatch, capsys):
    root = tmp_path / "local_checkpoints"
    root.mkdir()
    observed: list[int] = []
    writer = _make_writer(root, monkeypatch, observed)
    try:
        assert writer.begin(step=15, tokens=150, expected_bytes=800) is False
        assert "low_disk_space_for_checkpoint" in capsys.readouterr().out
        assert writer.begin(step=15, tokens=150, expected_bytes=600) is True
        writer.abort("test_done")
        assert writer.wait_idle(timeout=10.0)
    finally:
        writer.close(timeout_s=10.0)


def test_checkpoint_that_fits_is_saved(tmp_path: Path, monkeypatch, capsys):
    root = tmp_path / "local_checkpoints"
    root.mkdir()
    observed: list[int] = []
    writer = _make_writer(root, monkeypatch, observed)
    try:
        assert _write_checkpoint(writer, 15, 2) is True
        assert (root / "latest.json").is_file()
        assert "LEGACY_TRUNK_CHECKPOINT_SAVED" in capsys.readouterr().out
    finally:
        writer.close(timeout_s=10.0)


def test_abandoned_checkpoint_releases_process_memory_like_a_saved_one(tmp_path: Path, monkeypatch):
    """Live finding (a hardware run, spark-1, 17:13Z): after the oversized checkpoint was abandoned the
    learner kept about 6 GiB more resident memory than before (23.5 vs 17.3 GiB) and the host ran
    at 6-9 GiB available with the memory guard reclaiming before every step.  The success path
    trims the process heap after a checkpoint; the abandon path did not."""
    import mesh.runtime.host_memory_reclaim as hmr

    calls = {"trim": 0, "reclaim": []}
    monkeypatch.setattr(hmr, "trim_process_heap", lambda *a, **k: calls.__setitem__("trim", calls["trim"] + 1))
    monkeypatch.setattr(hmr, "reclaim_host_memory", lambda *a, **k: calls["reclaim"].append(k.get("reason")))
    root = tmp_path / "local_checkpoints"
    root.mkdir()
    observed: list[int] = []
    writer = _make_writer(root, monkeypatch, observed)
    try:
        assert _write_checkpoint(writer, 15, 10) is True
        assert not (root / "latest.json").exists()
        assert calls["trim"] >= 1, "heap must be trimmed after an abandoned checkpoint"
        assert any(r and "abandoned_checkpoint" in r for r in calls["reclaim"]), calls
    finally:
        writer.close(timeout_s=10.0)
