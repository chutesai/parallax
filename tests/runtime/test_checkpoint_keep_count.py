"""A learner's local checkpoints on a disk that cannot hold three of them (found on real hardware, a hardware run).

Seen on spark-1, 2026-12-16: a local checkpoint of the launch shape is about 55 GiB, the learner writes one
every 45 minutes, the run seals "never below 80 GiB free", and the volume had 178 GiB free with one checkpoint on
it (235 GiB for checkpoints and floor together).  The writer keeps the newest TWO (a number written into the
caller, not sealed) and removes the oldest only after a new one is complete, so a third must fit beside two:
3 x 55 + 80 > 235.  The third checkpoint is therefore abandoned at the floor, every later one is refused up front
("low_disk_space_for_checkpoint"), and the learner trains on with a checkpoint that only gets older.

Required: a run can seal `legacy_trunk_home.checkpoint_keep_count`; a learner of such a run keeps that many.
A run that does not seal it keeps two, as before.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from mesh.control import trunk_authority as TA
from mesh.runtime import async_checkpoint as AC
from mesh.wire.status import DynError, DynStatus as D

ROOT = Path(__file__).resolve().parents[2]

# spark-1 in units of 1 byte = 1 GiB: 235 for checkpoints and floor, one checkpoint 55 (11 chunks of 5), floor 80
VOLUME = 235
CHUNK = 5
CHUNKS = 11
FLOOR = 80


def _run(extra: dict) -> dict:
    return {
        "trunk_authority": "legacy_home",
        "legacy_trunk_home": dict(
            {"v": 1, "run_id": "test-run", "relays": ["127.0.0.1:5000"], "checkpoint_every_seconds": 2700,
             "checkpoint_min_free_gib": 80},
            **extra,
        ),
    }


def test_a_run_can_seal_how_many_local_checkpoints_a_learner_keeps():
    out = TA.validate(_run({"checkpoint_keep_count": 1}))
    assert out["checkpoint_keep_count"] == 1
    for bad in (0, -1, "1", True, 9, 1.0):
        with pytest.raises(DynError) as exc_info:
            TA.validate(_run({"checkpoint_keep_count": bad}))
        assert exc_info.value.status == D.REFUSED_POLICY, bad


def test_the_policy_builder_seals_the_count_only_when_asked():
    common = dict(run_id="r", relays=["127.0.0.1:5000", "127.0.0.1:5001"], checkpoint_every_seconds=2700,
                  checkpoint_min_free_gib=80)
    assert "checkpoint_keep_count" not in TA.lambda_profile_policy(**common)
    assert TA.lambda_profile_policy(checkpoint_keep_count=1, **common)["checkpoint_keep_count"] == 1


def test_the_learner_takes_the_count_from_the_sealed_policy_and_two_without_it():
    assert AC.keep_count_from_policy({}) == 2
    assert AC.keep_count_from_policy({"checkpoint_min_free_gib": 80}) == 2
    assert AC.keep_count_from_policy({"checkpoint_keep_count": 1}) == 1
    assert AC.keep_count_from_policy({"checkpoint_keep_count": 3}) == 3


def test_both_places_that_build_a_learner_checkpoint_writer_use_the_sealed_count():
    # A reading of the source, not an execution: the two writers are built inside the rank's mount, which needs a
    # GPU backend.  It guards the wiring only.
    src = (ROOT / "mesh" / "runtime" / "fleet_native_export.py").read_text(encoding="utf-8")
    assert "keep_count=2" not in src
    assert src.count("keep_count=keep_count_from_policy(lth_policy)") == 2


def _disk_bytes(root: Path) -> int:
    seen, total = set(), 0
    for p in root.rglob("*"):
        if p.is_file() and len(p.name) == 64:
            st = p.stat()
            if st.st_ino not in seen:
                seen.add(st.st_ino)
                total += st.st_size
    return total


def _writer(root: Path, monkeypatch, policy: dict, lowest: list[int]) -> AC.AsyncLocalCheckpointWriter:
    monkeypatch.setenv("MESH_CKPT_IO_WORKERS", "1")
    monkeypatch.delenv("MESH_LOCAL_CKPT_KEEP_COUNT", raising=False)
    writer = AC.AsyncLocalCheckpointWriter(root_dir=root, min_free_bytes=FLOOR,
                                           keep_count=AC.keep_count_from_policy(policy))

    def _free() -> int:
        free = VOLUME - _disk_bytes(root)
        lowest.append(free)
        return free

    monkeypatch.setattr(writer, "_free_bytes", _free)
    return writer


def _checkpoint(writer, step: int) -> bool:
    if not writer.begin(step=step, tokens=step * 10):
        return False
    for i in range(CHUNKS):
        writer.enqueue_chunk(f"{step:032x}{i:032x}", bytes([step]) * CHUNK)
    writer.finish(manifest_bytes=b"", digest_hex="d" * 64, meta_payload={"step": step}, data_cursor={})
    assert writer.wait_idle(timeout=20.0)
    return True


def _latest_step(root: Path) -> int | None:
    p = root / "latest.json"
    return int(json.loads(p.read_text())["step"]) if p.is_file() else None


def test_on_a_disk_for_two_checkpoints_a_run_that_seals_one_goes_on_checkpointing(tmp_path, monkeypatch):
    root = tmp_path / "local_checkpoints"
    lowest: list[int] = []
    writer = _writer(root, monkeypatch, {"checkpoint_keep_count": 1}, lowest)
    try:
        for step in range(1, 7):
            assert _checkpoint(writer, step), f"checkpoint {step} was refused"
            assert _latest_step(root) == step, f"checkpoint {step} was not completed"
            assert [d.name for d in root.iterdir() if d.is_dir()] == [f"step_{step:06d}_{step * 10}"]
    finally:
        writer.close()
    assert min(lowest) >= FLOOR, f"free space went to {min(lowest)}, under the floor {FLOOR}"


def test_the_same_disk_without_the_sealed_count_keeps_two_and_stops_at_the_third(tmp_path, monkeypatch):
    # The behaviour of a run that does not seal the key is unchanged, and this is what it is on such a disk.
    root = tmp_path / "local_checkpoints"
    lowest: list[int] = []
    writer = _writer(root, monkeypatch, {}, lowest)
    try:
        assert _checkpoint(writer, 1) and _latest_step(root) == 1
        assert _checkpoint(writer, 2) and _latest_step(root) == 2
        _checkpoint(writer, 3)
        assert _latest_step(root) == 2, "the third checkpoint does not fit beside two above the floor"
        assert _checkpoint(writer, 4) is False, "and the next is refused before a byte is written"
        assert sorted(d.name for d in root.iterdir() if d.is_dir()) == ["step_000001_10", "step_000002_20"]
    finally:
        writer.close()
    assert min(lowest) >= FLOOR
