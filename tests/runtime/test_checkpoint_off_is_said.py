"""Local checkpointing switched off by low disk is SAID (the audit's silent place 10).

Before: one ``LEGACY_TRUNK_CHECKPOINT_ALERT`` line and nothing else; the health said ok and no status
field showed it.  Now the real writer, refusing a checkpoint because free disk is under its floor,
also counts it (``OPS_SAID role=learner kind=degraded place=local_checkpoint reason=low_disk_space``),
prints the status page's line (``LEARNER_OPS {"checkpointing": {"on": false, ...}}``) and the plain
line for the volunteer.  The old line is kept."""
from __future__ import annotations

import json

from mesh.runtime.async_checkpoint import AsyncLocalCheckpointWriter
from mesh.runtime.said import parse_line


def _ops(text):
    return [json.loads(line[len("LEARNER_OPS "):])["checkpointing"] for line in text.splitlines()
            if line.startswith("LEARNER_OPS ") and "checkpointing" in line]


def test_a_checkpoint_refused_for_low_disk_is_counted_said_and_shown(tmp_path, capsys):
    writer = AsyncLocalCheckpointWriter(root_dir=tmp_path / "ckpt", min_free_bytes=1 << 60)   # a floor no disk has
    try:
        capsys.readouterr()
        assert writer.begin(step=7, tokens=700) is False
        assert writer.begin(step=8, tokens=800) is False
        out = capsys.readouterr().out
    finally:
        writer.close()
    assert out.count("LEGACY_TRUNK_CHECKPOINT_ALERT") == 2            # the old line, unchanged
    said = [p for p in (parse_line(line) for line in out.splitlines()) if p]
    assert len(said) == 1 and said[0]["place"] == "local_checkpoint" and said[0]["kind"] == "degraded"
    assert said[0]["reason"] == "low_disk_space" and said[0]["role"] == "learner" and "free_gib=" in said[0]["detail"]
    status = _ops(out)
    assert status and status[-1]["on"] is False and status[-1]["reason"] == "low_disk_space"
    assert status[-1]["floor_gib"] == float(1 << 30) and status[-1]["free_gib"] > 0 and status[-1]["refused"] >= 1
    plain = [line for line in out.splitlines() if line.startswith("LEARNER: ")]
    assert len(plain) == 1 and "local checkpoints are OFF" in plain[0] and "Next step: free" in plain[0]
    assert writer.ops_status()["on"] is False and writer.ops_status()["refused"] == 2


def test_a_writer_with_room_says_nothing_about_being_off(tmp_path, capsys):
    writer = AsyncLocalCheckpointWriter(root_dir=tmp_path / "ckpt", min_free_bytes=0)
    try:
        assert writer.ops_status() == {"on": True, "reason": "", "refused": 0, "floor_gib": 0.0,
                                       "free_gib": None, "last_written_unix": None, "last_refused_step": None}
    finally:
        writer.close()
    out = capsys.readouterr().out
    assert "OPS_SAID" not in out and "LEARNER: " not in out
