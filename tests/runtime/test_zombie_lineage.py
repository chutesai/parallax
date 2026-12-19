"""Zombie-lineage defenses (atlas-g, 2026-08-09).

A bringup re-barrier left the fleet's relay mailboxes and shm hand-off dirs
holding the aborted first attempt's state; the shm scan re-offered the
foreign-generation files every tick forever (800k+ identity drops per rank)
and the fleet stalled at step 40. These tests pin: acked-but-never-spooled
handling of stale mailbox items (batch path included), the shm purge, the
epoch-NACK quorum fail-stop, and the CURRENT_LAUNCH beacon.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone.client import (
    BackboneExpertMesh,
    _purge_foreign_generation_dirs,
    _shm_fanout_dir,
)
from mesh.runtime.federated_relora_state_batch import pack_state_batch

RUN = "atlas-test"
LIVE_EPOCH = 1754061134
STALE_EPOCH = 1507215833


def _state_artifact(*, epoch: int, new: int = 1, expert: int = 3):
    return ExpertStateArtifact.create(
        run_id=RUN,
        membership_epoch=epoch,
        key=ExpertStateKey(0, expert),
        kind="keyframe",
        codec="tensor-adaptive-v1",
        base_version=-1,
        new_version=new,
        update_id=f"u{epoch}-{new}",
        source_step=10,
        activation_step=12,
        base_checksum="",
        new_checksum=f"sum-{new}",
        payload=b"payload",
    )


class _Conn:
    def __init__(self) -> None:
        self.metrics: dict[str, float] = {}
        self.run_id = RUN
        self.membership_epoch = LIVE_EPOCH
        self.composer_id = 1

    def record(self, name: str, value: float = 1.0) -> None:
        self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

    def record_wire(self, *_args) -> None:
        pass


class _Controller:
    def __init__(self) -> None:
        self.calls = 0

    def receive_state(self, artifact) -> bool:
        self.calls += 1
        manifest = artifact.manifest
        return (
            manifest.run_id == RUN
            and manifest.membership_epoch == LIVE_EPOCH
        )


def _mesh(tmp_path: Path) -> BackboneExpertMesh:
    mesh = object.__new__(BackboneExpertMesh)
    mesh.conn = _Conn()
    mesh._controller = _Controller()
    mesh.world_size = 32
    mesh._shm_dir = tmp_path / "shm"
    mesh._shm_dir.mkdir(parents=True, exist_ok=True)
    mesh._shm_seen = set()
    mesh._is_node_leader = True
    mesh._intake_closed = lambda: False
    mesh._ack_frozen_at = None
    mesh._installed_through = 0
    mesh._epoch_nack_sent = {}
    mesh._epoch_nackers = {}
    mesh._launch_beacon_checked = time.monotonic()  # suppress beacon reads
    mesh.deliver_timeout_s = 1.0
    mesh._nacks = []
    mesh._deliver = lambda **kw: mesh._nacks.append(kw) or SimpleNamespace(
        accepted=True, duplicate=False, error="", sequence=0
    )
    return mesh


def test_stale_state_item_acks_nacks_and_never_reaches_shm(tmp_path) -> None:
    mesh = _mesh(tmp_path)
    stale = _state_artifact(epoch=STALE_EPOCH)
    header = SimpleNamespace(kind="state", idempotency_key="idem-1")
    mesh._install_item(7, header, stale.to_bytes())
    # (b): the mailbox ADVANCES past the stale item -- no refusal freeze.
    assert mesh._installed_through == 7
    assert mesh._ack_frozen_at is None
    # The stale payload never seeds the local replay spool.
    assert list(mesh._shm_dir.glob("*.bin")) == []
    # The sender is told, once (rate-limited).
    assert len(mesh._nacks) == 1
    assert mesh._nacks[0]["kind"] == "epoch_nack"
    # State origin = the key owner (expert 3 % world 32).
    assert mesh._nacks[0]["dest"] == 3
    mesh._install_item(8, header, stale.to_bytes())
    assert len(mesh._nacks) == 1  # 60 s rate limit per (origin, epoch)
    assert mesh._installed_through == 8


def test_stale_state_batch_members_ack_and_skip_shm(tmp_path) -> None:
    mesh = _mesh(tmp_path)
    stale = _state_artifact(epoch=STALE_EPOCH, new=1)
    live = _state_artifact(epoch=LIVE_EPOCH, new=2, expert=6)
    blob = pack_state_batch(
        [
            (stale.manifest.idempotency_key, stale.to_bytes()),
            (live.manifest.idempotency_key, live.to_bytes()),
        ]
    )
    header = SimpleNamespace(kind="state_batch", idempotency_key="batch-1")
    mesh._install_item(9, header, blob)
    # (b): batch ack advances despite the stale member...
    assert mesh._installed_through == 9
    assert mesh._ack_frozen_at is None
    # ...the LIVE member reached the spool, the stale one did not.
    assert len(list(mesh._shm_dir.glob("*.bin"))) == 1
    assert len(mesh._nacks) == 1


def test_shm_scan_purges_foreign_generation_files(tmp_path) -> None:
    mesh = _mesh(tmp_path)
    stale = _state_artifact(epoch=STALE_EPOCH)
    (mesh._shm_dir / "stale.bin").write_bytes(stale.to_bytes())
    mesh._shm_scan()
    # Purged, remembered, and the controller never re-offered it: the
    # atlas-g loop was this exact file being retried every scan forever.
    assert list(mesh._shm_dir.glob("*.bin")) == []
    assert "stale.bin" in mesh._shm_seen
    assert mesh.conn.metrics["state_shm_foreign_purged"] == 1.0
    assert mesh._controller.calls == 0
    mesh._shm_scan()
    assert mesh.conn.metrics["state_shm_foreign_purged"] == 1.0  # no-op


def test_epoch_nack_quorum_failstops_zombie_only(tmp_path, monkeypatch) -> None:
    import json

    exits: list[int] = []
    monkeypatch.setattr(
        "mesh.runtime.backbone.client.os._exit", lambda code: exits.append(code)
    )
    zombie = _mesh(tmp_path)
    zombie.conn.membership_epoch = STALE_EPOCH  # this process IS the zombie
    monkeypatch.setenv("MESH_EPOCH_NACK_QUORUM", "3")

    def nack(from_composer, *, stale=STALE_EPOCH, expected=LIVE_EPOCH):
        return json.dumps(
            {
                "run_id": RUN,
                "stale_epoch": stale,
                "expected_epoch": expected,
                "from_composer": from_composer,
            }
        ).encode()

    zombie._record_epoch_nack(nack(10))
    zombie._record_epoch_nack(nack(11))
    zombie._record_epoch_nack(nack(11))  # duplicate nacker: no double count
    assert exits == []
    zombie._record_epoch_nack(nack(12))
    assert exits == [78]
    # A HEALTHY process ignores nacks about some other lineage's epoch:
    # relay leftovers from an earlier churn must never kill the live fleet.
    healthy = _mesh(tmp_path / "healthy")
    for composer in (10, 11, 12, 13):
        healthy._record_epoch_nack(
            nack(composer, stale=STALE_EPOCH, expected=LIVE_EPOCH)
        )
    assert exits == [78]  # unchanged: stale_epoch != its own epoch
    healthy._record_epoch_nack(b"not json")  # malformed: counted, ignored
    assert exits == [78]


def test_launch_beacon_failstops_superseded_lineage(
    tmp_path, monkeypatch
) -> None:
    exits: list[int] = []
    monkeypatch.setattr(
        "mesh.runtime.backbone.client.os._exit", lambda code: exits.append(code)
    )
    beacon = tmp_path / "CURRENT_LAUNCH"
    monkeypatch.setenv("MESH_CURRENT_LAUNCH_FILE", str(beacon))
    monkeypatch.setenv("MESH_FLEET_GENERATION", "aaaa1111")
    mesh = _mesh(tmp_path)
    mesh._launch_beacon_checked = 0.0
    beacon.write_text("aaaa1111")
    mesh._check_launch_beacon()
    assert exits == []  # matching generation: fine
    mesh._launch_beacon_checked = 0.0
    beacon.write_text("bbbb2222")  # a newer generation armed on this box
    mesh._check_launch_beacon()
    assert exits == [79]
    # Missing beacon or missing own generation: never fatal.
    exits.clear()
    mesh._launch_beacon_checked = 0.0
    beacon.unlink()
    mesh._check_launch_beacon()
    monkeypatch.delenv("MESH_FLEET_GENERATION")
    mesh._launch_beacon_checked = 0.0
    mesh._check_launch_beacon()
    assert exits == []


def test_shm_dir_is_generation_scoped_and_purges_siblings(tmp_path) -> None:
    live = _shm_fanout_dir(str(tmp_path), RUN, LIVE_EPOCH)
    stale = _shm_fanout_dir(str(tmp_path), RUN, STALE_EPOCH)
    assert live != stale and live.parent == stale.parent
    stale.mkdir(parents=True)
    (stale / "left.bin").write_bytes(b"old")
    live.mkdir(parents=True)
    assert _purge_foreign_generation_dirs(live) == 1
    assert not stale.exists()
    assert live.exists()
