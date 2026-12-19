"""Node-local shm hand-off of fold-state artifacts (D1a downlink dedup).

The leader rank writes each installed state payload into a shared-memory
directory; non-leader ranks ingest from there instead of the wire. Tests
exercise the mesh's _shm_write / _shm_scan / _shm_cleanup directly against
stub controllers -- no backbone required.
"""

import hashlib
import time
import types
from pathlib import Path

from mesh.runtime.async_expert_state import (
    ExpertStateArtifact,
    ExpertStateKey,
    ExpertStateManifest,
)
from mesh.runtime.backbone.client import BackboneExpertMesh


def _artifact(update_id: str = "u1") -> ExpertStateArtifact:
    payload = b"ternary-codes-" + update_id.encode()
    manifest = ExpertStateManifest(
        run_id="run",
        membership_epoch=0,
        key=ExpertStateKey(3, 17),
        kind="keyframe",
        codec="raw",
        base_version=4,
        new_version=5,
        update_id=update_id,
        source_step=100,
        activation_step=104,
        base_checksum="b" * 8,
        new_checksum="n" * 8,
        payload_bytes=len(payload),
        payload_sha256=hashlib.sha256(payload).hexdigest(),
    )
    return ExpertStateArtifact(manifest=manifest, payload=payload)


class _Recorder:
    def __init__(self) -> None:
        self.metrics = {}
        # Identity the scan's _artifact_identity_ok validates against;
        # matches the artifacts this test encodes (run_id="run", epoch 0).
        self.run_id = "run"
        self.membership_epoch = 0

    def record(self, name, value=1.0):
        self.metrics[name] = self.metrics.get(name, 0.0) + value


class _Controller:
    def __init__(self) -> None:
        self.received = []

    def receive_state(self, artifact) -> None:
        self.received.append(artifact.manifest.update_id)


def _mesh_stub(tmp_path: Path, *, leader: bool) -> BackboneExpertMesh:
    mesh = types.SimpleNamespace(
        _shm_dir=tmp_path,
        _is_node_leader=leader,
        _shm_seen=set(),
        _controller=_Controller(),
        conn=_Recorder(),
    )
    mesh._shm_write = types.MethodType(BackboneExpertMesh._shm_write, mesh)
    mesh._shm_scan = types.MethodType(BackboneExpertMesh._shm_scan, mesh)
    mesh._shm_cleanup = types.MethodType(BackboneExpertMesh._shm_cleanup, mesh)
    # The scan now validates artifact identity before ingest (extracted
    # helper); bind the real validator so the stub exercises it.
    mesh._artifact_identity_ok = types.MethodType(
        BackboneExpertMesh._artifact_identity_ok, mesh
    )
    for name in ("_shm_publish_head", "_evl_node_path", "_evl_node_read", "_evl_node_write"):
        setattr(mesh, name, types.MethodType(getattr(BackboneExpertMesh, name), mesh))
    return mesh


def test_leader_write_nonleader_ingest_roundtrip(tmp_path: Path) -> None:
    leader = _mesh_stub(tmp_path, leader=True)
    follower = _mesh_stub(tmp_path, leader=False)

    art = _artifact("u1")
    leader._shm_write(art.manifest.idempotency_key, art.to_bytes())
    follower._shm_scan()
    assert follower._controller.received == ["u1"]

    # Scanning again must not double-install.
    follower._shm_scan()
    assert follower._controller.received == ["u1"]

    # A second artifact arrives and only IT is newly installed.
    art2 = _artifact("u2")
    leader._shm_write(art2.manifest.idempotency_key, art2.to_bytes())
    follower._shm_scan()
    assert sorted(follower._controller.received) == ["u1", "u2"]
    assert follower.conn.metrics.get("state_received_shm") == 2.0


def test_write_is_idempotent_and_cleanup_prunes(tmp_path: Path) -> None:
    leader = _mesh_stub(tmp_path, leader=True)
    art = _artifact("u3")
    leader._shm_write("k", art.to_bytes())
    leader._shm_write("k", b"different-must-not-overwrite")
    files = list(tmp_path.glob("*.bin"))
    assert len(files) == 1
    assert files[0].read_bytes() == art.to_bytes()

    old = time.time() - 3600
    import os as _os

    _os.utime(files[0], (old, old))
    leader._shm_cleanup(max_age_s=900.0)
    assert not list(tmp_path.glob("*.bin"))
