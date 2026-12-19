"""Self-test for the CPU controller shim (tests/runtime/evl_cpu_shim.py)."""

from __future__ import annotations

import os
import types

from tests.runtime.evl_cpu_shim import CpuControllerShim, selftest


def test_cpu_shim_selftest_roundtrip():
    report = selftest()
    assert report["owner_version"] == 4
    assert report["patch_bytes"] > 0 and report["keyframe_bytes"] > report["patch_bytes"]


def test_cpu_shim_attaches_to_the_real_client_and_publishes(tmp_path, monkeypatch):
    """The REAL BackboneExpertMesh drives the shim: attach_controller, then
    the owner's fold goes out through send_state (PublishState under
    MESH_EVL=1 via a fake stub) and a repair request from a consumer rank is
    resolved through bridge._locations into schedule_repair_keyframe."""
    import json
    import threading

    from mesh.runtime.backbone import client as client_mod
    from mesh.runtime.backbone.client import BackboneExpertMesh

    monkeypatch.setenv("MESH_EVL", "1")
    monkeypatch.setenv("MESH_FEDERATED_RELORA_STATE_SHM", "0")
    monkeypatch.setenv("MESH_FABRIC", "0")

    published = []

    class _Stub:
        def Poll(self, request, timeout=None):
            return iter(())

        def PublishState(self, frames, timeout=None):
            frames = list(frames)
            published.append((frames[0].header.kind, sum(len(f.payload) for f in frames)))
            return types.SimpleNamespace(accepted=True, duplicate=False, sequence=3, error="")

        def SyncExperts(self, request, timeout=None):
            return iter([types.SimpleNamespace(header=True, root_match=True, relay_root="r",
                                               blob_base_url="", relay_lsn=0, keys_known=0,
                                               items=[], done=True, truncated=False)])

    class _Conn:
        def __init__(self):
            self.composer_id, self.node_id, self.run_id = 0, 0, "evl-cpu-selftest"
            self.membership_epoch, self.world_size = 0, 4
            self.endpoint = "127.0.0.1:9500"
            self.metrics = {}
            self._metrics_lock = threading.Lock()
            self.stub = _Stub()

        def record(self, name, value=1.0):
            with self._metrics_lock:
                self.metrics[name] = self.metrics.get(name, 0.0) + float(value)

        def record_wire(self, direction, lane, nbytes):
            self.record(f"wan_{direction}_bytes.{lane}", float(nbytes))

    shim = CpuControllerShim(composer_id=0, world_size=4, run_id="evl-cpu-selftest",
                             layers=1, experts=8, codes_numel=256)
    mesh = BackboneExpertMesh(_Conn(), world_size=4)
    mesh._launch_beacon_checked = float("inf")
    mesh.attach_controller(shim)
    try:
        key = shim.owned_keys()[0]
        art = shim.fold(key, step=1)
        receipt = shim.publish(mesh, art)
        assert receipt["evl"] is True and published == [("state", len(art.to_bytes()))]
        kf = shim.keyframe(key, step=2)
        shim.publish(mesh, kf)
        assert published[-1][0] == "state_keyframe"
        # A consumer's repair request arrives as a mailbox item; the owner
        # resolves the wire key through the shim's bridge and schedules.
        body = json.dumps({"wire_key": key.wire_key, "requester": 2}).encode()
        mesh._installed_through = 0
        mesh._ack_frozen_at = None
        mesh._install_item(1, types.SimpleNamespace(kind="repair_request", idempotency_key="rq"), body)
        assert list(shim.repair_queue) == [key]
        assert shim.pump(mesh, step=3) == 1
        assert published[-1][0] == "state_keyframe"
        shim.tick(3)
        assert shim.bank_state(key)[0] == 3   # fold v1, keyframe v2, repair keyframe v3
    finally:
        mesh.close()
