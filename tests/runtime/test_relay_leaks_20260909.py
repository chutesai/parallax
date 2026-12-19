"""start022 relay-side defects (2026-09-09 audit): the lane-home persisted
every step-heartbeat TOPIC row forever, the EVL blob collector raced
appends and left rows pointing at unlinked blobs, and the periodic
plane-home re-register failed silently on a 10 s budget."""
from __future__ import annotations

import os
import time
import types

import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.server import (
    BackboneConfig,
    BackboneServicer,
    _TOPIC_SLOT_BASE,
)
from mesh.runtime.backbone.store import BackboneStore

RUN = "p8b-test-run"


def _servicer(db: str) -> BackboneServicer:
    return BackboneServicer(
        BackboneConfig(
            region="relay_d", self_endpoint="127.0.0.1:0", peers=(), port=0,
            store_path=db, workers=2,
        )
    )


def _topic_header(seq: int) -> pb.Header:
    return pb.Header(
        run_id=RUN, composer_id=0, dest_composer=_TOPIC_SLOT_BASE + 7,
        idempotency_key=f"hb-{seq}", kind="pubsub", total_bytes=8, dtype="opaque",
    )


def test_topic_cap_evicts_persisted_rows_too(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_TOPIC_MAX_ITEMS", "4")
    db = str(tmp_path / "state.db")
    servicer = _servicer(db)
    try:
        state = servicer._run(RUN)
        slot = _TOPIC_SLOT_BASE + 7
        for i in range(10):
            stored, dup, _seq = servicer._store_mailbox_item(
                state, slot, _topic_header(i), f'{{"step":{i}}}'.encode(),
                idem_key=f"hb-{i}",
            )
            assert stored and not dup
        box = state.mailbox(slot)
        assert len(box.items) == 4
        assert servicer.store.count_mail(run_id=RUN, composer_id=slot) == 4
        assert servicer._metrics.get("mailbox_topic_evicted") == 6.0
        assert servicer._metrics.get("mailbox_topic_persisted_rows") == 4.0
        # an ordinary composer mailbox is untouched by the topic cap
        head = pb.Header(
            run_id=RUN, composer_id=0, dest_composer=3, idempotency_key="ev-1",
            kind="evidence", total_bytes=3, dtype="opaque",
        )
        servicer._store_mailbox_item(state, 3, head, b"abc", idem_key="ev-1")
        assert servicer.store.count_mail(run_id=RUN, composer_id=3) == 1
    finally:
        servicer._stop.set()
        servicer.store.close()


def test_recover_sweeps_over_cap_topic_rows_and_keeps_sequence(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_TOPIC_MAX_ITEMS", "4")
    db = str(tmp_path / "state.db")
    store = BackboneStore(db)
    slot = _TOPIC_SLOT_BASE + 7
    now = time.time()
    try:
        for seq in range(100, 112):
            store.put_mail(
                run_id=RUN, composer_id=slot, sequence=seq, idem_key=f"hb-{seq}",
                kind="pubsub", header=b"", payload=f'{{"step":{seq}}}'.encode(),
                stored_at=now,
            )
        store.put_mail(
            run_id=RUN, composer_id=0, sequence=5, idem_key="fresh", kind="evidence",
            header=b"", payload=b"fresh-evidence", stored_at=now,
        )
    finally:
        store.close()
    servicer = _servicer(db)
    try:
        state = servicer._run(RUN)
        topic = state.mailbox(slot)
        assert topic.next_sequence >= 112
        assert servicer.store.count_mail(run_id=RUN, composer_id=slot) == 4
        assert servicer._metrics.get("mailbox_topic_rows_swept") == 8.0
        assert servicer._metrics.get("mailbox_topic_persisted_rows") == 4.0
        assert servicer.store.count_mail(run_id=RUN, composer_id=0) == 1
        assert 5 in state.mailbox(0).items
    finally:
        servicer._stop.set()
        servicer.store.close()


def _evl_fields(key: str, version: int) -> dict:
    return {
        "wire_key": key, "kind": "keyframe", "base_version": -1,
        "new_version": version, "base_checksum": "", "new_checksum": f"ck{version}",
        "writer_term": 1, "membership_epoch": 1, "update_id": f"u{version}",
    }


def test_collect_blobs_retires_under_evl_lock_and_unlinks_without_index_locks(tmp_path):
    store = BackboneStore(str(tmp_path / "state.db"))
    try:
        frame = b"keyframe-bytes-" + bytes(range(64))
        cid = store.blobs.put(frame)
        store.evl_append(RUN, _evl_fields("moe0.expert1", 3), cid, len(frame), time.time(), payload=frame)
        with store._lock:
            store._collect_blobs({cid})
        assert store.blobs.has(cid), "a logged frame is a GC root"
        orphan = store.blobs.put(b"orphan-bytes-" + bytes(range(32)))
        seen = {}
        real_detach = store.blobs.detach
        real_dispose = store.blobs.dispose

        def detach(c):
            seen["evl_lock_owned"] = store._evl_lock._is_owned()
            return real_detach(c)

        def dispose(path):
            seen["index_lock_owned_at_unlink"] = store._lock._is_owned()
            seen["mail_lock_owned_at_unlink"] = store._mail_lock._is_owned()
            seen["evl_lock_owned_at_unlink"] = store._evl_lock._is_owned()
            return real_dispose(path)

        store.blobs.detach = detach
        store.blobs.dispose = dispose
        with store._lock:
            store._collect_blobs({orphan})
        store.drain_blob_collection()
        assert seen == {"evl_lock_owned": True, "index_lock_owned_at_unlink": False,
                        "mail_lock_owned_at_unlink": False, "evl_lock_owned_at_unlink": False}
        assert not store.blobs.has(orphan)
    finally:
        store.close()


def test_periodic_reregister_uses_join_budget_and_counts_per_channel(monkeypatch):
    from mesh.runtime.backbone import client as client_mod
    from mesh.runtime.fabric import stub as stub_mod

    monkeypatch.setenv("MESH_FABRIC_CHANNEL_PEERS", "ctl=PEERCTL,owner=PEEROWN,ckpt=PEERCKPT")
    monkeypatch.setenv("MESH_PLANE_HOME_JOIN_S", "33")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.delenv("MESH_FABRIC_PEERS", raising=False)
    monkeypatch.delenv("MESH_BACKBONE_REREGISTER_CTL_S", raising=False)
    records: dict[str, float] = {}
    calls: list[tuple] = []

    class _CtlStub:
        def Register(self, request, timeout=30.0):
            calls.append(("ctl", None, timeout))
            return types.SimpleNamespace(accepted=True)

    class _FakeFabricStub:
        def __init__(self, bus, *, dest_peer=None):
            self.dest_peer = dest_peer

        def Register(self, request, timeout=30.0, dest=None):
            calls.append(("fabric", dest, timeout))
            if dest == "PEEROWN":
                raise stub_mod.FabricRpcError("JOIN timed out after 33.0s")
            return types.SimpleNamespace(accepted=True)

    monkeypatch.setattr(stub_mod, "FabricStub", _FakeFabricStub)
    conn = types.SimpleNamespace(
        run_id=RUN, composer_id=0, node_id=0, weight=1.0, region="relay_a",
        world_size=8, node_count=1, stub=_CtlStub(), bus=object(),
        record=lambda name, value=1.0: records.__setitem__(name, records.get(name, 0.0) + value),
    )
    mesh = types.SimpleNamespace(conn=conn)
    counts = client_mod.BackboneExpertMesh._periodic_reregister(mesh)
    assert counts == {"ok": 2, "nacks": 0, "failures": 1, "dests": 3}
    assert ("ctl", None, 10.0) in calls
    assert ("fabric", "PEEROWN", 33.0) in calls
    assert ("fabric", "PEERCKPT", 33.0) in calls
    assert records["periodic_reregister_failures"] == 1.0
    assert records["periodic_reregister_failures:owner"] == 1.0
    assert records["periodic_reregister_ok:ckpt"] == 1.0
    assert records["periodic_reregisters"] == 1.0
    # second cycle: the failure log is rate limited but the counters keep counting
    client_mod.BackboneExpertMesh._periodic_reregister(mesh)
    assert records["periodic_reregister_failures:owner"] == 2.0
    assert mesh._reregister_failures_logged == {"owner": 2}
