"""Dead-composer mailbox retirement and Deliver chunk-buffer release.

A dest with no Member.last_seen for MESH_BACKBONE_DEAD_COMPOSER_S must
stop accumulating evidence_batch (2026-09-20: 188k rows / 25 GB in 10 min
on the plane-home relay after owner boxes died). Liveness is the relay's
_touch_member clock (Register / Poll / Deliver-as-sender / Contribute),
not poll cadence. Topic mailboxes and state_keyframe rows stay.

Exercises the servicer directly -- no sockets, except where noted.
"""
from __future__ import annotations

import time

import pytest

from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone.server import (
    BackboneConfig,
    BackboneServicer,
    Member,
    _TOPIC_SLOT_BASE,
    _dead_composer_s,
    _join_and_release,
    _mailbox_retired_error,
)


RUN = "deadmail-run"
HORIZON = 600.0


@pytest.fixture()
def servicer(monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_DEAD_COMPOSER_S", "600")
    svc = BackboneServicer(
        BackboneConfig(
            region="relay_d",
            self_endpoint="127.0.0.1:0",
            peers=(),
            port=0,
            workers=2,
        )
    )
    # Stop the 4 Hz sweeper so tests drive _retire_* / Deliver themselves.
    svc._stop.set()
    try:
        yield svc
    finally:
        svc.shutdown()


def _add_member(state, composer_id, node_id, *, age_s=0.0, region="relay_d"):
    state.members[int(composer_id)] = Member(
        composer_id=int(composer_id),
        node_id=int(node_id),
        weight=1.0,
        region=region,
        last_seen=time.monotonic() - float(age_s),
    )
    return state.members[int(composer_id)]


def _header(dest, *, kind, payload, idem, src=0):
    return pb.Header(
        run_id=RUN,
        composer_id=int(src),
        dest_composer=int(dest),
        idempotency_key=idem,
        kind=kind,
        total_bytes=len(payload),
        dtype="opaque",
    )


def _deliver(servicer, dest, *, kind, payload, idem, src=0, relayed=False):
    head = _header(dest, kind=kind, payload=payload, idem=idem, src=src)
    return servicer._accept_mailbox(
        iter([pb.Frame(header=head, payload=payload)]),
        relayed=relayed,
    )


def test_dead_composer_s_default_and_kill_switch(monkeypatch):
    monkeypatch.delenv("MESH_BACKBONE_DEAD_COMPOSER_S", raising=False)
    assert _dead_composer_s() == 600.0
    monkeypatch.setenv("MESH_BACKBONE_DEAD_COMPOSER_S", "0")
    assert _dead_composer_s() == 0.0
    monkeypatch.setenv("MESH_BACKBONE_DEAD_COMPOSER_S", "0.0")
    assert _dead_composer_s() == 0.0
    monkeypatch.setenv("MESH_BACKBONE_DEAD_COMPOSER_S", "not-a-number")
    assert _dead_composer_s() == 600.0
    assert _mailbox_retired_error(5, 600.0) == (
        "mailbox_retired: composer 5 has no liveness for 600s"
    )


def test_join_and_release_drops_chunk_buffers():
    """Parked Deliver workers pin `chunks` AND `payload` unless the list
    is emptied while `payload` is still live. bytes cannot be weakref'd;
    emptying the list while we still hold `payload` is the same proof."""
    chunks = [bytes(range(256)), bytes(range(128))]
    payload = _join_and_release(chunks)
    assert payload == bytes(range(256)) + bytes(range(128))
    assert chunks == [], "pre-join chunk list still held after join"


def test_accept_mailbox_releases_chunks_after_join(servicer, monkeypatch):
    from mesh.runtime.backbone import server as server_mod

    state = servicer._run(RUN)
    _add_member(state, 5, 1, age_s=0.0)
    seen = {}
    orig = server_mod._join_and_release

    def spy(chunks):
        seen["n_before"] = len(chunks)
        payload = orig(chunks)
        seen["n_after"] = len(chunks)
        seen["chunks"] = chunks
        return payload

    monkeypatch.setattr(server_mod, "_join_and_release", spy)
    body = b"abcdef"
    head = _header(5, kind="evidence_batch", payload=body, idem="chunks-1")
    ack = servicer._accept_mailbox(
        iter(
            [
                pb.Frame(header=head, payload=body[:2]),
                pb.Frame(payload=body[2:4]),
                pb.Frame(payload=body[4:]),
            ]
        ),
        relayed=False,
    )
    assert ack.accepted, ack.error
    assert seen["n_before"] == 3
    assert seen["n_after"] == 0
    assert seen["chunks"] == []


def test_dead_composer_rows_swept_and_evidence_refused(servicer):
    state = servicer._run(RUN)
    _add_member(state, 5, 1, age_s=0.0)
    _add_member(state, 6, 1, age_s=0.0)
    assert _deliver(
        servicer, 5, kind="evidence_batch", payload=b"ev-dead", idem="e5"
    ).accepted
    assert _deliver(
        servicer, 5, kind="state_keyframe", payload=b"kf-keep", idem="k5"
    ).accepted
    assert _deliver(
        servicer, 5, kind="state", payload=b"st-drop", idem="s5"
    ).accepted
    assert _deliver(
        servicer, 6, kind="evidence_batch", payload=b"ev-live", idem="e6"
    ).accepted
    topic = _TOPIC_SLOT_BASE + 7
    assert _deliver(
        servicer, topic, kind="pubsub", payload=b'{"node":0,"step":1}',
        idem="hb-1",
    ).accepted

    state.members[5].last_seen = time.monotonic() - (HORIZON + 1.0)
    ack = _deliver(
        servicer, 5, kind="evidence_batch", payload=b"ev-late", idem="e5-late"
    )
    assert not ack.accepted
    assert ack.error == "mailbox_retired: composer 5 has no liveness for 600s"
    assert servicer._metrics.get("mailbox_dead_refused") == 1.0
    # Other kinds still store until the sweeper (control / keyframe).
    assert _deliver(
        servicer, 5, kind="repair_request", payload=b"rp", idem="rp5"
    ).accepted

    servicer._retire_dead_composer_mailboxes(state)
    box5 = state.mailbox(5)
    kinds = [item.header.kind for item in box5.items.values()]
    assert kinds == ["state_keyframe"], kinds
    assert list(box5.items.values())[0].payload == b"kf-keep"
    box6 = state.mailbox(6)
    assert [item.payload for item in box6.items.values()] == [b"ev-live"]
    tbox = state.mailbox(topic)
    assert len(tbox.items) == 1
    assert servicer._metrics.get("mailbox_dead_swept_rows") == 3.0  # ev+st+rp
    assert servicer._metrics.get("mailbox_dead_swept_bytes") == float(
        len(b"ev-dead") + len(b"st-drop") + len(b"rp")
    )


def test_dead_composer_sqlite_rows_swept_too(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_DEAD_COMPOSER_S", "600")
    db = str(tmp_path / "state.db")
    svc = BackboneServicer(
        BackboneConfig(
            region="relay_d",
            self_endpoint="127.0.0.1:0",
            peers=(),
            port=0,
            workers=2,
            store_path=db,
        )
    )
    svc._stop.set()
    try:
        state = svc._run(RUN)
        _add_member(state, 5, 1, age_s=0.0)
        _add_member(state, 6, 1, age_s=0.0)
        assert _deliver(
            svc, 5, kind="evidence_batch", payload=b"ev-dead", idem="e5"
        ).accepted
        assert _deliver(
            svc, 5, kind="state_keyframe", payload=b"kf-keep", idem="k5"
        ).accepted
        assert _deliver(
            svc, 6, kind="evidence_batch", payload=b"ev-live", idem="e6"
        ).accepted
        assert svc.store.count_mail(run_id=RUN, composer_id=5) == 2
        assert svc.store.count_mail(run_id=RUN, composer_id=6) == 1
        state.members[5].last_seen = time.monotonic() - (HORIZON + 1.0)
        svc._retire_dead_composer_mailboxes(state)
        assert svc.store.count_mail(run_id=RUN, composer_id=5) == 1
        assert svc.store.count_mail(run_id=RUN, composer_id=6) == 1
        kinds = [item.header.kind for item in state.mailbox(5).items.values()]
        assert kinds == ["state_keyframe"]
    finally:
        svc.shutdown()


def test_slow_but_live_composer_is_untouched(servicer):
    """last_seen inside the horizon -- even if they have not Polled recently
    relative to some other clock -- is live. Do not use poll cadence."""
    state = servicer._run(RUN)
    # 100s silent, horizon 600s: still live (Register cadence is 180s).
    _add_member(state, 5, 1, age_s=100.0)
    assert _deliver(
        servicer, 5, kind="evidence_batch", payload=b"ev", idem="e5"
    ).accepted
    servicer._retire_dead_composer_mailboxes(state)
    assert [item.payload for item in state.mailbox(5).items.values()] == [b"ev"]
    ack = _deliver(
        servicer, 5, kind="evidence_batch", payload=b"ev2", idem="e5b"
    )
    assert ack.accepted, ack.error
    assert servicer._metrics.get("mailbox_dead_swept_rows", 0.0) == 0.0
    assert servicer._metrics.get("mailbox_dead_refused", 0.0) == 0.0


def test_touch_keeps_a_slow_poller_alive(servicer):
    state = servicer._run(RUN)
    member = _add_member(state, 5, 1, age_s=HORIZON + 50.0)
    # A Poll/_touch_member is the liveness signal, not "did they drain".
    servicer._touch_member(state, 5)
    assert member.live
    assert (time.monotonic() - member.last_seen) < 1.0
    assert _deliver(
        servicer, 5, kind="evidence_batch", payload=b"ev", idem="e5"
    ).accepted
    servicer._retire_dead_composer_mailboxes(state)
    assert len(state.mailbox(5).items) == 1


def test_reregister_restores_acceptance(servicer):
    state = servicer._run(RUN)
    _add_member(state, 5, 1, age_s=HORIZON + 1.0)
    ack = _deliver(
        servicer, 5, kind="evidence_batch", payload=b"ev-dead", idem="e5"
    )
    assert not ack.accepted
    assert ack.error == "mailbox_retired: composer 5 has no liveness for 600s"
    resp = servicer.Register(
        pb.MembershipRequest(
            run_id=RUN,
            composer_id=5,
            node_id=1,
            weight=1.0,
            region="relay_d",
            world_size=2,
        ),
        None,
    )
    assert resp.accepted, resp.error
    ack = _deliver(
        servicer, 5, kind="evidence_batch", payload=b"ev-back", idem="e5-back"
    )
    assert ack.accepted, ack.error
    assert [item.payload for item in state.mailbox(5).items.values()] == [
        b"ev-back"
    ]


def test_kill_switch_disables_sweep_and_refuse(servicer, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_DEAD_COMPOSER_S", "0")
    state = servicer._run(RUN)
    _add_member(state, 5, 1, age_s=10_000.0)
    ack = _deliver(
        servicer, 5, kind="evidence_batch", payload=b"ev", idem="e5"
    )
    assert ack.accepted, ack.error
    servicer._retire_dead_composer_mailboxes(state)
    assert [item.payload for item in state.mailbox(5).items.values()] == [b"ev"]
    assert servicer._metrics.get("mailbox_dead_swept_rows", 0.0) == 0.0
    assert servicer._metrics.get("mailbox_dead_refused", 0.0) == 0.0


def test_unknown_dest_is_not_retired(servicer):
    """No member row => no liveness clock. Must not look dead."""
    state = servicer._run(RUN)
    ack = _deliver(
        servicer, 9, kind="evidence_batch", payload=b"ev", idem="e9"
    )
    assert ack.accepted, ack.error
    servicer._retire_dead_composer_mailboxes(state)
    assert len(state.mailbox(9).items) == 1


def test_fanout_skips_dead_dest(servicer):
    state = servicer._run(RUN)
    _add_member(state, 0, 0, age_s=0.0)
    _add_member(state, 5, 1, age_s=HORIZON + 1.0)
    _add_member(state, 6, 2, age_s=0.0)
    head = pb.Header(
        run_id=RUN,
        composer_id=0,
        dest_composer=_TOPIC_SLOT_BASE - 1,  # _FANOUT_ALL_SLOT
        idempotency_key="fan-1",
        kind="evidence_batch",
        total_bytes=4,
        dtype="opaque",
    )
    ack = servicer._accept_fanout(state, head, b"fan!", relayed=True)
    assert ack.accepted, ack.error
    assert len(state.mailbox(5).items) == 0
    assert [item.payload for item in state.mailbox(6).items.values()] == [b"fan!"]
    assert len(state.mailbox(0).items) == 0  # sender excluded
