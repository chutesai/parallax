"""Fold windows of an owner slot (EXPERT_AGG_DESIGN.md section 3.1), on the real slot worker.

No relay and no control store: the worker is the real one, built from a run object that seals
owner hosting, and rows are offered to it the way its relay client offers them (the controller
view, wire expert ids).  The kit's fold is the kit's.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pytest
import torch

from mesh.runtime import expert_owner_host as EOH
from mesh.runtime import expert_owner_hosts as OH
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from mesh.runtime.legacy_expert_profile import scale_1k_expert_lane_config

SLOTS = 2
SLOT = 1
WIRE_EXPERT = 5


def _worker(tmp_path: Path, monkeypatch, *, term: int = 1, seal: dict[str, str] | None = None) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
    cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "2"
    cfg["env"].update(seal or {})
    ro = {"run_id": "ce" * 16, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
          "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=term, state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / f"work{term}"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
    ))
    w.build()
    w.replay_journal()
    w.journal.open_for_append()
    return w


def _evidence(w: EOH.SlotWorker, *, cid: int, version: int, seq: int, expert: int = WIRE_EXPERT):
    key = ExpertStateKey(0, expert)
    st = w._state(0, expert)
    width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
    common = torch.Generator().manual_seed(100 + version)
    own = torch.Generator().manual_seed(cid * 31 + version + seq * 7)
    vec = (torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=own) * 0.2).to(torch.bfloat16)
    return encode_federated_head_evidence(
        vec, run_id=w.run_id, membership_epoch=0, key=key, composer_id=cid, base_version=version,
        base_checksum=st.checksum, snapshot_sequence=seq, source_step=seq, assignment_count=100,
        total_assignment_count=100, codec=w.policy.evidence_codec, semantics=w.policy.evidence_semantics,
        adapter_scaling="rslora",
    ).artifact


def _offer(w: EOH.SlotWorker, art) -> str:
    return str(EOH._ControllerView(w).receive_evidence(int(art.manifest.composer_id), art)).lower()


_BUMPED = {"at": 0.0, "folds": 0}


def _pass(w: EOH.SlotWorker) -> None:
    """One pass of the worker's loop, with its step clock (one step per fold, else one every 0.3 s)."""
    w._drive()
    now = time.monotonic()
    if len(w.folds) != _BUMPED["folds"] or now - _BUMPED["at"] >= 0.3:
        _BUMPED["folds"], _BUMPED["at"] = len(w.folds), now
        w.step += 1


def _drive_for(w: EOH.SlotWorker, seconds: float, *, until=None) -> None:
    dl = time.monotonic() + seconds
    while time.monotonic() < dl:
        _pass(w)
        if until is not None and until():
            return
        time.sleep(0.01)


def _wait_version(w: EOH.SlotWorker, version: int, seconds: float = 20.0) -> None:
    """Drive until the expert's folded version is the one the slot serves."""
    _drive_for(w, seconds, until=lambda: int(w._state(0, WIRE_EXPERT, checksum=False).base_version) >= version)
    assert int(w._state(0, WIRE_EXPERT).base_version) == version


def _close(w: EOH.SlotWorker) -> None:
    w.controller.close()
    w.journal.close()


def test_rows_that_arrive_one_by_one_fold_as_one_version_when_the_window_closes(tmp_path: Path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, seal={
        "MESH_EVL_OWNER_HOST_WINDOW_S": "1.5", "MESH_EVL_OWNER_HOST_WINDOW_ROWS": "64",
    })
    try:
        for n in range(6):
            assert "admitted" in _offer(w, _evidence(w, cid=20_000 + n, version=0, seq=1))
            # The worker's loop runs between arrivals, as it does in a real slot.
            for _ in range(5):
                _pass(w)
                time.sleep(0.01)
        _drive_for(w, 20.0, until=lambda: len(w.folds) >= 1)
        _drive_for(w, 1.0)
        assert [len(f["contributors"]) for f in w.folds] == [6], [f["contributors"] for f in w.folds]
        assert w.folds[0]["contributors"] == [20_000 + n for n in range(6)]
        assert int(w._state(0, WIRE_EXPERT).base_version) == 1
    finally:
        _close(w)


def test_a_window_closes_early_when_enough_rows_wait(tmp_path: Path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, seal={
        "MESH_EVL_OWNER_HOST_WINDOW_S": "60", "MESH_EVL_OWNER_HOST_WINDOW_ROWS": "4",
    })
    try:
        t0 = time.monotonic()
        for n in range(3):
            assert "admitted" in _offer(w, _evidence(w, cid=20_000 + n, version=0, seq=1))
        _drive_for(w, 1.5)
        assert w.folds == [], "three rows are fewer than the sealed count and the window is a minute"
        assert "admitted" in _offer(w, _evidence(w, cid=20_003, version=0, seq=1))
        _drive_for(w, 20.0, until=lambda: len(w.folds) >= 1)
        assert time.monotonic() - t0 < 30.0
        assert [len(f["contributors"]) for f in w.folds] == [4]
    finally:
        _close(w)


def test_a_window_hands_over_at_most_the_sealed_rows_in_sender_order_and_keeps_the_rest(tmp_path: Path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, seal={
        "MESH_EVL_OWNER_HOST_WINDOW_S": "1.0", "MESH_EVL_OWNER_HOST_WINDOW_MAX_ROWS": "4",
        "MESH_EVL_OWNER_HOST_WINDOW_ROWS": "64", "MESH_EVL_OWNER_HOST_WINDOW_MIN_INTERVAL_S": "1.0",
    })
    try:
        # Seven senders, arriving in descending id.
        for n in reversed(range(7)):
            assert "admitted" in _offer(w, _evidence(w, cid=20_000 + n, version=0, seq=1))
            time.sleep(0.02)
        _drive_for(w, 20.0, until=lambda: len(w.folds) >= 2)
        _drive_for(w, 1.0)
        got = [f["contributors"] for f in w.folds]
        # The four that waited longest first (ids 6, 5, 4, 3), each fold in ascending sender id.
        assert got == [[20_003, 20_004, 20_005, 20_006], [20_000, 20_001, 20_002]], got
    finally:
        _close(w)


def test_an_expert_is_not_folded_again_before_the_sealed_interval(tmp_path: Path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, seal={
        "MESH_EVL_OWNER_HOST_WINDOW_S": "0.3", "MESH_EVL_OWNER_HOST_WINDOW_ROWS": "2",
        "MESH_EVL_OWNER_HOST_WINDOW_MIN_INTERVAL_S": "4.0",
    })
    try:
        for n in range(2):
            _offer(w, _evidence(w, cid=20_000 + n, version=0, seq=1))
        _drive_for(w, 20.0, until=lambda: len(w.folds) >= 1)
        assert len(w.folds) == 1
        first = time.monotonic()
        _wait_version(w, 1)
        for n in range(2):
            assert "admitted" in _offer(w, _evidence(w, cid=20_000 + n, version=1, seq=2))
        _drive_for(w, 2.0)
        assert len(w.folds) == 1, "two rows wait and the window is 0.3 s, but the interval is 4 s"
        _drive_for(w, 20.0, until=lambda: len(w.folds) >= 2)
        assert len(w.folds) == 2 and time.monotonic() - first >= 3.0
        _wait_version(w, 2)
    finally:
        _close(w)


def test_a_waiting_row_is_held_for_acknowledgement_and_a_senders_newer_row_replaces_it(tmp_path: Path, monkeypatch):
    w = _worker(tmp_path, monkeypatch, seal={"MESH_EVL_OWNER_HOST_WINDOW_S": "60"})
    try:
        view = EOH._ControllerView(w)
        a = _evidence(w, cid=20_000, version=0, seq=1)
        b = _evidence(w, cid=20_001, version=0, seq=1)
        assert "admitted" in _offer(w, a) and "admitted" in _offer(w, b)
        assert "duplicate" in _offer(w, a)
        _drive_for(w, 0.5)
        held = view.evidence_ack_held_keys()
        assert str(a.manifest.idempotency_key) in held and str(b.manifest.idempotency_key) in held
        # The same sender's later row for the same expert takes the earlier one's place.
        a2 = _evidence(w, cid=20_000, version=0, seq=2)
        assert "admitted" in _offer(w, a2)
        held = view.evidence_ack_held_keys()
        assert str(a2.manifest.idempotency_key) in held
        assert str(a.manifest.idempotency_key) not in held
        assert w.folds == []
        assert w.window.summary()["rows_waiting"] == 2
    finally:
        _close(w)


def test_another_holder_replays_windowed_folds_to_the_same_state(tmp_path: Path, monkeypatch):
    seal = {"MESH_EVL_OWNER_HOST_WINDOW_S": "0.5", "MESH_EVL_OWNER_HOST_WINDOW_MIN_INTERVAL_S": "0.2"}
    w = _worker(tmp_path, monkeypatch, seal=seal)
    try:
        for version in (0, 1):
            for n in range(5):
                assert "admitted" in _offer(w, _evidence(w, cid=20_000 + n, version=version, seq=version + 1))
            _drive_for(w, 20.0, until=lambda v=version: len(w.folds) >= v + 1)
            _wait_version(w, version + 1)
        assert [len(f["contributors"]) for f in w.folds] == [5, 5]
        want = w._state(0, WIRE_EXPERT)
        want_checksum, want_codes = want.checksum, want.codes.clone()
    finally:
        _close(w)
    w2 = _worker_no_open(tmp_path, monkeypatch, term=2, seal=seal)
    try:
        st = w2._state(0, WIRE_EXPERT)
        assert w2.replayed_folds == 2 and int(st.base_version) == 2
        assert st.checksum == want_checksum and torch.equal(st.codes, want_codes)
    finally:
        w2.controller.close()


def _worker_no_open(tmp_path: Path, monkeypatch, *, term: int, seal: dict[str, str]) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
    cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "2"
    cfg["env"].update(seal)
    ro = {"run_id": "ce" * 16, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
          "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=term, state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / f"work{term}"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
    ))
    w.build()
    w.replay_journal()
    return w


def test_a_window_key_without_the_window_itself_is_refused(tmp_path: Path, monkeypatch):
    with pytest.raises((SystemExit, ValueError), match="MESH_EVL_OWNER_HOST_WINDOW_S"):
        _worker(tmp_path, monkeypatch, seal={"MESH_EVL_OWNER_HOST_WINDOW_ROWS": "4"})


def test_with_no_window_sealed_rows_go_straight_to_the_kit_as_before(tmp_path: Path, monkeypatch):
    w = _worker(tmp_path, monkeypatch)
    try:
        assert w.window is None
        for n in range(2):
            assert "admitted" in _offer(w, _evidence(w, cid=20_000 + n, version=0, seq=1))
        # The sealed quorum of two folds at once, as it always did.
        _drive_for(w, 20.0, until=lambda: len(w.folds) >= 1)
        assert [len(f["contributors"]) for f in w.folds] == [2]
    finally:
        _close(w)


def test_the_order_in_which_rows_arrive_does_not_change_the_fold(tmp_path: Path, monkeypatch):
    """The rows of a fold are summed in ascending sender id whatever order they arrived in (through
    an aggregator, a shadow, or directly after a ban): two holders given the same nine rows in
    opposite orders publish the same parameters, bit for bit, over two folds."""
    seal = {"MESH_EVL_OWNER_HOST_WINDOW_S": "1.0", "MESH_EVL_OWNER_HOST_WINDOW_MIN_INTERVAL_S": "0.2"}
    got = []
    for name, flip in (("forward", False), ("backward", True)):
        w = _worker(tmp_path / name, monkeypatch, seal=seal)
        try:
            for version in (0, 1):
                rows = [_evidence(w, cid=20_000 + n, version=version, seq=version + 1) for n in range(9)]
                for a in (reversed(rows) if flip else rows):
                    assert "admitted" in _offer(w, a)
                    time.sleep(0.01)
                _drive_for(w, 20.0, until=lambda v=version: len(w.folds) >= v + 1)
                _wait_version(w, version + 1)
            st = w._state(0, WIRE_EXPERT)
            got.append((st.checksum, st.codes.clone(), [f["contributors"] for f in w.folds]))
        finally:
            _close(w)
    assert got[0][2] == got[1][2] == [[20_000 + n for n in range(9)]] * 2
    assert got[0][0] == got[1][0] and torch.equal(got[0][1], got[1][1])


def _idle_for_many_steps(w: EOH.SlotWorker) -> None:
    """The worker's step clock runs on for 700 steps and twelve minutes of the kit's recovery clock
    while nobody sends this slot anything."""
    t0 = time.time()
    for i in range(1, 13):
        w.step += 60
        _pass(w)
        w.controller._sweep_key_recovery(w.step, now=t0 + 61.0 * i)
        _pass(w)


def test_an_expert_nobody_sends_rows_for_is_left_alone_under_a_window(tmp_path: Path, monkeypatch):
    """Found at 256 learners (an unpublished measurement): 251 of 1,052 version steps
    were full copies the kit minted for experts that had merely had no rows for about a hundred of
    the worker's steps (its recovery ladder for a key that is stuck: a repair keyframe, then
    quarantine fences).  Every one was pulled by every learner that routes to the expert."""
    w = _worker(tmp_path, monkeypatch, seal={"MESH_EVL_OWNER_HOST_WINDOW_S": "60"})
    try:
        _idle_for_many_steps(w)
        states = {str(k.wire_key): r.state for k, r in w.controller._key_recovery().items()}
        assert w.rekeys == [], w.rekeys
        assert all(s == "HEALTHY" for s in states.values()), states
        assert all(int(w._state(0, e, checksum=False).base_version) == 0 for e in w.owned)
        # rows that arrive afterwards fold as usual
        for n in range(3):
            assert "admitted" in _offer(w, _evidence(w, cid=20_000 + n, version=0, seq=1))
        w.window._opened[f"moe0.expert{WIRE_EXPERT}"] -= 120.0
        _drive_for(w, 20.0, until=lambda: len(w.folds) >= 1)
        assert [len(f["contributors"]) for f in w.folds] == [3]
    finally:
        _close(w)
