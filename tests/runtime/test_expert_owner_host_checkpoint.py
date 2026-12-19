"""Slot checkpoints: a new holder starts from the last checkpoint, not from the first version.

The slot worker is the real one, in this process (no relay, no control
store: the end-to-end proof does that).  "A" holds the slot at term 1 and
keeps running as the twin that never lost it; "B" takes the slot at term 2.

Before checkpoints existed a new holder replayed every fold since the first
version (at launch shape 288 to 333 s for 7 or 8 folds per slot) and the
journal was never shortened.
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

SLOTS, SLOT, WIRE_EXPERT = 2, 1, 5
WK = f"moe0.expert{WIRE_EXPERT}"


def _worker(tmp_path: Path, monkeypatch, *, term: int, history: str = "drop") -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
    cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "2"
    ro = {"run_id": "cd" * 16, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
          "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=term, state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / f"work{term}"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / f"key{term}"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
        checkpoint_every_folds=0, checkpoint_every_s=0.0, journal_history=history,
    ))
    w.build()
    return w


def _row(w, *, cid: int, version: int, checksum: str, seq: int):
    width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
    common = torch.Generator().manual_seed(100 + seq)
    own = torch.Generator().manual_seed(cid * 31 + seq)
    vec = (torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=own) * 0.2).to(torch.bfloat16)
    return encode_federated_head_evidence(
        vec, run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(0, WIRE_EXPERT), composer_id=cid,
        base_version=version, base_checksum=checksum, snapshot_sequence=seq, source_step=seq, assignment_count=100,
        total_assignment_count=100, codec=w.policy.evidence_codec, semantics=w.policy.evidence_semantics,
        adapter_scaling="rslora",
    ).artifact


def _fold_to(w, version: int) -> None:
    w.step += 1
    seen = len(w.folds)
    dl = time.monotonic() + 20.0
    bumped = time.monotonic()
    while time.monotonic() < dl and int(w._state(0, WIRE_EXPERT, checksum=False).base_version) < version:
        if len(w.folds) > seen or time.monotonic() - bumped >= 0.3:
            seen = len(w.folds)
            w.step += 1
            bumped = time.monotonic()
        w._drive()
        time.sleep(0.005)
    assert int(w._state(0, WIRE_EXPERT).base_version) == version


def _round(workers, version: int, checksums: dict[int, str]):
    """One fold of the expert on every worker given, from the same rows: three learners on the
    current version and, from version 1 on, one learner still on the version before."""
    first = workers[0]
    rows = [_row(first, cid=20_000 + n, version=version, checksum=checksums[version], seq=version + 1) for n in range(3)]
    if version >= 1:
        rows.append(_row(first, cid=20_009, version=version - 1, checksum=checksums[version - 1], seq=version + 1))
    for w in workers:
        for a in rows:
            disp = EOH._ControllerView(w).receive_evidence(int(a.manifest.composer_id), a)
            assert "admitted" in str(disp).lower(), disp
        _fold_to(w, version + 1)
    checksums[version + 1] = first._state(0, WIRE_EXPERT).checksum
    for w in workers[1:]:
        assert w._state(0, WIRE_EXPERT).checksum == checksums[version + 1], f"the holders differ at version {version + 1}"
    return rows


def _checkpoint(w):
    fn = getattr(w, "maybe_checkpoint", None)
    return fn(force=True) if fn is not None else None


def _history(tmp_path, monkeypatch, *, history: str):
    a = _worker(tmp_path, monkeypatch, term=1, history=history)
    a.replay_journal()
    a.journal.open_for_append()
    checksums = {0: a._state(0, WIRE_EXPERT).checksum}
    sent = {v: _round([a], v, checksums) for v in (0, 1, 2)}
    info = _checkpoint(a)
    for v in (3, 4):
        sent[v] = _round([a], v, checksums)
    return a, checksums, sent, info


def test_a_new_holder_starts_from_the_checkpoint_and_replays_only_what_follows(tmp_path: Path, monkeypatch):
    a, checksums, sent, info = _history(tmp_path, monkeypatch, history="drop")
    b = None
    try:
        final = a._state(0, WIRE_EXPERT)
        b = _worker(tmp_path, monkeypatch, term=2, history="keep")
        b.replay_journal()
        # Five folds were made; three are in the checkpoint; two are replayed.
        assert b.replayed_folds == 2
        assert info is not None and info["experts_written"] == 1
        assert b.restored["term"] == 1 and b.restored["journal_entries_after_it"] == 2
        st = b._state(0, WIRE_EXPERT)
        assert int(st.base_version) == 5 and st.checksum == final.checksum and torch.equal(st.codes, final.codes)
        # The journal file the checkpoint covers is gone: the journal no longer grows without bound.
        names = sorted(p.name for p in (tmp_path / "state" / f"slot_{SLOT:04d}").glob("folds.t*.journal"))
        assert names == ["folds.t000001.b000000003.journal"], names
        assert [int(e["new_version"]) for e in EOH.FoldJournal.read_slot(tmp_path / "state" / f"slot_{SLOT:04d}")] == [4, 5]
        b.journal.open_for_append()
        assert b.checkpoint_on_taking_the_slot() is not None      # what a holder does before it serves
        # Rows the relay delivers again because their acknowledgement died with the old holder:
        # one folded before the checkpoint and one folded after it.  Neither is folded twice.
        assert "duplicate" in str(b._offer(20_000, sent[2][0])).lower()
        assert "duplicate" in str(b._offer(20_000, sent[4][0])).lower()
        # From here the new holder and the holder that never lost the slot make the same folds,
        # bit for bit, including a row that is still based on a version from before the takeover.
        for v in (5, 6, 7, 8, 9):
            _round([a, b], v, checksums)
        assert torch.equal(a._state(0, WIRE_EXPERT).codes, b._state(0, WIRE_EXPERT).codes)
        # What an auditor reads back: every entry still on disk, across both holders' files.
        # (The first end-to-end run lost the new holder's entries after its first checkpoint:
        # a second, empty file of the new term broke the numbering.)
        assert _checkpoint(b) is not None
        for v in (10, 11):
            _round([a, b], v, checksums)
        assert _checkpoint(b) is not None
        _round([a, b], 12, checksums)
        on_disk = [int(e["new_version"]) for e in EOH.FoldJournal.read_slot(tmp_path / "state" / f"slot_{SLOT:04d}")
                   if int(e["term"]) == 2]
        assert on_disk == [6, 7, 8, 9, 10, 11, 12, 13], on_disk
        # The new holder checkpoints in its own term; the earlier term's files are superseded.
        info_b = _checkpoint(b)
        ck = tmp_path / "state" / f"slot_{SLOT:04d}" / "checkpoint"
        assert sorted(p.name for p in ck.glob("manifest.t*.cbor")) == ["manifest.t000002.cbor"]
        assert info_b["experts_written"] == 1 and len(list(ck.glob("*.bin"))) == 1
    finally:
        for w in (a, b):
            if w is not None:
                w.controller.close()
                w.journal.close()


def test_a_checkpoint_file_that_was_altered_is_not_used(tmp_path: Path, monkeypatch):
    a, checksums, sent, _info = _history(tmp_path, monkeypatch, history="keep")
    final = a._state(0, WIRE_EXPERT)
    a.controller.close()
    a.journal.close()
    ck = tmp_path / "state" / f"slot_{SLOT:04d}" / "checkpoint"
    (bin_file,) = list(ck.glob("*.bin"))
    raw = bytearray(bin_file.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    bin_file.write_bytes(bytes(raw))
    # With the journal's history kept the holder falls back to the whole journal and still arrives.
    b = _worker(tmp_path, monkeypatch, term=2, history="keep")
    try:
        b.replay_journal()
        assert b.restored == {} and b.replayed_folds == 5
        assert b._state(0, WIRE_EXPERT).checksum == final.checksum
    finally:
        b.controller.close()
    # A manifest somebody rewrote without the host key counts for nothing either.
    from mesh.wire import cbor

    (mpath,) = list(ck.glob("manifest.t*.cbor"))
    obj = cbor.decode(mpath.read_bytes())
    body = cbor.decode(bytes(obj["body"]))
    body["coverage"] = {"1": 5}
    mpath.write_bytes(cbor.encode({"body": cbor.encode(body), "sig": bytes(obj["sig"])}))
    store = EOH.SlotCheckpointStore(tmp_path / "state" / f"slot_{SLOT:04d}", term=2, slot=SLOT, run_id="cd" * 16)
    assert store.read_manifests() == []


def test_without_the_journal_history_an_unusable_checkpoint_stops_the_holder(tmp_path: Path, monkeypatch):
    a, _checksums, _sent, _info = _history(tmp_path, monkeypatch, history="drop")
    a.controller.close()
    a.journal.close()
    ck = tmp_path / "state" / f"slot_{SLOT:04d}" / "checkpoint"
    (bin_file,) = list(ck.glob("*.bin"))
    raw = bytearray(bin_file.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    bin_file.write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="no usable checkpoint"):
        _worker(tmp_path, monkeypatch, term=2)


@pytest.mark.parametrize("history", ["keep", "drop"])
def test_a_checkpoint_written_by_a_holder_after_it_lost_the_slot_is_ignored(tmp_path: Path, monkeypatch, history):
    a, checksums, sent, _info = _history(tmp_path, monkeypatch, history=history)
    b = c = None
    try:
        final_at_takeover = a._state(0, WIRE_EXPERT).checksum
        b = _worker(tmp_path, monkeypatch, term=2, history=history)
        b.replay_journal()
        b.journal.open_for_append()          # B's seal: five entries of term 1 count, no more
        assert b.checkpoint_on_taking_the_slot() is not None   # what a holder does before it serves
        # A has not noticed: it folds once more and checkpoints, which rewrites its manifest and
        # deletes the file its earlier checkpoint named.  Nobody may build on that, and B's
        # checkpoint must not depend on anything A can still delete.
        _round([a], 5, dict(checksums))
        assert _checkpoint(a) is not None
        c = _worker(tmp_path, monkeypatch, term=3, history=history)
        c.replay_journal()
        assert c.restored["term"] == 2 and c.replayed_folds == 0
        st = c._state(0, WIRE_EXPERT)
        assert int(st.base_version) == 5 and st.checksum == final_at_takeover
    finally:
        for w in (a, b, c):
            if w is not None:
                w.controller.close()
                w.journal.close()


@pytest.mark.parametrize("seed", list(range(8)))
def test_a_restored_holder_folds_like_one_that_never_lost_the_slot_with_absent_and_lagging_learners(
    tmp_path: Path, monkeypatch, seed
):
    """Learners come and go and some are a few versions behind.  A holder restored from a
    checkpoint must make every later fold exactly as the holder that kept the slot makes it.
    (A small end-to-end run at 4180696c3 failed its independent check on every version of one
    expert after the takeover: the first checkpoints did not carry which row of each
    contributor the kit had consumed last.  Seed 0 reproduces it.)"""
    import random

    rnd = random.Random(seed)
    seqs: dict[int, int] = {}

    def one_round(workers, version):
        cids = sorted({c for c in range(20_000, 20_008) if rnd.random() < 0.7} | {20_000, 20_001})
        rows = []
        for c in cids:
            base = max(0, version - rnd.choice([0, 0, 0, 1, 2, 3]))
            seqs[c] = seqs.get(c, 0) + 1
            rows.append(_row(workers[0], cid=c, version=base, checksum=checksums[base], seq=seqs[c]))
        for w in workers:
            for a_row in rows:
                EOH._ControllerView(w).receive_evidence(int(a_row.manifest.composer_id), a_row)
            _fold_to(w, version + 1)
        checksums[version + 1] = workers[0]._state(0, WIRE_EXPERT).checksum
        for w in workers[1:]:
            assert w._state(0, WIRE_EXPERT).checksum == checksums[version + 1], f"the holders differ at version {version + 1}"

    a = _worker(tmp_path, monkeypatch, term=1, history="keep")
    b = None
    try:
        a.replay_journal()
        a.journal.open_for_append()
        checksums = {0: a._state(0, WIRE_EXPERT).checksum}
        before = rnd.randint(4, 9)
        for v in range(before):
            one_round([a], v)
        assert _checkpoint(a) is not None
        b = _worker(tmp_path, monkeypatch, term=2, history="keep")
        b.replay_journal()
        b.journal.open_for_append()
        assert b.restored and b.replayed_folds == 0
        for v in range(before, before + 14):
            one_round([a, b], v)
    finally:
        for w in (a, b):
            if w is not None:
                w.controller.close()
                w.journal.close()


def _fold_expert(w, expert: int, seq: int) -> str:
    """One fold of ``expert`` from three learners; returns the new checksum."""
    st = w._state(0, expert)
    version = int(st.base_version)
    width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
    for cid in (20_000, 20_001, 20_002):
        vec = (torch.randn(width, generator=torch.Generator().manual_seed(expert * 1000 + cid + seq)) * 0.7).to(torch.bfloat16)
        art = encode_federated_head_evidence(
            vec, run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(0, expert), composer_id=cid,
            base_version=version, base_checksum=st.checksum, snapshot_sequence=seq, source_step=seq,
            assignment_count=100, total_assignment_count=100, codec=w.policy.evidence_codec,
            semantics=w.policy.evidence_semantics, adapter_scaling="rslora",
        ).artifact
        assert "admitted" in str(EOH._ControllerView(w).receive_evidence(cid, art)).lower()
    w.step += 1
    seen, bumped, dl = len(w.folds), time.monotonic(), time.monotonic() + 20.0
    while time.monotonic() < dl and int(w._state(0, expert, checksum=False).base_version) <= version:
        if len(w.folds) > seen or time.monotonic() - bumped >= 0.3:
            seen, bumped = len(w.folds), time.monotonic()
            w.step += 1
        w._drive()
        time.sleep(0.005)
    st = w._state(0, expert)
    assert int(st.base_version) == version + 1
    return st.checksum


def test_a_checkpoint_takes_the_experts_that_have_settled_and_the_rest_is_replayed(tmp_path: Path, monkeypatch):
    """At launch shape a slot is never idle: while one expert's fold is being activated another
    is already folding.  (First launch-shape run with checkpoints: none was ever written in 240 s
    of folding, and the new holder replayed 7 folds in 232 s.)  A checkpoint therefore holds each
    expert as of its own last settled version, and a new holder replays, per expert, what the
    journal has beyond that."""
    a = _worker(tmp_path, monkeypatch, term=1, history="drop")
    b = None
    try:
        a.replay_journal()
        a.journal.open_for_append()
        _fold_expert(a, 5, 1)
        _fold_expert(a, 7, 1)
        _fold_expert(a, 5, 2)
        # Expert 5 is "still being activated" when the checkpoint is due: only expert 7 is taken.
        real = a._settled_experts
        monkeypatch.setattr(a, "_settled_experts", lambda: [x for x in real() if x[1] == 7])
        info = a.maybe_checkpoint(force=True)
        assert info["experts_written"] == 1 and info["experts_not_settled_yet"] == 1
        monkeypatch.setattr(a, "_settled_experts", real)
        # Nothing of the journal may be deleted yet: its very first entry (expert 5) is not in the checkpoint.
        assert a.journal.files_deleted == 0
        want7 = _fold_expert(a, 7, 2)
        want5 = _fold_expert(a, 5, 3)
        b = _worker(tmp_path, monkeypatch, term=2)
        b.replay_journal()
        # Expert 7: one fold after its checkpoint.  Expert 5: all three of its folds.
        assert b.restored["experts"] == 1 and b.replayed_folds == 4
        assert b._state(0, 7).checksum == want7 and int(b._state(0, 7).base_version) == 2
        assert b._state(0, 5).checksum == want5 and int(b._state(0, 5).base_version) == 3
        # Once expert 5 has settled too, the old holder's next checkpoint covers the journal's start
        # and the covered file goes.
        info2 = a.maybe_checkpoint(force=True)
        assert info2["experts_written"] == 2 and info2["experts_not_settled_yet"] == 0
        assert a.journal.files_deleted >= 1
    finally:
        for w in (a, b):
            if w is not None:
                w.controller.close()
                w.journal.close()


def test_a_fold_is_brought_live_and_checkpointed_without_waiting_for_further_folds(tmp_path: Path, monkeypatch):
    """One fold pass, then ``settle``: the version is live and the checkpoint has it, with no
    further fold pass (each of which would first fold the next ready expert)."""
    a = _worker(tmp_path, monkeypatch, term=1, history="keep")
    b = t = None
    try:
        a.replay_journal()
        a.journal.open_for_append()
        t = _worker(tmp_path / "twin", monkeypatch, term=1, history="keep")
        t.replay_journal()
        t.journal.open_for_append()
        checksums = {0: a._state(0, WIRE_EXPERT).checksum}
        for version in range(4):
            rows = [_row(a, cid=20_000 + n, version=version, checksum=checksums[version], seq=version + 1) for n in range(3)]
            for w in (a, t):
                for r in rows:
                    assert "admitted" in str(EOH._ControllerView(w).receive_evidence(int(r.manifest.composer_id), r)).lower()
            # the twin is driven the ordinary way
            _fold_to(t, version + 1)
            # the holder under test: fold passes until the fold is made, then settle only
            a.step += 1
            dl = time.monotonic() + 20.0
            n_folds = len(a.folds)
            while time.monotonic() < dl and len(a.folds) == n_folds:
                a.controller._fold_ready_owner_evidence(completed_step=a.step)
                if len(a.folds) == n_folds:
                    a.step += 1
                    time.sleep(0.01)
            assert len(a.folds) == n_folds + 1
            assert a.settle() and int(a._state(0, WIRE_EXPERT).base_version) == version + 1
            checksums[version + 1] = a._state(0, WIRE_EXPERT).checksum
            assert checksums[version + 1] == t._state(0, WIRE_EXPERT).checksum
            info = a.maybe_checkpoint(force=True)
            assert info["experts_written"] == 1 and info["experts_not_settled_yet"] == 0
        b = _worker(tmp_path, monkeypatch, term=2, history="keep")
        b.replay_journal()
        assert b.replayed_folds == 0 and b._state(0, WIRE_EXPERT).checksum == checksums[4]
    finally:
        for w in (a, b, t):
            if w is not None:
                w.controller.close()
                w.journal.close()


def test_asking_what_has_settled_does_not_gather_any_experts_parameters(tmp_path: Path, monkeypatch):
    """The main loop asks on every pass which changed experts are live, and the status file lists every
    expert's version every two seconds.  Both used the kit's full state read, which gathers the expert's
    whole code bank (29 MB at launch shape): at 256 learners a slot's main thread was 80 percent busy
    between folds (an unpublished measurement).  They read the runtime's version counter now."""
    a = _worker(tmp_path, monkeypatch, term=1, history="keep")
    try:
        a.replay_journal()
        a.journal.open_for_append()
        checksums = {0: a._state(0, WIRE_EXPERT).checksum}
        for v in (0, 1):
            _round([a], v, checksums)
        assert a._dirty and a._live_version(0, WIRE_EXPERT) == int(a._state(0, WIRE_EXPERT).base_version) == 2
        calls = []
        real = a.bridge.read_authoritative_state
        monkeypatch.setattr(a.bridge, "read_authoritative_state", lambda **kw: calls.append(kw) or real(**kw))
        assert a._settled_experts() == [(0, WIRE_EXPERT)] and a._settled()
        a.phase = "serving"
        a._write_status()
        assert calls == []
        # with no checkpoint cadence nothing would ever take a settled expert off the list
        assert not a._checkpoints_on()
    finally:
        a.journal.close()


def test_waiting_for_a_publish_does_not_run_the_kits_step_clock(tmp_path: Path, monkeypatch):
    """A row's fold deadline is counted in steps.  ``settle`` advanced the step on every 50 ms pass
    while it waited for a publish, so at launch shape with fast folds a row reached its deadline in
    a second or two and was folded alone (an unpublished measurement: 1 to 7 rows per fold
    at a sealed quorum of 4)."""
    a = _worker(tmp_path, monkeypatch, term=1, history="keep")
    try:
        a.replay_journal()
        a.journal.open_for_append()
        a._dirty.add((0, WIRE_EXPERT))
        t0 = time.monotonic()
        monkeypatch.setattr(a, "_settled", lambda: time.monotonic() - t0 > 0.6)   # a publish that takes 0.6 s
        for name in ("_flush_state_batches", "_poll_state_publisher", "_activate_ready_state"):
            monkeypatch.setattr(a.controller, name, lambda *args, **kw: None)
        step0 = a.step
        assert a.settle(max_wait_s=5.0) is True
        assert 1 <= a.step - step0 <= 2, a.step - step0
    finally:
        a.journal.close()


def test_a_holder_that_took_a_slot_over_counts_idle_steps_once_a_second_for_its_first_minute(tmp_path: Path, monkeypatch):
    """Rows that waited through a takeover are often fewer than the quorum; the kit folds them at a
    deadline counted in the worker's steps, and an idle worker counted one step every 5 s."""
    first = _worker(tmp_path, monkeypatch, term=1, history="keep")
    try:
        assert first._idle_step_period(0.0) == 5.0 and first._idle_step_period(30.0) == 5.0
    finally:
        first.journal.close()
    later = _worker(tmp_path / "t2", monkeypatch, term=2, history="keep")
    try:
        assert later._idle_step_period(0.0) == 1.0 and later._idle_step_period(59.0) == 1.0
        assert later._idle_step_period(61.0) == 5.0
        later.args.takeover_fast_clock_s = 0.0
        assert later._idle_step_period(1.0) == 5.0
    finally:
        later.journal.close()
