"""The slot worker in one process: expert ids across the wire boundary, the journal, and replay.

No relay and no control store are contacted here (the end-to-end proof does
that).  The worker is the real one, built from a run object that seals owner
hosting; evidence is offered to it the way its relay client would.
"""
from __future__ import annotations

import argparse
import hashlib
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
SLOT = 1            # holds wire experts 1, 3, 5, 7 of each layer: local 0, 1, 2, 3
WIRE_EXPERT = 5     # local 2


def _worker(tmp_path: Path, monkeypatch, *, term: int = 1) -> EOH.SlotWorker:
    cfg = scale_1k_expert_lane_config(sample_k=0, owner_host_slots=SLOTS, poll_auth=True, reanchor_lag=3)
    cfg["env"]["MESH_EVL_OWNER_HOST_QUORUM"] = "2"
    ro = {"run_id": "cd" * 16, "model": {"shape_id": "fine3_p2_e8_k2_d128_cpu", "adapter_rank": 8},
          "legacy_trunk_home": {"relays": ["127.0.0.1:1"], "expert_lane_config": cfg}}
    monkeypatch.setattr(OH, "_load_run_object", lambda _p, **_kw: ro)
    w = EOH.SlotWorker(argparse.Namespace(
        slot=SLOT, term=term, state_dir=str(tmp_path / "state"), work_dir=str(tmp_path / f"work{term}"),
        run_object="unused", etcd="127.0.0.1:1", relay="127.0.0.1:1", relay_region="r0",
        host_key_dir=str(tmp_path / "key"), threads=1, status_period_s=2.0, replay_fold_timeout_s=30.0,
    ))
    w.build()
    return w


def _evidence(w: EOH.SlotWorker, *, cid: int, version: int, seq: int):
    key = ExpertStateKey(0, WIRE_EXPERT)
    st = w._state(0, WIRE_EXPERT)
    width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
    common = torch.Generator().manual_seed(100 + version)
    own = torch.Generator().manual_seed(cid * 31 + version)
    vec = (torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=own) * 0.2).to(torch.bfloat16)
    return encode_federated_head_evidence(
        vec, run_id=w.run_id, membership_epoch=0, key=key, composer_id=cid, base_version=version,
        base_checksum=st.checksum, snapshot_sequence=seq, source_step=seq, assignment_count=100,
        total_assignment_count=100, codec=w.policy.evidence_codec, semantics=w.policy.evidence_semantics,
        adapter_scaling="rslora",
    ).artifact


def _fold_to(w: EOH.SlotWorker, version: int) -> None:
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


def test_wire_ids_journal_and_replay(tmp_path: Path, monkeypatch):
    w = _worker(tmp_path, monkeypatch)
    try:
        assert w.owned == [1, 3, 5, 7] and w.n_local == 4
        w.replay_journal()
        w.journal.open_for_append()
        genesis = w._state(0, WIRE_EXPERT).checksum
        other_before = w._state(0, 3).checksum
        sent: dict[int, list] = {}
        for version in (0, 1, 2):
            arts = [_evidence(w, cid=20_000 + n, version=version, seq=version + 1) for n in range(3)]
            sent[version] = arts
            for a in arts:
                # What the relay client calls: the controller view, with the wire expert id.
                disp = EOH._ControllerView(w).receive_evidence(int(a.manifest.composer_id), a)
                assert "admitted" in str(disp).lower(), disp
            # A row delivered a second time while its first copy waits: a duplicate, and the
            # fold that follows must still find the learner's bytes for its journal.
            again = EOH._ControllerView(w).receive_evidence(int(arts[0].manifest.composer_id), arts[0])
            assert "duplicate" in str(again).lower(), again
            _fold_to(w, version + 1)
        final = w._state(0, WIRE_EXPERT)
        assert final.checksum != genesis
        # Only the addressed expert moved.
        assert w._state(0, 3).checksum == other_before and int(w._state(0, 3).base_version) == 0
        # An expert of another slot is not accepted.
        foreign = encode_federated_head_evidence(
            torch.randn(2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])).to(torch.bfloat16),
            run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(0, 4), composer_id=20_000, base_version=0,
            snapshot_sequence=9, source_step=9, assignment_count=100, total_assignment_count=100,
            codec=w.policy.evidence_codec, semantics=w.policy.evidence_semantics, adapter_scaling="rslora",
        ).artifact
        assert str(w._offer(20_000, foreign)).lower().endswith("dropped")

        # The journal speaks wire ids and holds the learners' own bytes.
        entries = EOH.FoldJournal.read_slot(tmp_path / "state" / f"slot_{SLOT:04d}")
        assert [e["wire_key"] for e in entries] == ["moe0.expert5"] * 3
        assert [int(e["new_version"]) for e in entries] == [1, 2, 3]
        for version, e in enumerate(entries):
            assert sorted(bytes(r) for r in e["rows"]) == sorted(a.to_bytes() for a in sent[version])
        # What the worker would publish carries the wire id.
        assert set(w._replay_artifacts) == {"moe0.expert5"}
        assert int(w._replay_artifacts["moe0.expert5"].manifest.new_version) == 3
        assert [f["wire_key"] for f in w.folds] == ["moe0.expert5"] * 3
        for f in w.folds:
            assert all(i.split(":")[2] == "moe0.expert5" for i in f["evidence_ids"])
        want_checksum, want_codes = final.checksum, final.codes.clone()
    finally:
        w.controller.close()
        w.journal.close()

    # Another holder at the next term rebuilds the slot from the journal alone.
    w2 = _worker(tmp_path, monkeypatch, term=2)
    try:
        w2.replay_journal()
        st = w2._state(0, WIRE_EXPERT)
        assert w2.replayed_folds == 3
        assert int(st.base_version) == 3 and st.checksum == want_checksum
        assert torch.equal(st.codes, want_codes)
        # Rows it replayed are known: a relay redelivery of one is a duplicate, not a second fold.
        again = w2._offer(20_000, sent[2][0])
        assert "duplicate" in str(again).lower()
    finally:
        w2.controller.close()

    # A journal whose recorded result the replay cannot reproduce stops the holder.
    jpath = tmp_path / "state" / f"slot_{SLOT:04d}" / "folds.t000001.journal"
    from mesh.wire import cbor
    import struct, zlib

    recs, _ = EOH.FoldJournal._read_file(jpath)
    recs[-1]["new_checksum"] = hashlib.sha256(b"tampered").hexdigest()
    with open(jpath, "wb") as fh:
        for r in recs:
            body = cbor.encode(r)
            fh.write(EOH.JOURNAL_MAGIC + struct.pack("<II", len(body), zlib.crc32(body) & 0xFFFFFFFF) + body)
    w3 = _worker(tmp_path, monkeypatch, term=3)
    try:
        with pytest.raises(RuntimeError, match="diverged"):
            w3.replay_journal()
    finally:
        w3.controller.close()
