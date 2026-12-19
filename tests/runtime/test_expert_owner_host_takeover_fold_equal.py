"""A holder that took a slot over must fold exactly as the holder it replaced would have.

Two workers are given the same evidence in the same order: five rows that make
version 1, then six rows that were made against version 0 and are folded onto
version 1 (re-anchored).  One worker holds the slot throughout.  The other
starts at the next term, rebuilds version 1 from the journal and then folds
the six rows.  Version 2 must be the same parameters in both.

Found by the launch-shape run at 2ab8194cf (an unpublished measurement):
the first fold a new holder made from rows that had waited through the takeover
did not match the independent recomputation from the learners' signed evidence.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch

from mesh.runtime import expert_owner_host as EOH
from mesh.runtime.async_expert_state import ExpertStateKey
from mesh.runtime.federated_relora_evidence import encode_federated_head_evidence
from tests.runtime.test_expert_owner_host_slot_worker import WIRE_EXPERT, _worker


def _row(w: EOH.SlotWorker, *, cid: int, base_checksum: str, seq: int):
    width = 2 * w.shape["rank"] * (w.shape["inter"] + w.shape["d_in"])
    common = torch.Generator().manual_seed(100)
    own = torch.Generator().manual_seed(cid * 31)
    vec = (torch.randn(width, generator=common) * 0.8 + torch.randn(width, generator=own) * 0.2).to(torch.bfloat16)
    return encode_federated_head_evidence(
        vec, run_id=w.run_id, membership_epoch=0, key=ExpertStateKey(0, WIRE_EXPERT), composer_id=cid, base_version=0,
        base_checksum=base_checksum, snapshot_sequence=seq, source_step=seq, assignment_count=100 + cid % 7,
        total_assignment_count=100 + cid % 7, codec=w.policy.evidence_codec, semantics=w.policy.evidence_semantics,
        adapter_scaling="rslora",
    ).artifact


def _offer_all(w: EOH.SlotWorker, rows) -> None:
    for a in rows:
        disp = EOH._ControllerView(w).receive_evidence(int(a.manifest.composer_id), a)
        assert "admitted" in str(disp).lower(), disp


def _fold_to(w: EOH.SlotWorker, version: int) -> None:
    w.step += 1
    seen = len(w.folds)
    dl = time.monotonic() + 30.0
    bumped = time.monotonic()
    while time.monotonic() < dl and int(w._state(0, WIRE_EXPERT, checksum=False).base_version) < version:
        if len(w.folds) > seen or time.monotonic() - bumped >= 0.3:
            seen = len(w.folds)
            w.step += 1
            bumped = time.monotonic()
        w._drive()
        time.sleep(0.005)
    assert int(w._state(0, WIRE_EXPERT).base_version) == version


def test_first_fold_after_takeover_equals_the_fold_without_one(tmp_path: Path, monkeypatch):
    # The holder that keeps the slot.
    a = _worker(tmp_path / "a", monkeypatch)
    try:
        a.replay_journal()
        a.journal.open_for_append()
        genesis = a._state(0, WIRE_EXPERT).checksum
        first = [_row(a, cid=20_000 + n, base_checksum=genesis, seq=1) for n in range(5)]
        waited = [_row(a, cid=21_000 + n, base_checksum=genesis, seq=1) for n in range(6)]
        _offer_all(a, first)
        _fold_to(a, 1)
        v1 = a._state(0, WIRE_EXPERT)
        _offer_all(a, waited)
        _fold_to(a, 2)
        kept = a._state(0, WIRE_EXPERT)
        kept_codes = kept.codes.clone()
    finally:
        a.controller.close()
        a.journal.close()

    # The holder that is replaced after version 1 ...
    b1 = _worker(tmp_path / "b", monkeypatch)
    try:
        b1.replay_journal()
        b1.journal.open_for_append()
        _offer_all(b1, first)
        _fold_to(b1, 1)
        assert b1._state(0, WIRE_EXPERT).checksum == v1.checksum
    finally:
        b1.controller.close()
        b1.journal.close()
    # ... and the one that takes the slot over and folds the rows that waited.
    b2 = _worker(tmp_path / "b", monkeypatch, term=2)
    try:
        b2.replay_journal()
        b2.journal.open_for_append()
        assert b2.replayed_folds == 1 and b2._state(0, WIRE_EXPERT).checksum == v1.checksum
        _offer_all(b2, waited)
        _fold_to(b2, 2)
        took = b2._state(0, WIRE_EXPERT)
        differing = int((took.codes != kept_codes).sum())
        assert differing == 0, f"{differing} of {kept_codes.numel()} parameters differ after a takeover"
        assert took.checksum == kept.checksum
    finally:
        b2.controller.close()
        b2.journal.close()
