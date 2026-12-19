"""Regression test for owner evidence roster slot preservation after _filter_and_subsample_owner_roster.

Reproduces the real failure seen on 4-owner CPU training:
`evidence_inbox.take_multi(...)` returns a `world_size`-length slot tuple
`(ev0, None, None, None)`, and `_filter_and_subsample_owner_roster` returns
compact present rows `(ev0,)`. Passing the compact tuple directly into
`bridge.commit_evidence_cohort` crashed with:
`ValueError: evidence roster must contain one slot per composer`.
"""
from __future__ import annotations

import types

import pytest

from mesh.model.federated_relora_controller import (
    FederatedReLoRAAsyncController,
    _remap_kept_roster_slots,
)
from mesh.runtime.federated_relora_evidence import ExpertStateKey, encode_federated_head_evidence


def _mk_ev(cid: int, *, base_ver: int = 0):
    import torch

    key = ExpertStateKey(0, 0)
    return encode_federated_head_evidence(
        torch.zeros(512, dtype=torch.bfloat16),
        run_id="r1",
        membership_epoch=0,
        key=key,
        composer_id=cid,
        base_version=base_ver,
        snapshot_sequence=1,
        source_step=26,
        assignment_count=10,
        total_assignment_count=10,
        codec="hq4",
        semantics="absolute",
    ).artifact


def test_remap_kept_roster_slots_preserves_world_size_slot_layout():
    """Filtering a sparse world_size=4 roster must preserve slot indexing for commit_evidence_cohort."""
    ev0 = _mk_ev(0)
    ev2 = _mk_ev(2)
    sparse = (ev0, None, ev2, None)
    ctrl = types.SimpleNamespace(composer_id=0, world_size=4, _metrics={})
    kept, unselected, rejected = FederatedReLoRAAsyncController._filter_and_subsample_owner_roster(
        ctrl, ExpertStateKey(0, 0), 0, sparse
    )
    assert len(kept) == 2
    assert unselected == ()
    assert rejected == ()
    slotted = _remap_kept_roster_slots(kept, world_size=4)
    assert len(slotted) == 4
    assert slotted[0] is ev0
    assert slotted[1] is None
    assert slotted[2] is ev2
    assert slotted[3] is None


def test_remap_kept_roster_slots_single_owner_row_in_4_owner_fleet():
    """A single owner row in world_size=4 must still yield a 4-slot tuple (not length 1)."""
    ev0 = _mk_ev(0)
    slotted = _remap_kept_roster_slots((ev0,), world_size=4)
    assert len(slotted) == 4
    assert slotted == (ev0, None, None, None)
