"""Failing-first test for EVL (epoch, term, version) ordering (finding 1 / item 2b).

Verifies that:
1. A higher-(epoch, term) keyframe at a LOWER version (and/or lower scale_version)
   re-roots the EVL slot instead of being dropped by a late old-term version.
2. A subsequent old-term frame (even at a higher version) is refused as term_regression.
3. Within the same (epoch, term), lower version keyframes are still rejected as stale.
"""
from __future__ import annotations

import pytest
import torch

from mesh.runtime.async_expert_state import ExpertStateArtifact, ExpertStateKey
from mesh.runtime.backbone.expert_log import ExpertVersionLog
from mesh.runtime.backbone.store import BackboneStore, BlobStore
from mesh.runtime.federated_relora_state import encode_federated_expert_state

RUN = "evl-order-t"
CODEC = "federated-relora-state-v2"
NUMEL = 40
CONTRIBUTORS = 4
ALPHAS = torch.tensor([0.5, 0.25], dtype=torch.float32)
CARRY = torch.zeros(6, dtype=torch.bfloat16)
KEY = ExpertStateKey(layer_index=0, expert_id=1)


def _codes(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-1, 2, (NUMEL,), dtype=torch.int8, generator=g)


def _kf(codes, *, version: int, scale_version: int, epoch: int, term: int, update_id: str) -> bytes:
    encoded = encode_federated_expert_state(
        torch.empty(0, dtype=torch.int8),
        codes,
        ALPHAS,
        CARRY,
        kind="keyframe",
        base_version=-1,
        new_version=version,
        scale_version=scale_version,
        contribution_sequences=torch.full((CONTRIBUTORS,), -1, dtype=torch.int64),
    )
    return ExpertStateArtifact.create(
        run_id=RUN,
        membership_epoch=epoch,
        key=KEY,
        kind="keyframe",
        codec=CODEC,
        base_version=-1,
        new_version=version,
        update_id=update_id,
        source_step=version * 10,
        activation_step=version * 10,
        base_checksum="",
        new_checksum=encoded.state_checksum,
        payload=encoded.payload,
        writer_term=term,
    ).to_bytes()


def test_higher_term_keyframe_at_lower_version_reroots_slot_and_fences_old_term(tmp_path, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_EVL", "1")
    store = BackboneStore(tmp_path / "bb.sqlite")
    log = ExpertVersionLog(RUN, store, allow_epoch_reroot=True)
    log._legacy_expert_lane_authorized = True
    log.start()
    try:
        # Late old-term writer landed version=5, scale_version=5 at (epoch=0, term=1).
        c_old = _codes(1)
        ok, entry_old, reason = log.append(
            _kf(c_old, version=5, scale_version=5, epoch=0, term=1, update_id="old-t1-v5"),
            composer_id=0,
        )
        assert ok, reason
        assert log.wait_applied(entry_old.lsn, 5.0)
        assert log.tail()[KEY.wire_key][0] == 5

        # New writer at (epoch=1, term=2) adopts from durable snapshot version=3, scale_version=3.
        # Under (epoch, term, version) ordering, this MUST re-root the slot (never wedged!).
        c_new = _codes(2)
        ok2, entry_new, reason2 = log.append(
            _kf(c_new, version=3, scale_version=3, epoch=1, term=2, update_id="new-t2-v3"),
            composer_id=1,
        )
        assert ok2, reason2
        assert log.wait_applied(entry_new.lsn, 5.0)
        slot = log._slots[KEY.wire_key]
        assert slot.membership_epoch == 1
        assert slot.writer_term == 2
        assert slot.version == 3
        assert slot.scale_version == 3
        assert log._counters.get("evl_term_reroots", 0) >= 1

        # A subsequent late old-term frame at an even higher version (v=99) MUST be refused.
        c_zombie = _codes(3)
        ok3, _e3, reason3 = log.append(
            _kf(c_zombie, version=99, scale_version=99, epoch=0, term=1, update_id="zombie-t1-v99"),
            composer_id=0,
        )
        assert not ok3
        assert reason3 == "term_regression"

        # Same (epoch=1, term=2) at a lower version (v=2) MUST still be rejected as stale.
        c_stale = _codes(4)
        ok4, entry_stale, reason4 = log.append(
            _kf(c_stale, version=2, scale_version=2, epoch=1, term=2, update_id="same-t2-v2"),
            composer_id=1,
        )
        assert ok4, reason4
        assert log.wait_applied(entry_stale.lsn, 5.0)
        assert log._slots[KEY.wire_key].version == 3
    finally:
        log.close()
        store.close()
