"""Failing-first tests for verifier pool spreading (W12 row 2.6) and opening poll backoff (W12 row 2.7)."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from mesh.control.services import native_initial_verifier as niv
from mesh.control.services.native_initial_ownership import NativeInitialization
from mesh.runtime import fleet_native_opening as fno
from mesh.wire import ids


def _make_mock_initial(num_owners: int = 16, num_verifiers: int = 8):
    """Build a minimal NativeInitialization stub with M independent trusted verifiers."""
    binding = {
        "run_genesis_id": "a" * 32,
        "run_id": "b" * 32,
        "lineage_id": "c" * 32,
    }
    roster = []
    owners_map = {}
    trusted = []
    for i in range(num_owners):
        pid = f"{i:064x}"
        row = {
            "block": i,
            "participant_id": pid,
            "incarnation": 1,
            "operator_id": f"op-{i}",
            "asn": 64512 + i,
        }
        roster.append(row)
        owners_map[i] = {**row, "capacity_class": "spark-gb10-128"}
        if i < num_verifiers:
            trusted.append(pid)

    run = {
        **binding,
        "geometry": {"B": num_owners},
        "native_initialization": {"v": 3, "owners": roster},
        "verification_policy": {"trusted_verifiers": trusted},
        "recompute_policy": {"mode": "same-class", "canonical_class": "spark-gb10-128"},
        "standby_policy": {"standby_generation": 1},
    }
    obj = object.__new__(NativeInitialization)
    obj.run = run
    obj.owners = owners_map
    obj.policy = SimpleNamespace(raw=b"policy-bytes")
    return obj


def test_verifier_pool_spreads_blocks_across_eligible_verifiers(monkeypatch):
    """Verifier selection spreads blocks deterministically across all eligible verifiers instead of overloading one."""
    monkeypatch.setenv("MESH_NATIVE_VERIFIER_POOL", "1")
    initial = _make_mock_initial(num_owners=32, num_verifiers=8)
    chosen_pids = []
    for block in range(32):
        verifier, _assign, _ctx = niv.selection(initial, block)
        assert verifier["participant_id"] != initial.owners[block]["participant_id"]
        chosen_pids.append(verifier["participant_id"])

    # Spread across multiple verifiers (at least 4 distinct out of 8 for 32 blocks)
    assert len(set(chosen_pids)) >= 4, f"verifier pool did not spread load: {set(chosen_pids)}"

    # Deterministic across repeated calls
    for block in range(8):
        v1, _, _ = niv.selection(initial, block)
        v2, _, _ = niv.selection(initial, block)
        assert v1["participant_id"] == v2["participant_id"]

    # Kill switch: MESH_NATIVE_VERIFIER_POOL=0 restores legacy first-eligible behavior (at most 2 verifiers: 0 and 1)
    monkeypatch.setenv("MESH_NATIVE_VERIFIER_POOL", "0")
    legacy_pids = {niv.selection(initial, b)[0]["participant_id"] for b in range(32)}
    assert len(legacy_pids) <= 2


def test_opening_poll_backoff_grows_exponentially_and_respects_kill_switch(monkeypatch):
    """OpeningPollBackoff backs off from initial_s up to max_s; kill switch restores 0.02/0.05s."""
    monkeypatch.setenv("MESH_OPENING_POLL_BACKOFF", "1")
    monkeypatch.setenv("MESH_OPENING_POLL_INITIAL_S", "0.05")
    monkeypatch.setenv("MESH_OPENING_POLL_MAX_S", "2.0")
    monkeypatch.setenv("MESH_OPENING_POLL_FACTOR", "2.0")

    backoff = fno.OpeningPollBackoff(seed_key="node-1")
    waits = [backoff.next_wait(remaining_s=60.0) for _ in range(10)]
    # Monotonically grows (modulo small deterministic jitter) up to cap <= 2.0
    assert waits[0] < 0.1
    assert waits[-1] >= 1.5
    assert all(w <= 2.0 for w in waits)

    # Respects remaining deadline
    assert backoff.next_wait(remaining_s=0.1) <= 0.1

    # Kill switch disables backoff
    monkeypatch.setenv("MESH_OPENING_POLL_BACKOFF", "0")
    legacy = fno.OpeningPollBackoff(legacy_s=0.02)
    assert all(legacy.next_wait(remaining_s=60.0) == pytest.approx(0.02) for _ in range(5))
