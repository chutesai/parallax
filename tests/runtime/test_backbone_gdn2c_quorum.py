"""Deadline-quorum contract for gdn2c gather rounds (GDN2_SYNC_REDESIGN §3.1).

A gdn2c gather that expires below the MEMBERSHIP-RELATIVE node quorum must
TOMBSTONE (one durable "skipped" verdict, uniform for every consumer) instead
of committing a small-subset mean; at-or-above quorum it commits with the
present contributors. The quorum denominator is live nodes under the LAG
rule, so dead boxes age out instead of freezing the lane (the fixed-3-of-4
freeze bug the reviewer flagged).
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import torch

from mesh.runtime.backbone.client import BackboneRDACollective

from .test_backbone import Fleet

NAMESPACE = "-gdn2c-gtest-quorum"


def _payload(seed: int, n: int = 512) -> bytes:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=n, dtype=np.uint8).tobytes()


def _fleet_and_lanes(world: int, *, deadline_s: float):
    fleet = Fleet(["solo"], world_size=world, deadline_s=deadline_s)
    # The gdn2c lane is DUAL-DEADLINE with its own config fields, whose env
    # defaults bake at module import (480s/accept+45): set them directly on
    # the live config (the dual-deadline tests' own pattern) or the expiry
    # path never fires in-test.
    for servicer in fleet.servicers.values():
        servicer.config.gdn2c_deadline_s = deadline_s
        servicer.config.gdn2c_commit_deadline_s = deadline_s + 1.0
    conns = [
        fleet.connect(i, "solo", node_id=i, node_count=world)
        for i in range(world)
    ]
    lanes = [
        BackboneRDACollective(
            c, world_size=world, rank=i, deadline_s=20.0,
            round_namespace=NAMESPACE,
        )
        for i, c in enumerate(conns)
    ]
    return fleet, lanes


def _gather(lane, payload: bytes, *, world: int, tag: str, errors: list):
    tensor = torch.frombuffer(bytearray(payload), dtype=torch.uint8)
    outs = [
        torch.zeros(len(payload), dtype=torch.uint8) for _ in range(world)
    ]
    try:
        meta = lane.all_gather(
            outs, tensor, round_tag=tag, allow_partial=True,
            contribute_timeout_s=8.0,
        )
        return meta
    except Exception as exc:  # noqa: BLE001
        errors.append(exc)
        return None


def test_subquorum_gdn2c_round_tombstones_uniformly(monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_GDN2C_QUORUM_FRAC", "0.6")
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "0")
    world = 3
    fleet, lanes = _fleet_and_lanes(world, deadline_s=1.5)
    try:
        errors: list = []
        # ONE of three live nodes contributes: required = ceil(0.6*3) = 2.
        meta = _gather(
            lanes[0], _payload(1), world=world, tag="b100", errors=errors
        )
        assert meta is None, (
            "a sub-quorum gdn2c round must never commit a 1-node mean"
        )
        assert errors, "the contributor's fetch must fail, not hang"
        servicer = fleet.servicers["solo"]
        deadline = time.monotonic() + 10.0
        while (
            servicer._metrics.get("gdn2c_rounds_tombstoned_quorum", 0) < 1
            and time.monotonic() < deadline
        ):
            time.sleep(0.1)
        assert (
            servicer._metrics.get("gdn2c_rounds_tombstoned_quorum", 0) >= 1
        )
    finally:
        fleet.close()


def test_at_quorum_gdn2c_round_commits_with_present_contributors(
    monkeypatch,
):
    monkeypatch.setenv("MESH_BACKBONE_GDN2C_QUORUM_FRAC", "0.6")
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "0")
    world = 3
    fleet, lanes = _fleet_and_lanes(world, deadline_s=2.5)
    try:
        errors: list = []
        metas: dict = {}

        def go(i):
            metas[i] = _gather(
                lanes[i], _payload(10 + i), world=world, tag="b200",
                errors=errors,
            )

        threads = [
            threading.Thread(target=go, args=(i,)) for i in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert not errors, errors
        for i in range(2):
            assert metas[i] is not None
            contributors, _included = metas[i]
            assert contributors == 2, (
                "2-of-3 meets ceil(0.6*3)=2 and must commit"
            )
        servicer = fleet.servicers["solo"]
        assert (
            servicer._metrics.get("gdn2c_rounds_tombstoned_quorum", 0) == 0
        )
    finally:
        fleet.close()


def test_quorum_denominator_shrinks_with_membership(monkeypatch):
    """1 contributor of 1 live node commits: a lone remnant trains alone
    (one committer home + commit-once means there is nothing to fork
    from), instead of freezing on a dead fleet's denominator."""
    monkeypatch.setenv("MESH_BACKBONE_GDN2C_QUORUM_FRAC", "0.6")
    monkeypatch.setenv("MESH_BACKBONE_LIVE_COMMIT_GRACE_S", "0")
    fleet, lanes = _fleet_and_lanes(1, deadline_s=1.5)
    try:
        errors: list = []
        meta = _gather(
            lanes[0], _payload(3), world=1, tag="b300", errors=errors
        )
        assert not errors, errors
        assert meta is not None
        contributors, included = meta
        assert contributors == 1 and included
    finally:
        fleet.close()
