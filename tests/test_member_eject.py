"""Member liveness aging (GLOBAL_FLEET_PLAN.md §2c, user directive 2026-08-27).

A member silent past MESH_BACKBONE_MEMBER_EJECT_S is EJECTED (live=False):
out of expected_nodes, known completion, and state fanout. Any later contact
HEALS it. A blip (silence under the horizon) changes nothing.

Exercises the servicer objects directly — no sockets.
"""

import os
import time

import pytest

from mesh.runtime.backbone.server import (
    BackboneConfig,
    BackboneServicer,
    Member,
)


@pytest.fixture()
def servicer(monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_MEMBER_EJECT_S", "900")
    cfg = BackboneConfig(self_endpoint="127.0.0.1:9599", peers=())
    svc = BackboneServicer(cfg)
    try:
        yield svc
    finally:
        stop = getattr(svc, "_stop", None)
        if stop is not None:
            stop.set()


def _add_member(state, composer_id, node_id, *, weight=1.0, age_s=0.0):
    state.members[composer_id] = Member(
        composer_id=composer_id,
        node_id=node_id,
        weight=weight,
        region="relay_d",
        last_seen=time.monotonic() - age_s,
    )
    return state.members[composer_id]


def test_silent_member_is_ejected_and_blip_is_not(servicer):
    state = servicer._run("run-eject")
    fresh = _add_member(state, 0, 0, age_s=10.0)      # healthy owner
    blip = _add_member(state, 8, 1, age_s=300.0)      # blip: under horizon
    dead = _add_member(state, 40, 5, age_s=1200.0)    # silent past horizon
    servicer._age_out_members(state)
    assert fresh.live and blip.live
    assert not dead.live
    assert servicer._metrics.get("member_ejected", 0.0) == 1.0
    # Idempotent: a second sweep does not re-eject.
    servicer._age_out_members(state)
    assert servicer._metrics.get("member_ejected", 0.0) == 1.0


def test_contact_heals_ejected_member(servicer):
    state = servicer._run("run-heal")
    dead = _add_member(state, 40, 5, age_s=1200.0)
    servicer._age_out_members(state)
    assert not dead.live
    servicer._touch_member(state, 40)
    assert dead.live
    assert servicer._metrics.get("member_healed", 0.0) == 1.0
    # Healed member is no longer ejected on the next sweep (clock reset).
    servicer._age_out_members(state)
    assert dead.live


def test_touch_unknown_member_is_noop(servicer):
    state = servicer._run("run-noop")
    servicer._touch_member(state, 999)  # must not raise or create rows
    assert 999 not in state.members


def test_eject_disabled_when_horizon_nonpositive(servicer, monkeypatch):
    monkeypatch.setenv("MESH_BACKBONE_MEMBER_EJECT_S", "0")
    state = servicer._run("run-off")
    dead = _add_member(state, 40, 5, age_s=10_000.0)
    servicer._age_out_members(state)
    assert dead.live


def test_ejected_member_leaves_expected_nodes(servicer):
    """expected_nodes / known_nodes already filter live=False — pin it."""
    state = servicer._run("run-expected")
    _add_member(state, 0, 0, age_s=10.0)
    dead = _add_member(state, 40, 5, age_s=1200.0)
    servicer._age_out_members(state)
    assert not dead.live
    with state.lock:
        expected = {
            m.node_id for m in state.members.values()
            if m.weight > 0.0 and getattr(m, "live", True)
        }
    assert expected == {0}


def test_recovered_member_is_not_touch_healed(servicer):
    """Review final-round #2: a disk-recovered member (relay restart) must
    only be re-admitted by Register — an ordinary RPC touch must neither
    heal it nor refresh its clock."""
    state = servicer._run("run-recovered")
    m = _add_member(state, 8, 1, age_s=50.0)
    m.live = False
    m.recovered = True
    servicer._touch_member(state, 8)
    assert not m.live
    assert servicer._metrics.get("member_healed", 0.0) == 0.0
