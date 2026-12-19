"""A real learner of the learner tier can register its composer at a relay of this branch.

A real learner registers with the composer id its relay LEASED to its session (``composer_base``, 16,384 or
above) and names a world size of that id plus one (``mesh/runtime/fleet_native_spark.py``,
``fleet_native_export.py``: ``max(..., int(composer) + 1)``). Two lanes changed the relay's check for it:

- the real-hardware lane (``1e1fd61d1``) accepts a live session's leased composer and bounds the world size by
  the highest leased id (its test: ``tests/runtime/test_s92_register_tier2_learner_composer.py``), reading the
  sessions from the control store;
- the expert lane (``95b9a6b2d``, the one on this branch) reads the relay's own session cache and bounds the
  world size by ``max_nodes`` (its test: ``tests/runtime/test_open_admission_tier2_register.py``, where the
  learner registers under an id derived from its key and names a world size of 1).

On this branch as merged a learner with a leased id of 16,384 and ``max_nodes`` 32 was refused:
"world_size 16385 exceeds admitted bound". The check now keeps the expert lane's rule for an id derived from a
key and applies the hardware lane's bound when the id is one a live session was leased; a relay runtime
without a started session cache falls back to the hardware lane's read of the control store. Both lanes'
tests pass.
"""
from __future__ import annotations

import time
from types import SimpleNamespace

from nacl.signing import SigningKey

from mesh.control import learner_tier as LT
from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import server as bb_server
from mesh.wire import ids
from tests.runtime.test_open_admission_item3_hardening import _MemStore, _make_setup
from tests.runtime.test_open_admission_tier2_register import _make_mock_verifier

BASE = LT.TIER_COMPOSER_BASE_START


def _scene(*, max_nodes=32):
    ro, val_seeds = _make_setup(max_nodes=max_nodes)
    quorum = dict(list(val_seeds.items())[:2])
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    now_ms = int(time.time() * 1000)

    def admit(seed_byte, *, revoke=False):
        pub = bytes(SigningKey(bytes([seed_byte]) * 32).verify_key)
        pid = ids.participant_id(pub)
        reader.put_admission_record(OA.build_admission_record(
            run_object=ro, participant_id=pid, node_pubkey=pub, capacity_class="spark-gb10-128",
            incarnation_min=1, incarnation_max=10, admitted_at_ms=now_ms - 1000, expires_at_ms=now_ms + 3_600_000,
            validator_seeds=quorum), pid, now_ms=now_ms)
        if revoke:
            reader.put_revocation_record(OA.build_revocation_record(
                run_object=ro, participant_id=pid, revoked_at_ms=now_ms, reason="t", validator_seeds=quorum), pid)
        return pid

    a, b, gone, fenced, revoked = admit(0x61), admit(0x62), admit(0x63), admit(0x64), admit(0x65, revoke=True)
    verifier = _make_mock_verifier(
        sessions={
            a: {"participant_id": a, "incarnation": 1, "composer_base": BASE, "composer_count": 1},
            b: {"participant_id": b, "incarnation": 1, "composer_base": BASE + 7, "composer_count": 2},
            gone: {"participant_id": gone, "incarnation": 1, "composer_base": BASE + 20, "composer_count": 1},
            fenced: {"participant_id": fenced, "incarnation": 1, "composer_base": BASE + 30, "composer_count": 1},
            revoked: {"participant_id": revoked, "incarnation": 1, "composer_base": BASE + 40, "composer_count": 1},
        },
        revoked={revoked: 1}, fenced={(fenced, 1)}, departed={(gone, 1): {"v": 1}},
    )
    servicer = bb_server.BackboneServicer(bb_server.BackboneConfig())
    # These tests call Register in process with a stand-in session cache and no caller: they are
    # about which composer ids and world sizes the admitted set allows.  That the caller must prove
    # it owns the composer id is checked with a real relay, a real verifier and a separate client
    # in tests/runtime/test_h14_register_caller_proof.py; here that check is answered "yes".
    servicer._register_caller_refusal = lambda request, context: ""
    servicer.dyn_dispatcher = SimpleNamespace(context=SimpleNamespace(relay_runtime=SimpleNamespace(
        ro=ro, store=store, members_partition=part, learner_verifier=verifier)))
    return servicer, ro


def _register(servicer, ro, cid, world):
    return servicer.Register(pb.MembershipRequest(run_id=ro["run_id"], composer_id=cid, node_id=cid, world_size=world, weight=1.0), None)


def test_a_live_learner_registers_its_leased_composer_with_the_world_size_a_real_learner_names():
    servicer, ro = _scene(max_nodes=32)
    rep = _register(servicer, ro, BASE, BASE + 1)             # what fleet_native_spark.py sends
    assert rep.accepted, rep.error
    rep = _register(servicer, ro, BASE + 8, BASE + 9)         # the second id of a two-id lease
    assert rep.accepted, rep.error


def test_the_world_size_is_bounded_by_the_highest_leased_id_not_by_anything_the_caller_says():
    servicer, ro = _scene(max_nodes=32)
    highest = BASE + 8                                         # live leases: BASE, and BASE+7 .. BASE+8
    assert _register(servicer, ro, BASE, highest + 1).accepted
    rep = _register(servicer, ro, BASE, highest + 2)
    assert not rep.accepted and "exceeds admitted bound" in rep.error
    rep = _register(servicer, ro, BASE, LT.TIER_COMPOSER_BASE_MAX + 5)
    assert not rep.accepted and "exceeds admitted bound" in rep.error


def test_an_id_no_live_session_was_leased_is_refused():
    servicer, ro = _scene(max_nodes=32)
    for cid in (BASE + 1, BASE + 6, BASE + 9, BASE + 500):
        rep = _register(servicer, ro, cid, cid + 1)
        assert not rep.accepted and "not admitted" in rep.error, (cid, rep.error)


def test_the_lease_of_a_departed_fenced_or_revoked_learner_gives_nothing():
    servicer, ro = _scene(max_nodes=32)
    for cid in (BASE + 20, BASE + 30, BASE + 40):
        rep = _register(servicer, ro, cid, cid + 1)
        assert not rep.accepted and "not admitted" in rep.error, (cid, rep.error)
    # and their ids do not raise the bound for the others
    rep = _register(servicer, ro, BASE, BASE + 41)
    assert not rep.accepted and "exceeds admitted bound" in rep.error
