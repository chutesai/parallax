"""Failing-first test for Tier-2 learner_tier Register under Wave 9 open-admission check.

Wave 9 (admit2 M6) added ``BackboneServicer._verify_open_admission_register`` which
scanned only Tier-1 ``part/*`` rows. When ``learner_tier`` is sealed, Tier-2 learners
live in ``LearnerAuthVerifier`` / ``learner-session/*`` with
``composer_id = node_id_for_pubkey(node_pubkey)`` rather than ``part/*``.

This test verifies:
1. A live, admitted, non-revoked Tier-2 learner is accepted by ``Register``.
2. An unadmitted composer_id is refused (fail-closed).
3. A revoked Tier-2 learner is refused (fail-closed).
4. A fenced or departed Tier-2 learner is refused (fail-closed).
5. A Tier-2 learner claiming ``world_size > max_nodes`` is refused.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

from nacl.signing import SigningKey

from mesh.wire import ids
from mesh.control import open_admission as OA
from mesh.control import schema as S
from mesh.runtime.backbone import backbone_pb2 as pb
from mesh.runtime.backbone import server as bb_server
from mesh.runtime.backbone.trunk_auth import node_id_for_pubkey
from tests.runtime.test_open_admission_item3_hardening import _MemStore, _make_setup


def _make_mock_verifier(
    *,
    sessions: dict[str, dict],
    revoked: dict[str, int] | None = None,
    fenced: set[tuple[str, int]] | None = None,
    departed: dict[tuple[str, int], dict] | None = None,
):
    cache = SimpleNamespace(
        _sessions=dict(sessions),
        _revoked=dict(revoked or {}),
        _fenced=set(fenced or ()),
        _departed=dict(departed or {}),
        sync_delta=lambda: 0,
    )
    return SimpleNamespace(_cache_started=True, _cache=cache)


def test_tier2_learner_register_honors_live_session_and_fails_closed():
    ro, val_seeds = _make_setup(max_nodes=32)
    quorum = dict(list(val_seeds.items())[:2])
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    now_ms = int(time.time() * 1000)

    def _admit_key(seed_byte: int, *, revoke: bool = False) -> tuple[str, int]:
        sk = SigningKey(bytes([seed_byte]) * 32)
        pub = bytes(sk.verify_key)
        pid = ids.participant_id(pub)
        admit = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=pub,
            capacity_class="spark-gb10-128",
            incarnation_min=1,
            incarnation_max=10,
            admitted_at_ms=now_ms - 1000,
            expires_at_ms=now_ms + 3_600_000,
            validator_seeds=quorum,
        )
        reader.put_admission_record(admit, pid, now_ms=now_ms)
        if revoke:
            rev_raw = OA.build_revocation_record(
                run_object=ro,
                participant_id=pid,
                revoked_at_ms=now_ms,
                reason="tier2-revoked-test",
                validator_seeds=quorum,
            )
            reader.put_revocation_record(rev_raw, pid)
        return pid, node_id_for_pubkey(pub)

    live_pid, live_cid = _admit_key(0x51)
    rev_pid, rev_cid = _admit_key(0x52, revoke=True)
    fenced_pid, fenced_cid = _admit_key(0x53)
    dep_pid, dep_cid = _admit_key(0x54)
    unad_cid = node_id_for_pubkey(bytes(SigningKey(bytes([0x55]) * 32).verify_key))

    verifier = _make_mock_verifier(
        sessions={
            live_pid: {"participant_id": live_pid, "incarnation": 1},
            rev_pid: {"participant_id": rev_pid, "incarnation": 1},
            fenced_pid: {"participant_id": fenced_pid, "incarnation": 1},
            dep_pid: {"participant_id": dep_pid, "incarnation": 1},
        },
        revoked={rev_pid: 1},
        fenced={(fenced_pid, 1)},
        departed={(dep_pid, 1): {"v": 1}},
    )

    servicer = bb_server.BackboneServicer(bb_server.BackboneConfig())
    # These tests call Register in process with a stand-in session cache and no caller: they are
    # about which composer ids and world sizes the admitted set allows.  That the caller must prove
    # it owns the composer id is checked with a real relay, a real verifier and a separate client
    # in tests/runtime/test_h14_register_caller_proof.py; here that check is answered "yes".
    servicer._register_caller_refusal = lambda request, context: ""
    servicer.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(
            relay_runtime=SimpleNamespace(
                ro=ro,
                store=store,
                members_partition=part,
                learner_verifier=verifier,
            )
        )
    )

    # 1. Live, admitted, non-revoked Tier-2 learner -> MUST succeed!
    rep_live = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=live_cid, node_id=live_cid, world_size=1, weight=1.0),
        None,
    )
    assert rep_live.accepted is True, f"expected live Tier-2 learner accepted, got: {rep_live.error}"

    # 2. Unadmitted Tier-2 composer_id -> MUST be refused!
    rep_unad = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=unad_cid, node_id=unad_cid, world_size=1, weight=1.0),
        None,
    )
    assert rep_unad.accepted is False

    # 3. Revoked Tier-2 learner -> MUST be refused!
    rep_rev = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=rev_cid, node_id=rev_cid, world_size=1, weight=1.0),
        None,
    )
    assert rep_rev.accepted is False

    # 4. Fenced Tier-2 learner -> MUST be refused!
    rep_fenced = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=fenced_cid, node_id=fenced_cid, world_size=1, weight=1.0),
        None,
    )
    assert rep_fenced.accepted is False

    # 5. Departed Tier-2 learner -> MUST be refused!
    rep_dep = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=dep_cid, node_id=dep_cid, world_size=1, weight=1.0),
        None,
    )
    assert rep_dep.accepted is False

    # 6. Live Tier-2 learner claiming world_size > max_nodes -> MUST be refused!
    rep_huge = servicer.Register(
        pb.MembershipRequest(run_id=ro["run_id"], composer_id=live_cid, node_id=live_cid, world_size=999, weight=1.0),
        None,
    )
    assert rep_huge.accepted is False


def test_tier2_register_caches_part_prefix_and_uses_verified_log_state():
    """Registering 24 Tier-2 learners at the same log_seq must NOT re-scan part/ 24 times
    or perform per-learner etcd GETs when verify_log_integrity() already returned log_state."""
    ro, val_seeds = _make_setup(max_nodes=64)
    quorum = dict(list(val_seeds.items())[:2])
    store = _MemStore()
    part = S.Partition(ro["run_id"], "members")
    reader = OA.OpenAdmissionStoreReader(store, ro, partition=part)
    now_ms = int(time.time() * 1000)

    sessions = {}
    cids = []
    for i in range(24):
        sk = SigningKey(bytes([0x60 + i]) * 32)
        pub = bytes(sk.verify_key)
        pid = ids.participant_id(pub)
        admit = OA.build_admission_record(
            run_object=ro,
            participant_id=pid,
            node_pubkey=pub,
            capacity_class="spark-gb10-128",
            incarnation_min=1,
            incarnation_max=10,
            admitted_at_ms=now_ms - 1000,
            expires_at_ms=now_ms + 3_600_000,
            validator_seeds=quorum,
        )
        reader.put_admission_record(admit, pid, now_ms=now_ms)
        sessions[pid] = {"participant_id": pid, "incarnation": 1}
        cids.append(node_id_for_pubkey(pub))

    verifier = _make_mock_verifier(sessions=sessions)
    servicer = bb_server.BackboneServicer(bb_server.BackboneConfig())
    # These tests call Register in process with a stand-in session cache and no caller: they are
    # about which composer ids and world sizes the admitted set allows.  That the caller must prove
    # it owns the composer id is checked with a real relay, a real verifier and a separate client
    # in tests/runtime/test_h14_register_caller_proof.py; here that check is answered "yes".
    servicer._register_caller_refusal = lambda request, context: ""
    servicer.dyn_dispatcher = SimpleNamespace(
        context=SimpleNamespace(
            relay_runtime=SimpleNamespace(
                ro=ro,
                store=store,
                members_partition=part,
                learner_verifier=verifier,
            )
        )
    )

    part_prefix_calls = 0
    admit_get_calls = 0
    orig_store_prefix = OA.store_prefix
    orig_get = store.get

    def _counting_prefix(st, prefix_key, *a, **kw):
        nonlocal part_prefix_calls
        if str(prefix_key).endswith("part/"):
            part_prefix_calls += 1
        return orig_store_prefix(st, prefix_key, *a, **kw)

    def _counting_get(key, *a, **kw):
        nonlocal admit_get_calls
        if "/admit/" in str(key) or "/revoke/" in str(key):
            admit_get_calls += 1
        return orig_get(key, *a, **kw)

    OA.store_prefix = _counting_prefix  # type: ignore[assignment]
    store.get = _counting_get  # type: ignore[method-assign]
    try:
        for cid in cids:
            rep = servicer.Register(
                pb.MembershipRequest(run_id=ro["run_id"], composer_id=cid, node_id=cid, world_size=1, weight=1.0),
                None,
            )
            assert rep.accepted is True, f"expected Tier-2 register accepted, got: {rep.error}"
    finally:
        OA.store_prefix = orig_store_prefix  # type: ignore[assignment]
        store.get = orig_get  # type: ignore[method-assign]

    # Must scan part/ at most once (not 24 times!) and avoid per-learner admit/revoke GETs
    assert part_prefix_calls <= 1, f"expected <=1 part/ scans across 24 Tier-2 joins, got {part_prefix_calls}"
    assert admit_get_calls == 0, f"expected 0 per-learner admit/revoke GETs when log_state present, got {admit_get_calls}"
