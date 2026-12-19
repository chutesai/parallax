"""B5 relay promotion surface (r2 fixes): durable heads, non-TTL escrow
GC-rooting, assignment mirroring, and the pending-window fence set."""
import json
import time

import pytest

from mesh.runtime.backbone.store import BackboneStore
from mesh.runtime.owner_assignment import (
    OwnerAssignment,
    assignment_digest,
    identity_assignment,
    promote_block,
)


@pytest.fixture()
def store(tmp_path):
    return BackboneStore(str(tmp_path / "state.db"))


def _head(term, base=7):
    return json.dumps(
        {
            "writer_term": term,
            "assignment_digest": "d" * 16,
            "base": base,
            "scale": 3,
            "checksum": "c" * 8,
            "cid": "b2:aa",
            "watermark": 11,
            "master_digest": "m" * 8,
        },
        sort_keys=True,
    )


def test_promotion_heads_term_monotonic(store):
    run = "p8b-t"
    out = store.put_promotion_heads(run, [("k1", _head(1))], time.time())
    assert out == [("k1", _head(1))]
    # Higher term replaces.
    out = store.put_promotion_heads(run, [("k1", _head(2))], time.time())
    assert out == [("k1", _head(2))]
    # Regression keeps + returns the standing head.
    out = store.put_promotion_heads(run, [("k1", _head(1))], time.time())
    assert out == [("k1", _head(2))]
    assert store.load_promotion_heads(run) == [("k1", _head(2))]
    assert store.load_promotion_heads(run, ["k1"]) == [("k1", _head(2))]
    assert store.load_promotion_heads(run, ["nope"]) == []


def test_escrow_pins_blob_outside_every_ttl(store):
    run, key = "p8b-t", "expert.42.w1"
    payload = b"promotion-keyframe" * 64
    cid = store.escrow_keyframe(run, key, payload, "{}", time.time())
    # Byte-identical re-escrow is idempotent; different bytes refused.
    assert store.escrow_keyframe(run, key, payload, "{}", time.time()) == cid
    with pytest.raises(ValueError, match="escrow_conflict"):
        store.escrow_keyframe(run, key, b"other-bytes", "{}", time.time())
    # The GC must treat the escrow row as a root.
    with store._lock:
        store._collect_blobs({cid})
    assert store.blobs.get(cid) == payload
    store.round_ttl_s = 0.001
    store.cleanup()
    assert store.blobs.get(cid) == payload
    # Release drops the pin and the blob.
    assert store.release_escrow(run, key) == 1
    store.drain_blob_collection()
    with pytest.raises(FileNotFoundError):
        store.blobs.get(cid)
    assert store.release_escrow(run) == 0


def test_mirror_assignments_serves_fence_state(store):
    run = "p8b-t"
    ident = identity_assignment(
        run_id=run, generation="g", owner_modulus=80, node_span=8
    )
    cand = promote_block(
        ident, checkpoint_slot=9, new_physical_node=11, activation_step=100
    )
    active_json = json.dumps(cand.to_json_dict())
    # A non-authority relay mirrors what the authority served.
    store.mirror_assignments(run, active_json, "", time.time())
    act, pen = store.load_assignments(run)
    assert act == active_json and pen == ""
    assert store.load_assignment_json_by_digest(
        run, assignment_digest(cand)
    ) == active_json
    # Re-mirror with a pending too; then supersede active by a new digest.
    cand2 = promote_block(
        cand, checkpoint_slot=8, new_physical_node=12, activation_step=200
    )
    pending_json = json.dumps(cand2.to_json_dict())
    store.mirror_assignments(run, active_json, pending_json, time.time())
    act, pen = store.load_assignments(run)
    assert act == active_json and pen == pending_json
    store.mirror_assignments(run, pending_json, "", time.time())
    act, pen = store.load_assignments(run)
    assert act == pending_json and pen == ""


def test_pending_fence_composers_from_probe_servicer(store):
    """server._pending_fenced_composers: identity-parent pending fences
    exactly the outgoing holder's composers of the remapped block."""
    from mesh.runtime.backbone.server import BackboneServicer

    run = "p8b-t"
    ident = identity_assignment(
        run_id=run, generation="g", owner_modulus=80, node_span=8
    )
    pen = promote_block(
        ident, checkpoint_slot=9, new_physical_node=11, activation_step=100
    )
    store.mirror_assignments(
        run, "", json.dumps(pen.to_json_dict()), time.time()
    )
    probe = object.__new__(BackboneServicer)
    probe.store = store
    fenced = probe._pending_fenced_composers(run)
    # Identity holders of slots 72..79 are composers 72..79.
    assert fenced == frozenset(range(72, 80))
    # No pending -> None; cache invalidation drops the stale verdict.
    store.mirror_assignments(
        run, json.dumps(pen.to_json_dict()), "", time.time()
    )
    # (mirror of active with empty pending does not delete the pending
    # row by itself; simulate resolution via activate-style supersede)
    with store._lock:
        store._db.execute(
            "UPDATE owner_assignments SET status='active' "
            "WHERE run_id=? AND status='pending'", (run,),
        )
        store._db.commit()
    probe._holder_cache_invalidate(run)
    assert probe._pending_fenced_composers(run) is None


def test_burned_attempt_heads_are_purged_and_never_consulted(store):
    """Higher-term retry after a post-commit failure: the failed PENDING's
    per-key heads (base+1 under the burned term) and escrow rows are
    purged when the retry's proposal supersedes it, the digest is
    remembered as burned, and the servicer's evidence view never consults
    a head persisted under it again (so the retry's candidate — still at
    the old base — is not flagged stale)."""
    from mesh.runtime.backbone.server import BackboneServicer

    run = "p8b-t"
    ident = identity_assignment(
        run_id=run, generation="g", owner_modulus=80, node_span=8
    )
    failed = promote_block(
        ident, checkpoint_slot=9, new_physical_node=11, activation_step=100
    )
    failed_digest = assignment_digest(failed)
    won, _ = store.propose_assignment(
        run, failed_digest, failed.prev_digest, failed.revision,
        json.dumps(failed.to_json_dict()), time.time(),
    )
    assert won
    # The failed attempt persisted its durable heads + escrow, then died.
    burned_head = json.dumps(
        {"assignment_digest": failed_digest, "key": "moe0.expert72",
         "logical_slot": 72, "term": 1, "writer_term": 1, "base_version": 8,
         "scale_version": 3, "checksum": "c8", "cid": "b2:aa"},
        sort_keys=True,
    )
    other_head = json.dumps(
        {"assignment_digest": "someone-else", "key": "moe0.expert5",
         "logical_slot": 5, "term": 1, "writer_term": 1, "base_version": 4,
         "scale_version": 1, "checksum": "c4", "cid": "b2:bb"},
        sort_keys=True,
    )
    store.put_promotion_heads(
        run, [("moe0.expert72", burned_head), ("moe0.expert5", other_head)],
        time.time(),
    )
    store.escrow_keyframe(
        run, "moe0.expert72:t1", b"kf" * 32,
        json.dumps({"assignment_digest": failed_digest, "writer_term": 1}),
        time.time(),
    )
    store.escrow_keyframe(
        run, "warm_owner_state:moe0.expert5", b"warm" * 8,
        json.dumps({"assignment_digest": "someone-else", "writer_term": 1}),
        time.time(),
    )
    # The retry (another adopter, term_floor above the burned term) chains
    # onto the standing PENDING and wins: the parent is superseded + burned.
    retry = promote_block(
        failed, checkpoint_slot=9, new_physical_node=12, activation_step=200,
        term_floor=2,
    )
    won, standing = store.propose_assignment(
        run, assignment_digest(retry), retry.prev_digest, retry.revision,
        json.dumps(retry.to_json_dict()), time.time(),
    )
    assert won and json.loads(standing)["revision"] == retry.revision
    _act, pen = store.load_assignments(run)
    assert json.loads(pen)["revision"] == retry.revision
    assert store.load_burned_assignments(run) == {failed_digest}
    assert dict(store.load_promotion_heads(run)) == {"moe0.expert5": other_head}
    assert store.release_escrow(run, "moe0.expert72:t1") == 0  # already gone
    assert store.release_escrow(run, "warm_owner_state:moe0.expert5") == 1  # untouched sibling
    # A head replayed later under the burned digest is ignored by the
    # servicer's evidence view (and control heads never enter it).
    store.put_promotion_heads(run, [("moe0.expert72", burned_head)], time.time())
    store.put_promotion_heads(
        run, [("adoption_evidence:slot=9", json.dumps({"writer_term": 2, "schema": "x"}))],
        time.time(),
    )
    probe = object.__new__(BackboneServicer)
    probe.store = store
    probe._record = lambda *a, **k: None
    durable = probe._durable_promotion_heads(run)
    assert set(durable) == {"moe0.expert5"}
    # Explicit GC is idempotent.
    assert store.purge_burned_promotion_state(run, failed_digest)["heads"] == 1
    assert store.purge_burned_promotion_state(run, failed_digest)["heads"] == 0
    assert dict(store.load_promotion_heads(run, ["moe0.expert72"])) == {}


def test_retirement_blocks_zombie_heal_and_register(store):
    """B5 activation retirement: outgoing holders leave expected sets,
    cannot touch-heal, and cannot re-register."""
    from mesh.runtime.backbone.server import BackboneServicer, Member, RunState

    run = "p8b-t"
    ident = identity_assignment(
        run_id=run, generation="g", owner_modulus=80, node_span=8
    )
    act = promote_block(
        ident, checkpoint_slot=9, new_physical_node=11, activation_step=100
    )
    # Simulate the authority activating: active row present.
    store.mirror_assignments(
        run, json.dumps(act.to_json_dict()), "", time.time()
    )
    probe = object.__new__(BackboneServicer)
    probe.store = store
    probe._records = {}
    probe._record = lambda *a, **k: None
    state = RunState(run)
    for cid in (72, 73, 5):
        state.members[cid] = Member(
            composer_id=cid, node_id=cid // 8, weight=1.0,
            region="r", last_seen=time.monotonic(),
        )
    probe._runs = {run: state}
    probe._retire_outgoing_holders(run)
    assert store.load_retired_members(run) == set(range(72, 80))
    assert state.members[72].retired and not state.members[72].live
    assert not state.members[5].retired
    # Touch never heals a retired member.
    probe._touch_member(state, 72)
    assert not state.members[72].live
    # Expected boxes exclude the retired node.
    assert probe._csrda_expected_boxes(state) == {0}
    # A fresh state (relay restart) reloads retirement lazily.
    state2 = RunState(run)
    assert 72 in probe._retired_composers(state2)


# ---- 2026-09-23 slot-13 incident: a retry chained onto a failed PENDING ------
# Real servicer + store, production evidence gate ON (MESH_ASSIGNMENT_ADOPTION_EVIDENCE=1).

_R = "p8b-slot13"
_SLOT13 = 4                     # modulus 80 / span 8: block 4 = slots 32..39
_R_KEYS = tuple(f"moe0.expert{e}" for e in range(32, 40))
_ATTESTORS = (0, 8)             # composers of live prior holders (nodes 0 and 1)


class _Abort(Exception):
    def __init__(self, code, details):
        super().__init__(f"{code}:{details}")
        self.code = code
        self.details = details


class _Ctx:
    def abort(self, code, details):
        raise _Abort(code, details)

    def peer(self):
        return "ipv4:10.0.0.1:1"


def _probe_servicer(path):
    import threading

    from mesh.runtime.backbone.server import BackboneServicer

    probe = object.__new__(BackboneServicer)
    probe.store = BackboneStore(str(path))
    probe._runs = {}
    probe._runs_lock = threading.Lock()
    probe._records = {}

    def record(name, value=1.0):
        probe._records[name] = probe._records.get(name, 0.0) + float(value)
    probe._record = record
    probe.self_endpoint = "auth:1"
    probe.backbone_self = "auth:1"
    probe.backbones = ["auth:1"]
    return probe


@pytest.fixture()
def evidence_env(monkeypatch):
    monkeypatch.setenv("MESH_ASSIGNMENT_ADOPTION_EVIDENCE", "1")
    monkeypatch.setenv("MESH_ASSIGNMENT_ACTIVATE_STEP_FENCE", "0")
    monkeypatch.delenv("MESH_OWNER_NODE_COMPOSER_MAP", raising=False)


def _propose_rec(probe, cand):
    from mesh.runtime.backbone import backbone_pb2 as pb

    return probe.ProposeAssignment(
        pb.AssignmentPropose(run_id=_R, candidate_json=json.dumps(cand.to_json_dict()), prev_digest=cand.prev_digest),
        _Ctx(),
    )


def _activate_rec(probe, digest, step):
    from mesh.runtime.backbone import backbone_pb2 as pb

    return probe.ActivateAssignment(pb.AssignmentActivate(run_id=_R, digest=digest, at_step=step), _Ctx())


def _put_evidence(probe, prior, cand, tuples, *, catalog=None, attest=None):
    """The adopter's B12 evidence head (built + self-verified by the shared algebra)."""
    from mesh.runtime.promotion import adoption_evidence_key, build_adoption_evidence

    catalog = dict(catalog or tuples)
    attest = dict(attest or tuples)
    evidence = build_adoption_evidence(
        prior=prior, candidate=cand, checkpoint_slot=_SLOT13,
        version_floor=max(t[0] for t in tuples.values()) + 1, scale_floor=max(t[1] for t in tuples.values()),
        bank=dict(tuples), catalog=catalog, attestations={c: dict(attest) for c in _ATTESTORS},
        moe_layers=1, n_experts=80,
    )
    evidence["writer_term"] = max(int(cand.term_of(s)) for s in cand.block_slots(_SLOT13))
    probe.store.put_promotion_heads(_R, [(adoption_evidence_key(_SLOT13), json.dumps(evidence, sort_keys=True))], time.time())
    return evidence


def _provisional_heads(probe, cand, *, base, scale=1, checksum="c2"):
    """What the adopter's machine persists at COMMITTED: per key the promotion
    TARGET (source base + 1) under the candidate's term (source fields included)."""
    from mesh.runtime.promotion import PromotionHeadRecord
    from dataclasses import asdict

    term = max(int(cand.term_of(s)) for s in cand.block_slots(_SLOT13))
    items = []
    for key in _R_KEYS:
        rec = asdict(PromotionHeadRecord(
            assignment_digest=assignment_digest(cand), key=key, logical_slot=_SLOT13 * 8, term=term,
            base_version=base + 1, scale_version=scale, checksum=checksum, cid="b2:" + "0" * 30,
            source_base=base, source_scale=scale,
        ))
        rec["writer_term"] = term
        items.append((key, json.dumps(rec, sort_keys=True)))
    probe.store.put_promotion_heads(_R, items, time.time())


def _slot13_world(probe):
    """identity -> RETIRE block 4 (ACTIVE) -> adoption by node 12 (PENDING) whose
    heads relabel the base-2 content as base 3 -- the incident's standing state."""
    from mesh.runtime.owner_assignment import retire_block

    ident = identity_assignment(run_id=_R, generation="g", owner_modulus=80, node_span=8)
    retired = retire_block(ident, checkpoint_slot=_SLOT13, activation_step=100)
    assert _propose_rec(probe, retired).won
    _activate_rec(probe, assignment_digest(retired), 100)
    first = promote_block(retired, checkpoint_slot=_SLOT13, new_physical_node=12, activation_step=100)
    tuples = {k: (2, 1, "c2") for k in _R_KEYS}
    _put_evidence(probe, retired, first, tuples)
    assert _propose_rec(probe, first).won
    _provisional_heads(probe, first, base=2)
    return retired, first, tuples


def test_pending_retry_excludes_only_provisional_bump(tmp_path, evidence_env):
    """The coordinator's higher-term retry chained onto the failed PENDING, with
    evidence at the REAL high-water (2,1): accepted -- the failed attempt's
    provisional (3,1) heads are excluded (the incident: every retry refused
    ``stale_candidate_bank`` forever). Unrelated heads stay authoritative, and
    the burned attempt's late heads never become evidence."""
    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    retry = promote_block(first, checkpoint_slot=_SLOT13, new_physical_node=13, activation_step=100, term_floor=3)
    _put_evidence(probe, first, retry, tuples)
    decision = _propose_rec(probe, retry)
    assert decision.won, decision
    assert assignment_digest(first) in probe.store.load_burned_assignments(_R)
    assert probe._records.get("promotion_head_provisional_skipped", 0) == len(_R_KEYS)
    # the burn purged the provisional relabels; their SOURCE content is the floor
    assert probe.store.load_content_floor(_R) == {k: (2, 1, "c2") for k in _R_KEYS}
    # the evidence is bound to the retry's digest (activation reads THAT copy)
    bound = probe.store.load_promotion_heads(_R, [f"adoption_evidence:slot={_SLOT13}:digest={assignment_digest(retry)}"])
    assert bound and json.loads(bound[0][1])["assignment_digest"] == assignment_digest(retry)
    # a LATE head replayed under the burned digest is never evidence
    _provisional_heads(probe, first, base=6)
    retry2 = promote_block(retry, checkpoint_slot=_SLOT13, new_physical_node=14, activation_step=100, term_floor=4)
    _put_evidence(probe, retry, retry2, tuples)
    assert _propose_rec(probe, retry2).won
    # an UNRELATED (non-provisional) durable head above the evidence stays authoritative:
    # the next retry's (2,1) evidence is refused against it
    probe.store.put_promotion_heads(_R, [(_R_KEYS[0], json.dumps({
        "assignment_digest": "someone-activated", "writer_term": 9, "base_version": 5, "scale_version": 1,
        "checksum": "c5", "key": _R_KEYS[0]}, sort_keys=True))], time.time())
    retry3 = promote_block(retry2, checkpoint_slot=_SLOT13, new_physical_node=15, activation_step=100, term_floor=5)
    _put_evidence(probe, retry2, retry3, tuples)
    with pytest.raises(_Abort, match="stale_candidate_bank"):
        _propose_rec(probe, retry3)


def test_retry_preserves_source_frontier(tmp_path, evidence_env):
    """Excluding the failed PENDING's provisional (3,1) heads must never lower the
    committed floor: they relabel base-2 content, so a retry whose candidate,
    catalog and both attestors all claim base 1 is STALE, a base-2 claim with
    another checksum is a FORK -- also after an authority restart, and also when
    the provisional heads were purged by an earlier supersede."""
    path = tmp_path / "relay.db"
    probe = _probe_servicer(path)
    retired, first, tuples = _slot13_world(probe)
    stale = {k: (1, 1, "c1") for k in _R_KEYS}
    retry = promote_block(first, checkpoint_slot=_SLOT13, new_physical_node=13, activation_step=100, term_floor=3)
    _put_evidence(probe, first, retry, stale)
    with pytest.raises(_Abort, match="stale_candidate_bank"):
        _propose_rec(probe, retry)
    forked = {k: (2, 1, "forked") for k in _R_KEYS}
    _put_evidence(probe, first, retry, forked)
    with pytest.raises(_Abort, match="distinct checksums"):
        _propose_rec(probe, retry)
    # the genuine retry wins and burns the first attempt (its heads purged) ...
    _put_evidence(probe, first, retry, tuples)
    assert _propose_rec(probe, retry).won
    # ... a restarted authority still refuses base-1 evidence for the NEXT retry
    # (the retry itself persisted no heads: the floor alone carries the source content)
    probe = _probe_servicer(path)
    retry2 = promote_block(retry, checkpoint_slot=_SLOT13, new_physical_node=14, activation_step=100, term_floor=4)
    _put_evidence(probe, retry, retry2, stale)
    with pytest.raises(_Abort, match="stale_candidate_bank"):
        _propose_rec(probe, retry2)
    _put_evidence(probe, retry, retry2, tuples)
    assert _propose_rec(probe, retry2).won


def test_retry_activation_race_loses_the_cas(tmp_path, evidence_env):
    """The evidence check excluded the PENDING's heads; if that PENDING ACTIVATES
    (or is withdrawn) before the retry's CAS, the retry loses (require_pending_parent)
    -- an activated attempt's heads are never bypassed."""
    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    retry = promote_block(first, checkpoint_slot=_SLOT13, new_physical_node=13, activation_step=100, term_floor=3)
    _put_evidence(probe, first, retry, tuples)
    real = probe.store.propose_assignment

    def racing(*args, **kwargs):
        # between the server's evidence verification and the store CAS
        assert probe.store.activate_assignment(_R, assignment_digest(first))
        return real(*args, **kwargs)
    probe.store.propose_assignment = racing
    decision = _propose_rec(probe, retry)
    assert not decision.won
    active_json, pending_json = probe.store.load_assignments(_R)
    assert pending_json == "" and assignment_digest(OwnerAssignment.from_json_dict(json.loads(active_json))) == assignment_digest(first)
    assert assignment_digest(first) not in probe.store.load_burned_assignments(_R)


def test_equal_bytes_escrow_is_never_a_receipt_for_another_digest(store):
    """Round 2 P0: the loser escrows FIRST, the winner offers byte-identical content
    under the same (run, key): refused (never a receipt for a pin bound to another
    digest); the loser's bound release keeps nothing of the winner's."""
    run, key = "p8b-t", "moe0.expert8:t3"
    payload = b"identical-keyframe" * 32
    loser = store.escrow_keyframe(run, key, payload, json.dumps({"assignment_digest": "loser"}), time.time())
    assert store.escrow_keyframe(run, key, payload, json.dumps({"assignment_digest": "loser"}), time.time()) == loser
    with pytest.raises(ValueError, match="another assignment digest"):
        store.escrow_keyframe(run, key, payload, json.dumps({"assignment_digest": "winner"}), time.time())
    assert store.release_escrow(run, key, digest="winner") == 0
    assert store.release_escrow(run, key, digest="loser") == 1


def test_pre_upgrade_pending_without_floor_rows_keeps_its_source_floor(tmp_path, evidence_env):
    """Rollout: a PENDING accepted by an OLD authority (no content-floor rows, heads
    without source fields, no digest-bound evidence). A retry excluding its heads
    still refuses base-1 evidence (the heads' source is derived: target = base + 1)."""
    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    with probe.store._lock:
        probe.store._db.execute("DELETE FROM promotion_content_floor")
        probe.store._db.execute("DELETE FROM promotion_heads WHERE key LIKE 'adoption_evidence:%:digest=%'")
        for key, record_json in probe.store._db.execute("SELECT key, record_json FROM promotion_heads").fetchall():
            rec = json.loads(record_json)
            if rec.get("assignment_digest") == assignment_digest(first):
                rec.pop("source_base", None)
                rec.pop("source_scale", None)
                probe.store._db.execute("UPDATE promotion_heads SET record_json=? WHERE key=?", (json.dumps(rec, sort_keys=True), key))
        probe.store._db.commit()
    retry = promote_block(first, checkpoint_slot=_SLOT13, new_physical_node=13, activation_step=100, term_floor=3)
    _put_evidence(probe, first, retry, {k: (1, 1, "c1") for k in _R_KEYS})
    with pytest.raises(_Abort, match="stale_candidate_bank"):
        _propose_rec(probe, retry)
    _put_evidence(probe, first, retry, tuples)
    assert _propose_rec(probe, retry).won


def test_abandonment_head_commits_with_the_withdrawal_and_replay_repairs_it(tmp_path, evidence_env):
    """Round 2 P1: the adopter's self-abandonment writes its retry head IN the
    withdrawal transaction (a failing head write rolls the withdrawal back), and a
    replay of the abandonment repairs a missing head."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    digest = assignment_digest(first)
    directive = {"schema": "promotion_retry:1", "against_digest": digest, "checkpoint_slot": _SLOT13,
                 "term_floor": 3, "node": 12, "step": 100}
    doc = {"schema": "assignment_resolve:1", "digest": digest, "abandon": directive, "requested_by": "node12"}

    def call():
        return json.loads(probe.ProposeAssignment(pb.AssignmentPropose(
            run_id=_R, candidate_json=json.dumps(doc), prev_digest=digest), _Ctx()).standing_json)
    real = probe.store._upsert_head_sql
    probe.store._upsert_head_sql = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk"))
    with pytest.raises(RuntimeError, match="disk"):
        call()
    probe.store._upsert_head_sql = real
    assert probe.store.resolve_assignment(_R, digest)["status"] == "pending"      # rolled back
    out = call()
    assert out["status"] == "burned" and out["abandoned"]
    key = f"promotion_retry:slot={_SLOT13}"
    assert json.loads(probe.store.load_promotion_heads(_R, [key])[0][1])["against_digest"] == digest
    with probe.store._lock:
        probe.store._db.execute("DELETE FROM promotion_heads WHERE key=?", (key,))
        probe.store._db.commit()
    out = call()
    assert out["status"] == "burned" and not out["abandoned"]
    assert json.loads(probe.store.load_promotion_heads(_R, [key])[0][1])["term_floor"] == 3


def test_same_digest_reproposal_never_rebinds_its_evidence(tmp_path, evidence_env):
    """Round 3 P0-3: the evidence bound to a digest at its CAS is immutable: an
    idempotent re-proposal of the same digest with other candidate tuples is refused
    (a different bank is a new attempt); identical tuples stay idempotent."""
    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    _put_evidence(probe, retired, first, {k: (3, 1, "c3") for k in _R_KEYS})
    with pytest.raises(_Abort, match="adoption_evidence_rebind_refused"):
        _propose_rec(probe, first)
    bound = probe.store.load_promotion_heads(_R, [f"adoption_evidence:slot={_SLOT13}:digest={assignment_digest(first)}"])
    assert probe.store.evidence_candidate_tuples(bound[0][1]) == {k: [2, 1, "c2"] for k in _R_KEYS}
    # the store-level guard holds under a race past the server check too
    with probe.store._lock:
        assert not probe.store._bind_evidence_sql(_R, (bound[0][0], json.dumps(
            {"writer_term": 9, "keys": {k: {"candidate": [3, 1, "c3"]} for k in _R_KEYS}})), time.time())


def test_pre_upgrade_pending_evidence_is_bound_before_a_new_slot_write(tmp_path, evidence_env):
    """Round 3 P0-4: a PENDING accepted by a pre-upgrade authority that never wrote
    its heads (CAS-before-head crash window) and has no floor/bound rows: the next
    slot-evidence write binds its evidence + floor FIRST, so a stale retry is still
    refused; if its evidence was lost before the upgrade, the retry fails CLOSED."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    def strip(probe, digest):
        with probe.store._lock:
            probe.store._db.execute("DELETE FROM promotion_content_floor")
            probe.store._db.execute("DELETE FROM promotion_heads WHERE key LIKE 'adoption_evidence:%:digest=%'")
            probe.store._db.execute("DELETE FROM promotion_heads WHERE record_json LIKE ?", (f'%"assignment_digest": "{digest}"%',))
            probe.store._db.commit()

    probe = _probe_servicer(tmp_path / "a.db")
    retired, first, tuples = _slot13_world(probe)
    strip(probe, assignment_digest(first))
    retry = promote_block(first, checkpoint_slot=_SLOT13, new_physical_node=13, activation_step=100, term_floor=3)
    from mesh.runtime.promotion import adoption_evidence_key, build_adoption_evidence
    stale = build_adoption_evidence(prior=first, candidate=retry, checkpoint_slot=_SLOT13, version_floor=2, scale_floor=1,
                                    bank={k: (1, 1, "c1") for k in _R_KEYS}, catalog={k: (1, 1, "c1") for k in _R_KEYS},
                                    attestations={c: {k: (1, 1, "c1") for k in _R_KEYS} for c in _ATTESTORS},
                                    moe_layers=1, n_experts=80)
    stale["writer_term"] = 3
    probe.PutPromotionHeads(pb.PromotionHeadPut(run_id=_R, items=[pb.PromotionHeadItem(
        key=adoption_evidence_key(_SLOT13), record_json=json.dumps(stale, sort_keys=True))]), _Ctx())
    assert probe.store.load_content_floor(_R) == {k: (2, 1, "c2") for k in _R_KEYS}      # migrated first
    with pytest.raises(_Abort, match="stale_candidate_bank"):
        _propose_rec(probe, retry)
    # evidence already lost before the upgrade: nothing on record -> fail closed
    probe2 = _probe_servicer(tmp_path / "b.db")
    retired, first, tuples = _slot13_world(probe2)
    strip(probe2, assignment_digest(first))
    _put_evidence(probe2, first, retry, tuples)           # written straight to the store (old authority)
    with pytest.raises(_Abort, match="retry_source_floor_unknown"):
        _propose_rec(probe2, retry)


def test_same_digest_race_past_the_server_check_is_refused_atomically(tmp_path, evidence_env):
    """Round 4 P0: a second proposal of the SAME digest with other candidate tuples
    that raced past the server pre-check is refused INSIDE the CAS transaction --
    no win, the original binding and content floor unchanged."""
    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    floor_before = probe.store.load_content_floor(_R)
    _put_evidence(probe, retired, first, {k: (3, 1, "c3") for k in _R_KEYS})
    real_lookup = probe.store.load_assignment_json_by_digest
    # the racing request's pre-check ran before the first proposal committed
    probe.store.load_assignment_json_by_digest = lambda run, digest: "" if digest == assignment_digest(first) else real_lookup(run, digest)
    real_verify = __import__("mesh.runtime.promotion", fromlist=["verify_adoption_evidence"]).verify_adoption_evidence
    import mesh.runtime.promotion as promotion_mod
    promotion_mod.verify_adoption_evidence = lambda *a, **k: None     # (its own heads would refuse it earlier)
    try:
        with pytest.raises(_Abort, match="adoption_evidence_rebind_refused"):
            _propose_rec(probe, first)
    finally:
        promotion_mod.verify_adoption_evidence = real_verify
    assert probe.store.load_content_floor(_R) == floor_before
    bound = probe.store.load_promotion_heads(_R, [f"adoption_evidence:slot={_SLOT13}:digest={assignment_digest(first)}"])
    assert probe.store.evidence_candidate_tuples(bound[0][1]) == {k: [2, 1, "c2"] for k in _R_KEYS}


def test_delayed_cas_is_rechecked_against_a_newer_floor(tmp_path, evidence_env):
    """Round 5 P0: B verifies an older bank, pauses before its CAS; A commits a
    PENDING with FRESHER source content (raising the floor) and is withdrawn; B's
    CAS then re-checks the floor inside the transaction and is refused."""
    from mesh.runtime.owner_assignment import retire_block

    probe = _probe_servicer(tmp_path / "relay.db")
    ident = identity_assignment(run_id=_R, generation="g", owner_modulus=80, node_span=8)
    retired = retire_block(ident, checkpoint_slot=_SLOT13, activation_step=100)
    assert _propose_rec(probe, retired).won
    _activate_rec(probe, assignment_digest(retired), 100)
    b = promote_block(retired, checkpoint_slot=_SLOT13, new_physical_node=13, activation_step=100, term_floor=4)
    a = promote_block(retired, checkpoint_slot=_SLOT13, new_physical_node=12, activation_step=100, term_floor=5)
    old = {k: (2, 1, "c2") for k in _R_KEYS}
    fresh = {k: (3, 1, "c3") for k in _R_KEYS}
    real = probe.store.propose_assignment
    state = {"raced": False}

    def racing(run_id, digest, *args, **kwargs):
        if digest == assignment_digest(b) and not state["raced"]:
            state["raced"] = True
            probe.store.propose_assignment = real
            _put_evidence(probe, retired, a, fresh)
            assert _propose_rec(probe, a).won
            assert probe.store.withdraw_pending_assignment(_R, assignment_digest(a), json.dumps(
                {"checkpoint_slot": _SLOT13, "node": 12, "term_floor": 2}))["withdrawn"]
        return real(run_id, digest, *args, **kwargs)
    _put_evidence(probe, retired, b, old)
    probe.store.propose_assignment = racing
    with pytest.raises(_Abort, match="stale_candidate_bank"):
        _propose_rec(probe, b)
    assert state["raced"] and probe.store.load_assignments(_R)[1] == ""


def test_activation_requires_the_digest_bound_evidence(tmp_path, evidence_env):
    """Round 5 P0: under the production evidence gate every adoption activation needs
    the evidence bound to its digest -- a matching mutable slot head is not enough."""
    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    key = f"adoption_evidence:slot={_SLOT13}:digest={assignment_digest(first)}"
    with probe.store._lock:
        probe.store._db.execute("DELETE FROM promotion_heads WHERE key=?", (key,))
        probe.store._db.commit()
    _put_evidence(probe, retired, first, tuples)         # the slot head names this candidate
    with pytest.raises(_Abort, match="adopter_evidence_unbound"):
        _activate_rec(probe, assignment_digest(first), 100)


def test_cas_recheck_and_floor_use_the_partial_order(store):
    """Round 6 P0: base AND scale must both dominate; a crossed (4,5) vs floor (3,6)
    is stale inside the CAS, and a crossed tuple never replaces the floor."""
    from mesh.runtime.backbone.store import EvidenceStale

    run = "p8b-t"
    with store._lock:
        store._merge_content_floor_sql(run, {"k": (3, 6, "c36")}, "test", time.time())
        store._db.commit()
        with pytest.raises(EvidenceStale, match="does not dominate"):
            store._evidence_current_sql(run, {"k": (4, 5, "c45")})
        store._evidence_current_sql(run, {"k": (4, 6, "c46")})
        store._merge_content_floor_sql(run, {"k": (4, 5, "c45")}, "test", time.time())
        store._db.commit()
    assert store.load_content_floor(run) == {"k": (3, 6, "c36")}


def test_digest_bound_evidence_is_reserved_for_the_cas(tmp_path, evidence_env):
    """Round 6 P0: the public head RPC can never replace a digest-bound evidence key,
    and activation validates the bound record's identity."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    key = f"adoption_evidence:slot={_SLOT13}:digest={assignment_digest(first)}"
    before = probe.store.load_promotion_heads(_R, [key])
    forged = dict(json.loads(before[0][1]), writer_term=99,
                  keys={k: {"candidate": [9, 9, "forged"]} for k in _R_KEYS})
    state = probe.PutPromotionHeads(pb.PromotionHeadPut(run_id=_R, items=[pb.PromotionHeadItem(
        key=key, record_json=json.dumps(forged, sort_keys=True))]), _Ctx())
    assert {it.key: it.record_json for it in state.items}[key] == before[0][1]
    assert probe.store.load_promotion_heads(_R, [key]) == before
    # a bound record naming another digest is refused at activation
    with probe.store._lock:
        probe.store._db.execute("UPDATE promotion_heads SET record_json=? WHERE key=?",
                                (json.dumps(dict(json.loads(before[0][1]), assignment_digest="other"), sort_keys=True), key))
        probe.store._db.commit()
    with pytest.raises(_Abort, match="adopter_evidence_unbound:identity"):
        _activate_rec(probe, assignment_digest(first), 100)


def test_excluded_head_with_a_crossed_source_never_lowers_the_floor(tmp_path, evidence_env):
    """Round 7 P0: (a) the authority refuses a per-key head whose source contradicts
    its digest's bound evidence; (b) a provisional head that already stands with a
    crossed source (written before the guard) makes the retry fail closed instead of
    silently dropping its scale high-water."""
    from mesh.runtime.backbone import backbone_pb2 as pb

    probe = _probe_servicer(tmp_path / "relay.db")
    retired, first, tuples = _slot13_world(probe)
    key = _R_KEYS[0]
    before = probe.store.load_promotion_heads(_R, [key])
    crossed = dict(json.loads(before[0][1]), source_base=1, source_scale=7, base_version=2, scale_version=7,
                   writer_term=json.loads(before[0][1])["writer_term"])
    state = probe.PutPromotionHeads(pb.PromotionHeadPut(run_id=_R, items=[pb.PromotionHeadItem(
        key=key, record_json=json.dumps(crossed, sort_keys=True))]), _Ctx())
    assert {it.key: it.record_json for it in state.items}[key] == before[0][1]
    with probe.store._lock:                                  # (b) it slipped in anyway
        probe.store._db.execute("UPDATE promotion_heads SET record_json=? WHERE key=?",
                                (json.dumps(crossed, sort_keys=True), key))
        probe.store._db.commit()
    retry = promote_block(first, checkpoint_slot=_SLOT13, new_physical_node=13, activation_step=100, term_floor=3)
    _put_evidence(probe, first, retry, tuples)
    with pytest.raises(_Abort, match="content_floor_conflict|stale_candidate_bank"):
        _propose_rec(probe, retry)
