"""B5 relay-side assignment authority: durable first-wins CAS."""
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


def _ident():
    return identity_assignment(
        run_id="p8b-t", generation="g", owner_modulus=80, node_span=8
    )


def test_first_wins_cas_and_idempotency(store):
    ident = _ident()
    base = assignment_digest(ident)
    cand_a = promote_block(
        ident, checkpoint_slot=9, new_physical_node=10, activation_step=2500
    )
    cand_b = promote_block(
        ident, checkpoint_slot=9, new_physical_node=11, activation_step=2500
    )
    da, db = assignment_digest(cand_a), assignment_digest(cand_b)
    ja = json.dumps(cand_a.to_json_dict())
    jb = json.dumps(cand_b.to_json_dict())

    won_a, standing_a = store.propose_assignment(
        "p8b-t", da, base, cand_a.revision, ja, time.time()
    )
    assert won_a and standing_a == ja
    # Same-predecessor rival loses and receives the standing record.
    won_b, standing_b = store.propose_assignment(
        "p8b-t", db, base, cand_b.revision, jb, time.time()
    )
    assert not won_b and standing_b == ja
    # Winner re-proposal is idempotent.
    again, standing = store.propose_assignment(
        "p8b-t", da, base, cand_a.revision, ja, time.time()
    )
    assert again and standing == ja


def test_activate_and_load(store):
    ident = _ident()
    base = assignment_digest(ident)
    cand = promote_block(
        ident, checkpoint_slot=9, new_physical_node=10, activation_step=2500
    )
    d = assignment_digest(cand)
    j = json.dumps(cand.to_json_dict())
    store.propose_assignment("p8b-t", d, base, cand.revision, j, time.time())
    active, pending = store.load_assignments("p8b-t")
    assert active == "" and pending == j
    assert store.activate_assignment("p8b-t", d)
    active, pending = store.load_assignments("p8b-t")
    assert active == j and pending == ""
    # Idempotent re-activation reports success.
    assert store.activate_assignment("p8b-t", d)


def test_propose_must_chain_onto_current_active_head(store):
    ident = _ident()
    base = assignment_digest(ident)
    cand_a = promote_block(
        ident, checkpoint_slot=9, new_physical_node=10, activation_step=2500
    )
    da = assignment_digest(cand_a)
    ja = json.dumps(cand_a.to_json_dict())
    store.propose_assignment("p8b-t", da, base, cand_a.revision, ja, time.time())
    assert store.activate_assignment("p8b-t", da)
    # A rival built against the RETIRED head (genesis) must lose even
    # though no pending stands and its prev_digest row is free.
    cand_b = promote_block(
        ident, checkpoint_slot=8, new_physical_node=11, activation_step=2500
    )
    won, standing = store.propose_assignment(
        "p8b-t", assignment_digest(cand_b), base, cand_b.revision,
        json.dumps(cand_b.to_json_dict()), time.time(),
    )
    assert not won and standing == ja
    # A proper successor of the ACTIVE head wins.
    cand_c = promote_block(
        cand_a, checkpoint_slot=8, new_physical_node=11, activation_step=2600
    )
    won, _ = store.propose_assignment(
        "p8b-t", assignment_digest(cand_c), da, cand_c.revision,
        json.dumps(cand_c.to_json_dict()), time.time(),
    )
    assert won


def test_superseded_parent_can_never_activate(store):
    """P0-8: higher-term retry burns the failed parent PENDING record."""
    ident = _ident()
    base = assignment_digest(ident)
    parent = promote_block(
        ident, checkpoint_slot=9, new_physical_node=10, activation_step=2500
    )
    dp = assignment_digest(parent)
    jp = json.dumps(parent.to_json_dict())
    won, _ = store.propose_assignment(
        "p8b-t", dp, base, parent.revision, jp, time.time()
    )
    assert won
    # Candidate 10 dies post-CAS; node 11 retries with terms above
    # everything the parent burned, chained onto the parent.
    retry = promote_block(
        parent, checkpoint_slot=9, new_physical_node=11,
        activation_step=2600, term_floor=2,
    )
    dr = assignment_digest(retry)
    jr = json.dumps(retry.to_json_dict())
    won, standing = store.propose_assignment(
        "p8b-t", dr, dp, retry.revision, jr, time.time()
    )
    assert won and standing == jr
    assert store.activate_assignment("p8b-t", dr)
    # The delayed parent activation must fail: it was superseded at the
    # retry proposal, not left PENDING to roll ownership back later.
    assert not store.activate_assignment("p8b-t", dp)
    active, pending = store.load_assignments("p8b-t")
    assert active == jr and pending == ""


# ---- 2026-09-23 slot-13 review P0: supersession atomic, parent-bound retries ----

import sqlite3  # noqa: E402


def _chain(store, run="p8b-t"):
    """identity -> ACTIVE A (block 9 on node 10) -> PENDING B (block 9 on node 11),
    B with a per-key head + an escrow pin bound to its digest."""
    ident = _ident()
    a = promote_block(ident, checkpoint_slot=9, new_physical_node=10, activation_step=100)
    assert store.propose_assignment(run, assignment_digest(a), assignment_digest(ident), a.revision,
                                    json.dumps(a.to_json_dict()), time.time())[0]
    assert store.activate_assignment(run, assignment_digest(a))
    b = promote_block(a, checkpoint_slot=9, new_physical_node=11, activation_step=200)
    db = assignment_digest(b)
    assert store.propose_assignment(run, db, assignment_digest(a), b.revision, json.dumps(b.to_json_dict()), time.time())[0]
    store.put_promotion_heads(run, [("moe0.expert72", json.dumps({
        "assignment_digest": db, "writer_term": 2, "base_version": 5, "scale_version": 1, "checksum": "c4",
        "source_base": 4, "source_scale": 1}))], time.time())
    store.escrow_keyframe(run, "moe0.expert72:t2", b"kf" * 64, json.dumps({"assignment_digest": db}), time.time())
    return a, b


def _retry_of(b, node=12, floor=3):
    return promote_block(b, checkpoint_slot=9, new_physical_node=node, activation_step=200, term_floor=floor)


def _state(store, run="p8b-t"):
    with store._lock:
        rows = store._db.execute(
            "SELECT digest, status, prev_digest FROM owner_assignments WHERE run_id=? ORDER BY revision", (run,)
        ).fetchall()
        escrow = store._db.execute("SELECT key FROM promotion_escrow WHERE run_id=?", (run,)).fetchall()
    return ([(str(d), str(s), str(p)) for d, s, p in rows], sorted(store.load_burned_assignments(run)),
            store.load_promotion_heads(run), [str(r[0]) for r in escrow])


class _FailingInsertDb:
    """The store's writer connection with a crash injected at the replacement's
    INSERT (an I/O error, not a constraint): everything else delegates."""

    def __init__(self, real):
        self._real = real

    def execute(self, sql, params=()):
        if str(sql).lstrip().startswith("INSERT INTO owner_assignments"):
            raise sqlite3.OperationalError("disk I/O error (injected)")
        return self._real.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self._real, name)

    def __enter__(self):
        self._real.__enter__()
        return self

    def __exit__(self, *exc):
        return self._real.__exit__(*exc)


def test_supersede_failure_is_atomic(tmp_path):
    """Burn + insert commit together or not at all: an insertion failure after the
    parent was marked superseded and burned leaves the COMPLETE old state (the
    parent still PENDING, unburned, its heads/escrow intact, its edge the only
    one) -- also after reopening the store -- and the retry then wins cleanly."""
    path = str(tmp_path / "state.db")
    store = BackboneStore(path)
    a, b = _chain(store)
    before = _state(store)
    retry = _retry_of(b)
    real = store._db
    store._db = _FailingInsertDb(real)
    try:
        with pytest.raises(sqlite3.OperationalError, match="injected"):
            store.propose_assignment("p8b-t", assignment_digest(retry), assignment_digest(b), retry.revision,
                                     json.dumps(retry.to_json_dict()), time.time(), require_pending_parent=True)
    finally:
        store._db = real
    assert _state(store) == before
    assert store.load_assignments("p8b-t")[1] == json.dumps(b.to_json_dict())
    reopened = BackboneStore(path)
    assert _state(reopened) == before
    won, _ = reopened.propose_assignment("p8b-t", assignment_digest(retry), assignment_digest(b), retry.revision,
                                         json.dumps(retry.to_json_dict()), time.time(), require_pending_parent=True)
    assert won
    rows, burned, heads, escrow = _state(reopened)
    assert burned == [assignment_digest(b)] and escrow == [] and heads == []
    assert ("superseded" in {s for d, s, _ in rows if d == assignment_digest(b)})
    # the provisional head's SOURCE content survives the burn as the content floor
    assert reopened.load_content_floor("p8b-t") == {"moe0.expert72": (4, 1, "c4")}


@pytest.mark.parametrize("race", ["activation", "withdrawal", "competing_replacement", "identical_retry"])
def test_required_pending_parent_races(tmp_path, race):
    """A retry verified against evidence EXCLUDING its parent PENDING's heads only
    wins by superseding exactly that PENDING: whatever lands between the
    verification and the CAS decides, and only the eligible winner stands."""
    store = BackboneStore(str(tmp_path / "state.db"))
    a, b = _chain(store)
    retry = _retry_of(b)
    run, db, dr = "p8b-t", assignment_digest(b), assignment_digest(retry)
    if race == "activation":
        assert store.activate_assignment(run, db)
    elif race == "withdrawal":
        out = store.withdraw_pending_assignment(run, db, json.dumps({"checkpoint_slot": 9, "node": 11, "term_floor": 3}))
        assert out["withdrawn"]
    elif race == "competing_replacement":
        rival = _retry_of(b, node=13)
        assert store.propose_assignment(run, assignment_digest(rival), db, rival.revision,
                                        json.dumps(rival.to_json_dict()), time.time(), require_pending_parent=True)[0]
    else:
        assert store.propose_assignment(run, dr, db, retry.revision, json.dumps(retry.to_json_dict()), time.time(),
                                        require_pending_parent=True)[0]
    won, standing = store.propose_assignment(run, dr, db, retry.revision, json.dumps(retry.to_json_dict()),
                                             time.time(), require_pending_parent=True)
    active, pending = store.load_assignments(run)
    if race == "identical_retry":
        assert won and pending == json.dumps(retry.to_json_dict())       # idempotent
        return
    assert not won
    if race == "activation":
        assert pending == "" and active == json.dumps(b.to_json_dict())    # the activated parent stands
        assert db not in store.load_burned_assignments(run)
        assert store.load_promotion_heads(run)                           # its heads were never purged
    elif race == "withdrawal":
        assert pending == "" and active == json.dumps(a.to_json_dict())
    else:
        assert assignment_digest(OwnerAssignment.from_json_dict(json.loads(pending))) != dr


def test_resolve_assignment_is_digest_specific_and_tombstones_absent(tmp_path):
    """The authoritative resolution: pending / active / superseded_active / burned /
    absent -- and ``burn_if_absent`` makes an unknown proposal outcome final (a late
    proposal of the tombstoned digest loses the CAS)."""
    store = BackboneStore(str(tmp_path / "state.db"))
    a, b = _chain(store)
    run = "p8b-t"
    assert store.resolve_assignment(run, assignment_digest(b))["status"] == "pending"
    assert store.resolve_assignment(run, assignment_digest(a))["status"] == "active"
    retry = _retry_of(b)
    assert store.propose_assignment(run, assignment_digest(retry), assignment_digest(b), retry.revision,
                                    json.dumps(retry.to_json_dict()), time.time(), require_pending_parent=True)[0]
    assert store.resolve_assignment(run, assignment_digest(b))["status"] == "burned"
    assert store.activate_assignment(run, assignment_digest(retry))
    assert store.resolve_assignment(run, assignment_digest(a))["status"] == "superseded_active"
    late = promote_block(retry, checkpoint_slot=9, new_physical_node=14, activation_step=300)
    dl = assignment_digest(late)
    out = store.resolve_assignment(run, dl)
    assert out["status"] == "absent" and not out["tombstoned"]
    out = store.resolve_assignment(run, dl, burn_if_absent=True)
    assert out["status"] == "absent" and out["tombstoned"]
    assert store.resolve_assignment(run, dl)["status"] == "burned"
    won, _ = store.propose_assignment(run, dl, assignment_digest(retry), late.revision, json.dumps(late.to_json_dict()), time.time())
    assert not won                                  # the in-flight proposal can never land now
