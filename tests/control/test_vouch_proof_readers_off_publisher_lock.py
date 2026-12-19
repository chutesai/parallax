"""Readers of a relay's last committed vouch waited for the publisher's lock.

`commit_vouch` holds the publisher's lock across several control store round trips (lease check,
revocation refresh, the vouch write, departure markers). Every request thread that needs a session
proof (`proof_for`), its expiry (`proof_expires_ms_for`) or a composer range (`composer_for`) took the
same lock, so a slow commit stalled every learner request on that relay (measured: about 9 percent of
a relay's sampled threads waiting on these three lines at 85 learners, an unpublished measurement).

Under a sealed relay tier policy the last committed vouch is published as one immutable snapshot and
the three readers use it without the lock. They return exactly what the locked readers return for the
same committed state. Without the sealed policy they take the lock as before.
"""
import threading

from mesh.control import learner_tier as LT


def _publisher(sealed):
    pub = object.__new__(LT.RelayVouchPublisher)
    pub.ro = {"relay_tier_policy": {}} if sealed else {}
    pub._lock = threading.RLock()
    sealed_fn = getattr(LT.RelayVouchPublisher, "_sealed_lockfree_readers", None)
    pub._lockfree_readers = bool(sealed_fn(pub.ro)) if sealed_fn else False
    leaf = {"participant_id": "p1", "incarnation": 3, "session_nonce": b"n" * 16, "session_epoch": 7,
            "session_expires_ms": 9000}
    entry = LT._SessionEntry(leaf=leaf, admission_record_bytes=b"adm")
    pub._last_vouch_bytes = b"vouch"
    pub._last_levels = [[b"\x01" * 32]]
    pub._last_index = {("p1", 3): 0}
    pub._last_entries = {("p1", 3): entry}
    pub._composer_by_pid = {"p1": (4096, 2)}
    if hasattr(pub, "_publish_proof_snapshot"):
        pub._publish_proof_snapshot()
    return pub


def _with_lock_held(pub, fn):
    """Run fn() while another thread holds the publisher's lock; (finished, result)."""
    held, release = threading.Event(), threading.Event()

    def holder():
        with pub._lock:
            held.set()
            release.wait(10)

    t = threading.Thread(target=holder, daemon=True)
    t.start()
    assert held.wait(5)
    out = {}
    r = threading.Thread(target=lambda: out.setdefault("v", fn()), daemon=True)
    r.start()
    r.join(1.0)
    finished = not r.is_alive()
    release.set()
    r.join(5)
    t.join(5)
    return finished, out.get("v")


def test_sealed_readers_answer_while_a_commit_holds_the_lock(monkeypatch):
    monkeypatch.setattr(LT, "encode_session_proof", lambda **kw: ("proof", kw["vouch_bytes"], kw["leaf"]["participant_id"], tuple(kw["merkle_path"])))
    pub = _publisher(True)
    assert _with_lock_held(pub, lambda: pub.proof_expires_ms_for("p1", 3)) == (True, 9000)
    assert _with_lock_held(pub, lambda: pub.composer_for("p1")) == (True, (4096, 2))
    done, proof = _with_lock_held(pub, lambda: pub.proof_for("p1", 3))
    assert done and proof[:3] == ("proof", b"vouch", "p1")
    assert pub.proof_for("p1", 4) is None and pub.proof_for("p1", 3, expected_session_epoch=8) is None
    assert pub.proof_for("p1", 3, min_session_expires_ms=9001) is None
    assert pub.proof_expires_ms_for("nobody", 1) == 0 and pub.composer_for("nobody") == (0, 0)


def test_sealed_and_unsealed_readers_return_the_same_answers(monkeypatch):
    monkeypatch.setattr(LT, "encode_session_proof", lambda **kw: ("proof", kw["vouch_bytes"], kw["leaf"]["participant_id"], tuple(kw["merkle_path"]), kw["admission_record_bytes"]))
    a, b = _publisher(True), _publisher(False)
    for args, kw in ((("p1", 3), {}), (("p1", 3), {"include_admission_record": False}), (("p1", 9), {}),
                     (("p1", 3), {"expected_session_nonce": b"x" * 16}), (("p1", 3), {"expected_session_nonce": b"n" * 16})):
        assert a.proof_for(*args, **kw) == b.proof_for(*args, **kw)
    assert a.proof_expires_ms_for("p1", 3) == b.proof_expires_ms_for("p1", 3) == 9000


def test_unsealed_readers_still_wait_for_the_lock(monkeypatch):
    monkeypatch.setattr(LT, "encode_session_proof", lambda **kw: "proof")
    pub = _publisher(False)
    finished, _ = _with_lock_held(pub, lambda: pub.proof_expires_ms_for("p1", 3))
    assert finished is False
    finished, _ = _with_lock_held(pub, lambda: pub.proof_for("p1", 3))
    assert finished is False


def test_a_new_commit_replaces_the_snapshot_as_one_object():
    pub = _publisher(True)
    first = pub._proof_snapshot
    pub._last_vouch_bytes = b"vouch-2"
    pub._publish_proof_snapshot()
    assert pub._proof_snapshot is not first and pub._proof_snapshot[0] == b"vouch-2" and first[0] == b"vouch"
