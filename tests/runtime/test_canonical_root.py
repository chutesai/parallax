"""Canonical root, chain record and admission predicate definitions (M0)."""
import pytest

from mesh.runtime.canonical_root import (
    Admission, Bounds, ChainRecord, GENESIS_PREV, GlobalRoot, Member, NOOP, OfferBinding, UPDATE,
    admit_offer, blake, fragment_state_digest, tensor_digest, verify_chain,
)


def _root(seqs=(0, 0)):
    return GlobalRoot(
        run_epoch=1, config_digest="c" * 32, roster_epoch=3,
        fragments=tuple((s, blake(f"f{i}".encode())) for i, s in enumerate(seqs)),
        planes=(("norms_residual", 4, "cidA"), ("router", 2, "cidB")), indexer_cid="idx1",
    )


def test_root_hash_is_deterministic_and_sensitive():
    a, b = _root(), _root()
    assert a.hash == b.hash and len(a.hash) == 32
    assert GlobalRoot.from_dict(a.to_dict()).hash == a.hash
    assert _root((0, 1)).hash != a.hash
    c = a.advanced(1, seq=1, digest=blake(b"new"))
    assert c.fragment_seq(1) == 1 and c.hash != a.hash
    with pytest.raises(ValueError):
        a.advanced(1, seq=2, digest=blake(b"x"))
    with pytest.raises(ValueError):
        GlobalRoot(run_epoch=1, config_digest="c", roster_epoch=0, fragments=((0, "short"),), planes=(), indexer_cid="")


def test_tensor_and_fragment_digests_are_layout_independent():
    d1 = tensor_digest(b"\x00\x01", dtype="torch.bfloat16", shape=(1,))
    d2 = tensor_digest(b"\x00\x01", dtype="torch.float16", shape=(1,))
    assert d1 != d2
    f = fragment_state_digest([("b", d2), ("a", d1)])
    assert f == fragment_state_digest([("a", d1), ("b", d2)])


def test_chain_records_form_a_hash_chain():
    pre = blake(b"s0")
    r1 = ChainRecord(run_epoch=1, fragment_id=0, seq=1, kind=UPDATE, term=1, prev_hash=GENESIS_PREV,
                     base_root_hash="r" * 32, pre_digest=pre, post_digest=blake(b"s1"),
                     delta_cid="b2:1", delta_digest=blake(b"d1"), contributors=(0, 3, 5), offer_ids=("a", "b"),
                     aggregation={"codec": "hq4", "weights": [1, 1, 1]})
    r2 = ChainRecord(run_epoch=1, fragment_id=0, seq=2, kind=NOOP, term=1, prev_hash=r1.hash,
                     base_root_hash="r" * 32, pre_digest=r1.post_digest, post_digest=r1.post_digest, reason="pause")
    verify_chain([r1, r2])
    assert ChainRecord.from_dict(r1.to_dict()).hash == r1.hash
    bad = ChainRecord.from_dict({**r2.to_dict(), "prev_hash": "0" * 32})
    with pytest.raises(ValueError, match="prev_hash"):
        verify_chain([r1, bad])
    with pytest.raises(ValueError):
        ChainRecord(**{**r2.to_dict(), "post_digest": blake(b"other")})
    with pytest.raises(ValueError):
        ChainRecord(**{**r1.to_dict(), "contributors": (5, 0)})


def test_admission_predicate_rejects_every_wrong_thing():
    root = _root()
    bounds = Bounds(bounds_id="b0", max_offer_rms=1.0, max_offer_abs=10.0)
    roster = {0: Member(incarnation=7, weight=1.0, owner=True), 1: Member(incarnation=2, weight=1.0, owner=True),
              12: Member(incarnation=3, weight=0.5, owner=False), 13: Member(incarnation=1, weight=0.0, owner=False)}
    good = OfferBinding(run_epoch=1, term=4, fragment_id=0, base_root_hash=root.hash, roster_epoch=3,
                        node_id=0, incarnation=7, offer_id="o1", capture_step=100, payload_digest="p", payload_bytes=10)
    stats = {"rms": 0.5, "max_abs": 3.0, "finite": True}
    kw = dict(current_root=root, term=4, roster=roster, seen_offer_ids=set(), bounds=bounds, payload_stats=stats)
    assert admit_offer(good, **kw) == Admission(True, "admitted", 1.0)
    # A learner at the head root is admitted at its role weight (learner evidence is used).
    learner = OfferBinding.from_dict({**good.to_dict(), "node_id": 12, "incarnation": 3, "offer_id": "o12"})
    assert admit_offer(learner, **kw) == Admission(True, "admitted", 0.5)
    zero = OfferBinding.from_dict({**good.to_dict(), "node_id": 13, "incarnation": 1, "offer_id": "o13"})
    assert admit_offer(zero, **kw).reason == "zero_weight"
    cases = {
        "wrong_root": {**good.to_dict(), "base_root_hash": "x" * 32},
        "stale_term": {**good.to_dict(), "term": 3},
        "not_member": {**good.to_dict(), "node_id": 9},
        "stale_incarnation": {**good.to_dict(), "incarnation": 6},
        "wrong_epoch": {**good.to_dict(), "roster_epoch": 2},
    }
    for reason, d in cases.items():
        assert admit_offer(OfferBinding.from_dict(d), **kw).reason == reason, reason
    assert admit_offer(good, **{**kw, "seen_offer_ids": {"o1"}}).reason == "duplicate"
    assert admit_offer(good, **{**kw, "payload_stats": {**stats, "finite": False}}).reason == "nonfinite"
    assert admit_offer(good, **{**kw, "payload_stats": {**stats, "rms": 1.5}}).reason == "rms_bound"
    assert admit_offer(good, **{**kw, "payload_stats": {**stats, "max_abs": 11}}).reason == "abs_bound"
    # A stale-base offer (the 51f5 poison) is refused for its root, never averaged.
    stale = OfferBinding.from_dict({**good.to_dict(), "base_root_hash": _root((0, 1)).hash})
    assert admit_offer(stale, **kw).reason == "wrong_root"


def test_verify_chain_anchors_mid_chain_suffix():
    from mesh.runtime.canonical_root import ChainRecord, GENESIS_PREV

    def rec(seq, prev, pre, post):
        return ChainRecord(
            run_epoch=1, fragment_id=3, seq=seq, kind="UPDATE", term=1, prev_hash=prev,
            base_root_hash="r" * 64,
            pre_digest=pre, post_digest=post, delta_cid="c%d" % seq,
            delta_digest="d%d" % seq, contributors=(1,), offer_ids=("o%d" % seq,),
            aggregation={}, reason="",
        )

    r1 = rec(1, GENESIS_PREV, "s0", "s1")
    r2 = rec(2, r1.hash, "s1", "s2")
    r3 = rec(3, r2.hash, "s2", "s3")
    verify_chain([r1, r2, r3])
    # Suffix anchored at the cursor record r1.
    verify_chain([r2, r3], prev_hash=r1.hash, prev_post=r1.post_digest, expect_seq=2)
    import pytest
    with pytest.raises(ValueError):  # wrong anchor hash
        verify_chain([r2, r3], prev_hash=r2.hash, prev_post=r1.post_digest, expect_seq=2)
    with pytest.raises(ValueError):  # pre digest does not continue the cursor
        verify_chain([r2, r3], prev_hash=r1.hash, prev_post="other", expect_seq=2)
    with pytest.raises(ValueError):  # seq gap against the cursor
        verify_chain([r3], prev_hash=r1.hash, prev_post=r1.post_digest, expect_seq=2)


def test_admission_requires_finite_statistics_and_bounds_hash_with_infinities():
    from mesh.runtime.canonical_root import Member
    root = _root()
    bounds = Bounds(bounds_id="b0")          # infinite defaults must still hash
    from mesh.runtime.canonical_root import DIGEST_BYTES
    assert len(bounds.hash) == 2 * DIGEST_BYTES
    roster = {0: Member(incarnation=7, weight=1.0, owner=True)}
    good = OfferBinding(run_epoch=1, term=4, fragment_id=0, base_root_hash=root.hash, roster_epoch=3,
                        node_id=0, incarnation=7, offer_id="o1", capture_step=100, payload_digest="p", payload_bytes=10)
    kw = dict(current_root=root, term=4, roster=roster, seen_offer_ids=set(), bounds=bounds)
    assert admit_offer(good, payload_stats={"rms": 0.5, "max_abs": 3.0, "finite": True}, **kw).ok
    nan = float("nan")
    for stats in ({"rms": nan, "max_abs": 3.0, "finite": True}, {"rms": 0.5, "max_abs": nan, "finite": True},
                  {"rms": float("inf"), "max_abs": 3.0, "finite": True}, {"rms": -1.0, "max_abs": 3.0, "finite": True},
                  {"max_abs": 3.0, "finite": True}, {"rms": 0.5, "finite": True}, {"rms": "x", "max_abs": 3.0, "finite": True}):
        assert admit_offer(good, payload_stats=stats, **kw).reason == "nonfinite", stats


def test_chain_record_aggregation_is_frozen_at_construction():
    import pytest
    from mesh.runtime.canonical_root import ChainRecord, GENESIS_PREV
    agg = {"weights": {"0": 1.0}, "codec": "hq4"}
    r = ChainRecord(run_epoch=1, fragment_id=0, seq=1, kind="UPDATE", term=1, prev_hash=GENESIS_PREV,
                    base_root_hash="r" * 64, pre_digest="s0", post_digest="s1", delta_cid="c", delta_digest="d",
                    contributors=[0], offer_ids=["o"], aggregation=agg)
    h = r.hash
    agg["codec"] = "tampered"            # the caller's dict is not the record's
    with pytest.raises(TypeError):
        r.aggregation["codec"] = "tampered"
    assert r.hash == h and r.aggregation["codec"] == "hq4"
    assert isinstance(r.contributors, tuple) and isinstance(r.offer_ids, tuple)

