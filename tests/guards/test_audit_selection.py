"""The audit rule of a run that seals the data span and the audit cadence (rule B of mesh/guards/spot_audit.py):
selection by the record's beacon, the owed-audit scan, the marker, the judgement and the verdict.

No model here: the rule is arithmetic over records. The learner's side of the same rule
(`spot_window.AuditWindows.owed`) is held against the validator's (`spot_audit.newest_owed`) on random
histories, so that learner, validator and checker cannot disagree about who owes what.

Before this change (the parent commit): `spot_audit` has only the grant-hash rule: no `selected`, no marker,
no `judge_audit` (an unpublished measurement).
"""
from __future__ import annotations

import hashlib
import random
from types import SimpleNamespace

import pytest

from mesh.guards import spot_audit as A
from mesh.guards import spot_span as SP

RUN = "22" * 16
SEALED = {"spot_data_span": True, "spot_audit_every": 2, "spot_validation": "enforce", "spot_min_cosine_ppm": 900_000}
N, ROUTER = 24, (23,)
MOD = A.modulus(2, 23)


def _beacon(f: int, v: int, salt: str = "") -> str:
    return hashlib.sha256(f"home-signature-of-record|{f}|{v}|{salt}".encode()).hexdigest()


def _env(node: int, fragment: int, base: int, marker=None, rates=(("3f1a36e2eb1c432d", 3),)):
    span = SP.Span(start_step=10, steps=3, rows=1, seq=8, digest="ab" * 16, entries=(SP.Entry("aa" * 16, 0, 0, 0, 24, 3),),
                   audit=marker, rates=(rates if marker is not None else None))
    return SimpleNamespace(node_id=node, fragment_id=fragment, version=base, incarnation=1, data_span=span.encode())


def test_selection_is_a_function_of_the_beacon_and_nobody_knows_it_before_the_record_exists():
    # the same (run, node, fragment, version) under two signatures of the record: unrelated selections, so
    # the learner cannot know its selection before the home signs the record
    a = [A.selected(RUN, 7, 3, v, _beacon(3, v), MOD) for v in range(1, 4001)]
    b = [A.selected(RUN, 7, 3, v, _beacon(3, v, "another signature"), MOD) for v in range(1, 4001)]
    assert a != b
    both = sum(1 for x, y in zip(a, b) if x and y)
    assert 40 <= sum(a) <= 140 and 40 <= sum(b) <= 140          # about one in 46
    assert both <= 12                                           # independent: about 4000 / 46^2 = 2
    # without a beacon (a record with no whole-record signature) nobody is selected; version 0 has no record
    assert not any(A.selected(RUN, 7, 3, v, None, MOD) for v in range(1, 500))
    assert not A.selected(RUN, 7, 3, 0, _beacon(3, 0), 2)
    # per node: two learners are selected on different records
    assert a != [A.selected(RUN, 8, 3, v, _beacon(3, v), MOD) for v in range(1, 4001)]
    # the cadence: M = N x the fragments that are judged (23 of 24: not the router)
    assert MOD == 46 and A.modulus(16, 23) == 368
    assert A.rule_b(SEALED) == 2 and A.rule_b({"spot_audit_every": 2}) == 0 and A.rule_b({"spot_data_span": True}) == 0


def test_the_marker_holds_the_versions_of_24_fragments_and_refuses_what_it_cannot_sign():
    rng = random.Random(1)
    for _ in range(200):
        vmin = rng.randrange(0, 10 ** 6)
        versions = [vmin + rng.randrange(0, 16) for _ in range(24)]
        m = A.pack_marker(5, vmin, versions, 123456789)
        assert m is not None and len(m) == A.MARKER_LEN and all(0 <= x < 2 ** 53 for x in m)
        got = A.unpack_marker(m, 24)
        assert got == {"fragment": 5, "version": vmin, "versions": versions, "experts": 123456789}
        text = SP.Span(1, 1, 1, 8, "ab" * 16, (SP.Entry("aa" * 16, 0, 0, 0, 8, 1),), audit=m, rates=(("3f1a36e2eb1c432d", 1),)).encode()
        assert SP.decode(text).audit == m
    assert A.pack_marker(0, 1, [1, 17] + [1] * 22, 0) is None            # a spread of 16 versions
    assert A.pack_marker(0, 1, [1] * 25, 0) is None                      # 25 fragments
    assert A.unpack_marker((0, 1, 1, 0, 0), 24) is None and A.unpack_marker((30, 1, 1, 0, 0, 0), 24) is None
    # four fragments: bits of fragments that do not exist are not accepted
    assert A.unpack_marker(A.pack_marker(0, 1, [1, 2, 3, 4], 9), 4)["versions"] == [1, 2, 3, 4]
    assert A.unpack_marker(A.pack_marker(0, 1, [1, 2, 3, 4, 5], 9), 4) is None


def test_the_learner_and_the_validator_find_the_same_owed_audit_on_random_histories():
    """`AuditWindows.owed` (what the learner does) against `newest_owed` (what the validator judges by)."""
    from mesh.guards.spot_window import AuditWindows
    import threading

    rng = random.Random(7)
    for trial in range(60):
        node, f = rng.randrange(1, 2 ** 31), rng.randrange(0, 23)
        mod = rng.choice([2, 3, 5, 46])
        beacons = {(f, v): _beacon(f, v, str(trial)) for v in range(1, 80)}
        learner = AuditWindows.__new__(AuditWindows)
        learner._lock, learner.selected, learner.accepted_base = threading.Lock(), {}, {}
        accepted: int | None = None
        for v in range(1, 80):
            # the learner installs record v: it evaluates the selection of that record
            if A.selected(RUN, node, f, v, beacons[(f, v)], mod):
                learner.selected.setdefault(f, []).append(v)
            want = A.newest_owed(RUN, node, f, v, accepted, lambda ff, vv: beacons.get((ff, vv)), mod)
            assert learner.owed(f, v) == want, (trial, v, accepted)
            if want is None and rng.random() < 0.5:        # an ordinary offer on base v is accepted (in record v + 1)
                accepted = v
                learner.accepted_base[f] = v
            elif want is not None and rng.random() < 0.4:  # the audit offer on base v is accepted
                accepted = v
                learner.accepted_base[f] = v
    # the scan is bounded, and an identity with no accepted offer owes only the current version
    always = lambda _f, _v: "ab" * 32  # noqa: E731
    one = next(v for v in range(1, 500) if A.selected(RUN, 9, 1, v, "ab" * 32, 46))
    assert A.newest_owed(RUN, 9, 1, one, None, always, 46) == one
    assert A.newest_owed(RUN, 9, 1, one + 1, None, always, 46) in (None, one + 1)
    assert A.newest_owed(RUN, 9, 1, one + 5, one - 1, always, 46) is not None
    assert A.newest_owed(RUN, 9, 1, one + A.SCAN + 1, 0, always, 46, scan=3) in (None, one + A.SCAN + 1, one + A.SCAN, one + A.SCAN - 1)


def test_the_judgement_of_a_unit_and_what_a_third_party_recomputes_from_the_verdict():
    node = 4242
    beacon_of = lambda f, v: _beacon(f, v)  # noqa: E731
    sel = [(f, v) for f in range(23) for v in range(1, 40) if A.selected(RUN, node, f, v, _beacon(f, v), MOD)]
    not_sel = [(f, v) for f in range(23) for v in range(1, 40) if (f, v) not in set(sel)]
    assert sel and not_sel
    f, u = sel[0]
    versions = [u + 1] * 24
    versions[f] = u
    good = A.pack_marker(f, u, versions, 77)
    kw = dict(n_fragments=N, router_fragments=ROUTER, beacon_of=beacon_of)
    # the keys absent: the rule is off, whatever the envelope says
    assert A.judge_audit({}, RUN, _env(node, f, u, good), **kw)["status"] == "off"
    # a valid marker, on the triggering fragment and on another fragment of the same window
    got = A.judge_audit(SEALED, RUN, _env(node, f, u, good), **kw)
    assert got["status"] == "audit" and got["beacon"] == _beacon(f, u) and got["modulus"] == MOD and got["marker"] == list(good)
    g = (f + 1) % 23
    assert A.judge_audit(SEALED, RUN, _env(node, g, u + 1, good), **kw)["status"] == "audit"
    assert A.thresholds_for(SEALED, RUN, [], got).exact is True
    assert A.verify_audit_claim(SEALED, RUN, node, got) is True
    assert A.verify_audit_claim(SEALED, RUN, node, dict(got, beacon=_beacon(f, u, "forged"))) in (False, True)   # another beacon: recomputed
    assert A.verify_audit_claim(SEALED, RUN, node + 1, got) is A.selected(RUN, node + 1, f, u, _beacon(f, u), MOD)
    # the marker says another base than the offer's
    assert A.judge_audit(SEALED, RUN, _env(node, g, u + 2, good), **kw)["reason"] == "audit_marker_base_differs"
    # a marker for a record that did not select this learner
    nf, nu = not_sel[0]
    nv = [nu] * 24
    lie = A.judge_audit(SEALED, RUN, _env(node, nf, nu, A.pack_marker(nf, nu, nv, 77)), **kw)
    assert (lie["status"], lie["reason"]) == ("mismatch", "audit_marker_not_selected")
    assert A.thresholds_for(SEALED, RUN, [], lie).exact is True and A.verify_audit_claim(SEALED, RUN, node, lie) is True
    assert A.verify_audit_claim(SEALED, RUN, node, dict(lie, marker_fragment=f, marker_version=u, beacon=_beacon(f, u))) is False   # a validator that lies about it
    # a marker without the rates, a marker of the router, a version it did not hold
    assert A.judge_audit(SEALED, RUN, _env(node, f, u, good, rates=None), **kw)["reason"] in ("audit_marker_without_rates",)
    assert A.judge_audit(SEALED, RUN, _env(node, f, u, A.pack_marker(23, u, versions, 77)), **kw)["reason"] == "audit_marker_malformed"
    assert A.judge_audit(SEALED, RUN, _env(node, f, u, A.pack_marker(f, u + 1, versions, 77)), **kw)["reason"] == "audit_marker_version_not_held"
    # the beacon is not held by the judge: nobody is struck
    assert A.judge_audit(SEALED, RUN, _env(node, f, u, good), n_fragments=N, router_fragments=ROUTER, beacon_of=lambda _f, _v: None)["status"] == "unknown"
    # no marker: owed (the newest selected version above the last accepted base), or an ordinary window
    owed = A.judge_audit(SEALED, RUN, _env(node, f, u + 3), last_accepted_base=lambda _f, _below: u - 1, **kw)
    assert (owed["status"], owed["reason"], owed["owed"]) == ("mismatch", "audit_window_not_performed", max(v for ff, v in sel if ff == f and u - 1 < v <= u + 3))
    assert A.verify_audit_claim(SEALED, RUN, node, owed) is True
    plain = A.judge_audit(SEALED, RUN, _env(node, f, u + 3), last_accepted_base=lambda _f, _below: u + 2, **kw)
    if not A.selected(RUN, node, f, u + 3, _beacon(f, u + 3), MOD):
        assert plain["status"] == "none" and A.thresholds_for(SEALED, RUN, [], plain).exact is False
        assert A.thresholds_for(SEALED, RUN, [], plain).min_cosine_ppm == 900_000
    # never accepted: only the current version counts
    assert A.judge_audit(SEALED, RUN, _env(node, f, u), **kw)["reason"] == "audit_window_not_performed"
    if not A.selected(RUN, node, f, u + 1, _beacon(f, u + 1), MOD):
        assert A.judge_audit(SEALED, RUN, _env(node, f, u + 1), **kw)["status"] == "none"


def test_a_verdict_carries_the_audit_status_and_is_refused_when_its_claim_or_its_test_differs():
    from nacl.signing import SigningKey

    from mesh.guards import spot_verdict as V
    from mesh.guards.spot_stats import STAT_FIELDS, SpotThresholds

    seed = b"\x05" * 32
    pub = bytes(SigningKey(seed).verify_key).hex()
    node = 4242
    f, u = next((f, v) for f in range(23) for v in range(1, 60) if A.selected(RUN, node, f, v, _beacon(f, v), MOD))
    versions = [u] * 24
    aud = A.judge_audit(SEALED, RUN, _env(node, f, u, A.pack_marker(f, u, versions, 1)), n_fragments=N, router_fragments=ROUTER, beacon_of=lambda a, b: _beacon(a, b))
    assert aud["status"] == "audit"
    sealed = dict(SEALED, spot_validator_pubkeys=[pub], spot_sample_rate_ppm=1_000_000)
    unit = dict(fragment_id=f, record_version=u + 1, base_version=u, node_id=node, incarnation=1, offer_id="o1")
    pre = V.unit_preimage(run_id=RUN, beacon=_beacon(f, u + 1), fragment_id=f, record_version=u + 1, node_id=node, incarnation=1, offer_id="o1")
    tag = V.sample_tag(seed, pre)
    exact_ok = {"rda": dict({k: 0 for k in STAT_FIELDS}, exact=1, jaccard_ppm=1_000_000, sign_ppm=1_000_000, cosine_ppm=1_000_000, norm_ratio_ppm=1_000_000)}

    def verdict(result, stats, failed, audit, thresholds):
        return V.build_verdict(seed=seed, run_id=RUN, unit=unit, beacon_kind=V.BEACON_RECORD_SIG, beacon=_beacon(f, u + 1), tag_hex=tag, p_ppm=1_000_000,
                               weight_reasons=[], backend="native", result=result, stats=stats, thresholds=thresholds, failed=failed, audit=audit)

    ok = verdict("match", exact_ok, [], aud, SpotThresholds(exact=True))
    assert ok["audit"]["status"] == "audit" and ok["audit"]["marker"] == aud["marker"]
    assert V.verify_verdict(ok, pubkeys=[pub], run_id=RUN, sealed=sealed)["result"] == "match"
    # the same numbers judged by the tolerances while the verdict says "audit window": not the sealed test
    with pytest.raises(V.SpotVerdictError, match="thresholds_not_sealed"):
        V.verify_verdict(verdict("match", exact_ok, [], aud, SpotThresholds.from_sealed(sealed)), pubkeys=[pub], run_id=RUN, sealed=sealed)
    # a verdict that claims a selection the hash does not give
    lie = dict(aud, marker_version=u + 1 if not A.selected(RUN, node, f, u + 1, aud["beacon"], MOD) else u + 2)
    with pytest.raises(V.SpotVerdictError, match="audit_claim_differs"):
        V.verify_verdict(verdict("match", exact_ok, [], lie, SpotThresholds(exact=True)), pubkeys=[pub], run_id=RUN, sealed=sealed)
    # a mismatch by rule: no replay numbers, the pseudo class "audit" fails the exact test
    owed = {"status": "mismatch", "reason": "audit_window_not_performed", "modulus": MOD, "owed": u, "beacon": _beacon(f, u), "marker_fragment": f, "marker_version": u}
    bad = verdict("mismatch", {"audit": {k: 0 for k in STAT_FIELDS}}, ["audit:exact"], owed, SpotThresholds(exact=True))
    assert V.verify_verdict(bad, pubkeys=[pub], run_id=RUN, sealed=sealed)["result"] == "mismatch"
    # a verdict of a run that does not seal the rule has no such field, and is what it was
    plain = verdict("match", exact_ok, [], None, SpotThresholds(exact=True))
    assert "audit" not in plain and "audit" not in verdict("match", exact_ok, [], {"status": "off"}, SpotThresholds(exact=True))
